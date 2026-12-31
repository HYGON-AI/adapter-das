# SPDX-License-Identifier: Apache-2.0
"""Bind a Prometheus scrape to the endpoint writing a vLLM access log."""
import argparse
from functools import cache
import hashlib
import ipaddress
from pathlib import Path
import re
import secrets
import socket
import time
from typing import NamedTuple
from urllib.parse import urlsplit
import urllib.request


_PATH = r'/v1/models\?hcu_metric=(before|after)\.([0-9a-f]{32})\.([0-9a-f]{64})'
_PYTHON = re.compile(
    r'(?:\(APIServer(?:_\d+)? pid=([1-9]\d*)\)\s+)?INFO:\s+\S+ - "GET '
    + _PATH + r' HTTP/\d+(?:\.\d+)?"\s+200(?: OK)?'
)
RUST_ACCESS_PREFIX = (
    r'\(RustFrontend pid=([1-9][0-9]*)\)\s+INFO\s+[\d:., -]+'
    r'\[(?:src/server/src/middleware/)?access_log\.rs:\d+\] HTTP response client=\S+ '
)
_RUST = re.compile(
    RUST_ACCESS_PREFIX + r'method=GET uri="'
    + _PATH + r'" version=HTTP/\d+(?:\.\d+)? status=200 latency=\S+'
)
# tower-http emits two DEBUG spans before the authoritative INFO response.
RUST_HTTP_TRACE = re.compile(
    r'\(RustFrontend pid=[1-9][0-9]*\)\s+DEBUG\s+[\d:., -]+'
    r'\[(?:[^\]\s]+/)?tower-http-\d+\.\d+\.\d+/src/trace/(?:(on_request)|on_response)\.rs:\d+\] '
    r'request\{method=(?:GET|POST) uri=/\S+ version=HTTP/\d+(?:\.\d+)?\}: '
    r'(?(1)started processing request|finished processing request latency=\d+ ms status=\d{3})'
)


class _PortSample(NamedTuple):
    side: str
    device: str
    port: int
    node: str
    raw: int


_RDMA = b"# hcu_rdma "
_BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


@cache
def _probe():
    if __package__:
        from tools import vllm_mooncake_probe
        return vllm_mooncake_probe

    # python -ISB excludes the script directory. Load only the local sibling.
    from importlib.util import module_from_spec, spec_from_file_location

    path = Path(__file__).with_name("vllm_mooncake_probe.py")
    spec = spec_from_file_location(path.stem, path)
    probe = module_from_spec(spec)
    spec.loader.exec_module(probe)
    return probe


def _sample_port(run, side, device, port):
    # Compare the two nodes only within this round. Never record a stable host ID.
    boot = _BOOT_ID.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", boot):
        raise ValueError("missing Linux boot identity for two-node RDMA")
    node = hashlib.sha256(f"{run}:{boot}".encode("ascii")).hexdigest()
    return _PortSample(side, device, port, node, _probe().rdma_bytes(device, side, port) // 4)


def _read_port(data, phase, run):
    """Read the one reserved Prometheus comment covered by the HTTP digest."""
    if _RDMA not in data:
        return None
    header = data.partition(b"\n")[0]
    match = re.fullmatch(
        _RDMA + rb"(before|after) ([0-9a-f]{32}) (prefill|decode) "
        rb"([A-Za-z0-9_][A-Za-z0-9_.-]*) ([1-9][0-9]*) ([0-9a-f]{64}) ([0-9]+)", header)
    if not match or data.count(_RDMA) != 1 or match.groups()[:2] != (phase.encode(), run.encode()):
        raise ValueError("malformed, duplicate or mismatched RDMA metric window")
    side, device, port, node, raw = (field.decode("ascii") for field in match.groups()[2:])
    return _PortSample(side, device, int(port), node, _probe().parse_rdma_counter(raw))


def rdma_pair(before, after, run):
    first = _read_port(before, "before", run)
    last = _read_port(after, "after", run)
    if first is None or last is None or first[:-1] != last[:-1]:
        raise ValueError("missing or changed RDMA source in metric window")
    if last.raw < first.raw:
        raise ValueError("RDMA counter reset")
    return first, last


def _markers(text):
    for line in text.splitlines():
        if "/v1/models?hcu_metric=" not in line:
            continue
        line = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
        if RUST_HTTP_TRACE.fullmatch(line):
            continue
        for source, pattern in (("python", _PYTHON), ("rust", _RUST)):
            match = pattern.fullmatch(line)
            if match:
                yield (source, *match.groups())
                break
        else:
            raise ValueError("malformed metric access marker")


def _ends_in_marker(log):
    # A DEBUG span can repeat the URL but cannot delimit an evidence window.
    return any(_markers(log.rstrip().rsplit("\n", 1)[-1]))


def _begin(log, data):
    marks = list(_markers(log))
    if not marks or marks[-1][2] != "before" or not _ends_in_marker(log):
        raise ValueError("missing before metric marker; capture a new window")
    source, pid, _, run, digest = marks[-1]
    if any(m[3] == run for m in marks[:-1]) or digest != hashlib.sha256(data).hexdigest():
        raise ValueError("reused round or mismatched before metric marker")
    return source, pid, run


def verify_pair(before_log, after_log, before_metrics, after_metrics):
    """Require both digests in actual 200 access records, in order, in one log."""
    if not after_log.startswith(before_log):
        raise ValueError("server log changed during metric collection")
    source, pid, run = _begin(before_log, before_metrics)
    delta = after_log[len(before_log):]
    expected = (source, pid, "after", run, hashlib.sha256(after_metrics).hexdigest())
    if (list(_markers(delta)) != [expected] or "non-default args:" in delta
            or not _ends_in_marker(delta)):
        raise ValueError("mismatched service, round or after metric marker")
    for line in re.sub(r"\x1b\[[0-9;]*m", "", delta).splitlines():
        if not re.search(r'(?:"POST |method=POST uri=")/v1/(?:chat/completions|completions|responses)', line):
            continue
        frontend = "rust" if "method=POST" in line else "python"
        tag = re.search(r'\((?:RustFrontend|APIServer(?:_\d+)?) pid=(\d+)\)', line)
        if frontend != source or (tag.group(1) if tag else None) != pid:
            raise ValueError("different frontend for requests and metric markers")
    return run


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("redirect during metric collection")


def _check_endpoint(base):
    url = urlsplit(base)
    ip = ipaddress.ip_address(url.hostname)
    host = f"[{ip}]" if ip.version == 6 else str(ip)
    if (not url.port or base != f"http://{host}:{url.port}" or "%" in host
            or ip.is_multicast or ip.is_unspecified or (ip.is_reserved and not ip.is_loopback)):
        raise ValueError("expected a local unicast IP and valid metric port")
    if not ip.is_loopback:
        # A UDP route lookup sends no datagram. For a local unicast target
        # the OS selects that same address as the source, even on an IB NIC.
        family = socket.AF_INET6 if ip.version == 6 else socket.AF_INET
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as sock:
                sock.connect((str(ip), url.port))
                if ipaddress.ip_address(sock.getsockname()[0]) != ip:
                    raise ValueError("metric endpoint is not local")
        except OSError as exc:
            raise ValueError("cannot verify local metric endpoint") from exc


def snapshot(base, server_log, phase, run, *, rdma=None):
    """Make the same endpoint log a digest of the exact bytes just read."""
    if phase not in ("before", "after") or not re.fullmatch("[0-9a-f]{32}", run):
        raise ValueError("invalid metric phase or round")
    _check_endpoint(base)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def fetch(path):
        url = base + path
        with opener.open(url, timeout=30) as response:
            if response.geturl() != url or response.status != 200:
                raise ValueError("invalid response or redirect during metric collection")
            return response.read()

    original = server_log.read_text(encoding="utf-8", errors="replace")
    seen = [mark[2] for mark in _markers(original) if mark[3] == run]
    if seen != ([] if phase == "before" else ["before"]):
        raise ValueError("reused metric round or missing before record")
    # Bracket both metric scrapes with local hardware readings.
    if rdma and phase == "before":
        sample = _sample_port(run, *rdma)
    data = fetch("/metrics")
    if _RDMA in data:
        raise ValueError("reserved RDMA metric comment in server response")
    if rdma:
        if phase == "after":
            sample = _sample_port(run, *rdma)
        header = " ".join((phase, run, *map(str, sample)))
        data = _RDMA + header.encode("ascii") + b"\n" + data
    digest = hashlib.sha256(data).hexdigest()
    target = f"/v1/models?hcu_metric={phase}.{run}.{digest}"
    fetch(target)
    # A process forwarding stdout may lag behind the HTTP response.
    for _ in range(50):
        log = server_log.read_text(encoding="utf-8", errors="replace")
        if not log.startswith(original):
            raise ValueError("server log replaced during metric capture")
        end = len(original)
        for line in log[end:].splitlines(keepends=True):
            end += len(line)
            if target in line and line.endswith("\n"):
                # Stop at the access record, not a trace or a delayed graph table.
                if any(mark[2:] == (phase, run, digest) for mark in _markers(line)):
                    return data, log[:end]
        time.sleep(0.1)
    raise ValueError("no matching metric access marker; check endpoint, log and access logging")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("before", "after"))
    parser.add_argument("--host", type=ipaddress.ip_address, default="127.0.0.1",
                        help="local service IP literal, e.g. a node's IB address")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--round", help="shared 32-digit lowercase hex ID for P and D before snapshots")
    parser.add_argument("--rdma-side", choices=("prefill", "decode"),
                        help="before only: bind the local producer TX or consumer RX counter")
    parser.add_argument("--rdma-device", help="local RDMA device for --rdma-side")
    parser.add_argument("--rdma-port", type=int, help="local HCA port (default 1)")
    parser.add_argument("--draft-width", type=int,
                        help="before only: verify every fixed-width draft position on each decode engine")
    parser.add_argument("--model", help="served model name for --draft-width")
    parser.add_argument("--expected-decode-engines", type=int,
                        help="decode engine count for --draft-width (default 1)")
    args = parser.parse_args(argv)
    if any(v is not None for v in (args.draft_width, args.model, args.expected_decode_engines)):
        if args.phase != "before" or args.rdma_side == "prefill":
            parser.error("draft preflight is only valid on a standalone or decode before snapshot")
        if not (args.model or "").strip() or args.draft_width is None or args.draft_width < 1:
            parser.error("draft preflight requires --model and a positive --draft-width")
        if args.expected_decode_engines is not None and args.expected_decode_engines < 1:
            parser.error("--expected-decode-engines must be positive")
    rdma = None
    if any(v is not None for v in (args.rdma_side, args.rdma_device, args.rdma_port)):
        if (args.phase != "before" or not args.rdma_side or not args.rdma_device
                or (args.rdma_port is not None and args.rdma_port < 1)):
            parser.error("specify --rdma-side and --rdma-device only on before, with a positive port")
        rdma = (args.rdma_side, args.rdma_device, args.rdma_port or 1)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "before":
        run = args.round if args.round is not None else secrets.token_hex(16)
    else:
        if args.round is not None:
            parser.error("after derives its round from the before files")
        first = (args.out / "eval.before").read_bytes()
        start = (args.out / "evalgraph.before").read_text(encoding="utf-8")
        _, _, run = _begin(start, first)
        sample = _read_port(first, "before", run)
        if sample:
            rdma = sample.side, sample.device, sample.port
    output = args.out / f"eval.{args.phase}"
    graph = args.out / f"evalgraph.{args.phase}"
    endpoint = args.out / "eval.endpoint"
    if output.exists() or graph.exists() or (args.phase == "before" and endpoint.exists()):
        raise ValueError("use a new directory for each measurement")
    host = f"[{args.host}]" if args.host.version == 6 else str(args.host)
    base = f"http://{host}:{args.port}"
    if args.phase == "after" and (
        not endpoint.is_file() or endpoint.read_text(encoding="ascii") != base
    ):
        raise ValueError("metric endpoint missing or changed since before")
    data, log = snapshot(base, args.server_log, args.phase, run, rdma=rdma)
    if args.phase == "after":
        verify_pair(start, log, first, data)
        if rdma:
            rdma_pair(first, data, run)
    else:
        _begin(log, data)
        if args.draft_width is not None:
            try:
                _probe().check_draft_baseline(
                    data.decode("utf-8"), model=args.model, draft_width=args.draft_width,
                    expected_decode_engines=args.expected_decode_engines or 1,
                )
            except ValueError as error:
                parser.error(str(error))
        with endpoint.open("x", encoding="ascii") as stream:
            stream.write(base)
    with output.open("xb") as stream:
        stream.write(data)
    with graph.open("x", encoding="utf-8") as stream:
        stream.write(log)
    print(run)


if __name__ == "__main__":
    main()
