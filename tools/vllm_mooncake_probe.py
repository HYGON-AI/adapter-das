# SPDX-License-Identifier: Apache-2.0
"""Check one isolated vLLM Mooncake P/D pair against a standalone server."""

import argparse
import ipaddress
import json
import math
from pathlib import Path
import re
import secrets
import time
import urllib.request

BYTES = "mooncake_bytes_transferred_sum"
TRANSFERS = "mooncake_bytes_transferred_count"
EXTERNAL = "prompt_tokens_by_source_total"
ERRORS = ("mooncake_num_failed_recvs_total", "mooncake_num_failed_transfers_total",
          "mooncake_num_kv_expired_reqs_total")


DRAFTS = "spec_decode_num_drafts_total"
DRAFT_TOKENS = "spec_decode_num_draft_tokens_total"
ACCEPTED = "spec_decode_num_accepted_tokens_total"
VERIFIED = "spec_decode_num_verified_tokens_total"
ACCEPTED_POS = "spec_decode_num_accepted_tokens_per_pos_total"
VERIFIED_POS = "spec_decode_num_verified_tokens_per_pos_total"
SPEC_COUNTERS = (DRAFTS, DRAFT_TOKENS, ACCEPTED)
TRANSFER_COUNTERS = (BYTES, TRANSFERS, EXTERNAL, *ERRORS)
_GAUGES = ("num_requests_running", "num_requests_waiting")
_LABEL = re.compile(r'\s*([A-Za-z_]\w*)\s*=\s*("(?:[^"\\]|\\.)*")\s*(?:,|$)')


class EngineBusyError(ValueError):
    """All required scheduler gauges exist, but the service has not drained."""


_DSPARK_WORKER = (
    r"\(Worker_DP(?P<dp>0|[1-9][0-9]*)_EP(?P=dp) pid=(?P<pid>[1-9][0-9]*)\) "
    r"INFO [0-9:., -]+\[mooncake_layer_split\.py:[0-9]+\] DSpark Mooncake "
)
_DSPARK_LAYOUT = re.compile(
    _DSPARK_WORKER + r"groups producer=False rank=0 draft=\(([0-9, ]+)\) main=\(([0-9, ]+)\)"
)
_DSPARK_RECEIPT = re.compile(
    _DSPARK_WORKER + r"received req=chatcmpl-(?P<key>[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})"
    r"-[0-9a-f]{8} transfer=xfer-(?P=key) draft_pages=\{(?P<pages>[0-9:, ]+)\} bytes=(?P<size>[1-9][0-9]*)"
)


def dspark_receipt_window(before: str, after: str, *, expected_requests: int, expected_decode_engines: int):
    """Check completed D-side requests independently of producer RDMA submissions."""
    if (type(expected_requests) is not int or type(expected_decode_engines) is not int
            or not 0 < expected_decode_engines <= expected_requests):
        raise ValueError("expected positive request and active decode engine counts")
    if not before.endswith("\n") or not after.startswith(before) or not after.endswith("\n"):
        raise ValueError("expected complete, append-only DSpark log snapshots")
    delta = re.sub(r"\x1b\[[0-9;]*m", "", after[len(before):])
    baseline = re.sub(r"\x1b\[[0-9;]*m", "", before)
    workers, layout = {}, None
    for line in baseline.splitlines():
        if "DSpark Mooncake groups" not in line:
            continue
        match = _DSPARK_LAYOUT.fullmatch(line.strip())
        if not match or match["dp"] in workers or match["pid"] in workers.values():
            raise ValueError("missing or ambiguous DSpark decode worker")
        workers[match["dp"]] = match["pid"]
        draft, main = (tuple(map(int, s.rstrip(",").split(","))) for s in match.groups()[-2:])
        if (sorted(draft + main) != list(range(len(draft) + len(main)))
                or layout is not None and layout != (draft, main)):
            raise ValueError("inconsistent DSpark cache group layout")
        layout = draft, main
    if set(workers) != set(map(str, range(expected_decode_engines))):
        raise ValueError("incomplete DSpark decode engine set")

    # The proxy's transfer UUID is the external chat request ID. Core adds
    # an eight-hex suffix to its internal request ID. Never publish either.
    previous = set(re.findall(r"DSpark Mooncake received req=\S+ transfer=xfer-(\S+)", baseline))
    seen = set()
    pages = dict.fromkeys(map(str, layout[0]), 0)
    counts, sizes = dict.fromkeys(workers, 0), dict.fromkeys(workers, 0)
    for line in delta.splitlines():
        if "DSpark Mooncake groups" in line:
            raise ValueError("DSpark worker re-registered in the scoring window")
        if "DSpark Mooncake received" not in line:
            continue
        match = _DSPARK_RECEIPT.fullmatch(line.strip())
        if not match or workers.get(match["dp"]) != match["pid"]:
            raise ValueError("invalid DSpark receipt or worker identity")
        if match["key"] in previous or match["key"] in seen:
            raise ValueError("duplicate DSpark request or transfer")
        seen.add(match["key"])
        groups = set()
        page_count = 0
        for pair in match["pages"].split(","):
            item = re.fullmatch(r"\s*([0-9]+):\s*([1-9][0-9]*)", pair)
            if not item or item[1] not in pages or item[1] in groups:
                raise ValueError("invalid DSpark draft group or page count")
            groups.add(item[1])
            count = int(item[2])
            pages[item[1]] += count
            page_count += count
        if groups != pages.keys():
            raise ValueError("missing DSpark draft groups")
        # Each registered draft page carries a nonempty block. Its actual
        # byte size depends on the checkpoint and may differ between groups.
        size = int(match["size"])
        if size < page_count:
            raise ValueError("DSpark draft bytes smaller than page count")
        counts[match["dp"]] += 1
        sizes[match["dp"]] += size
    if len(seen) != expected_requests or not all(counts.values()):
        raise ValueError("unexpected DSpark request count or inactive decode engine")
    return dict(verdict="PASS", requests=sum(counts.values()), unique_transfers=len(seen),
                decode_engines=len(workers), draft_groups=list(layout[0]), draft_pages=pages,
                draft_bytes=sum(sizes.values()), requests_per_engine=counts, draft_bytes_per_engine=sizes)


class _Snapshot(dict):
    """Keep the existing totals API and the series behind each scrape."""

    def __init__(self):
        super().__init__()
        self.engines = {}


def _labels(raw):
    labels = {}
    pos = 0
    while pos < len(raw):
        match = _LABEL.match(raw, pos)
        if not match or match[1] in labels:
            raise ValueError("invalid Prometheus labels")
        labels[match[1]] = json.loads(match[2])
        pos = match.end()
    return labels


def metrics(text, *, position_width=None):
    values = _Snapshot()
    aggregate = False
    counters = (*TRANSFER_COUNTERS, *SPEC_COUNTERS, *_GAUGES)
    if position_width is not None:
        counters += (VERIFIED, ACCEPTED_POS, VERIFIED_POS)
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        key, raw = line.rsplit(None, 1)
        name, sep, tags = key[5:].partition("{")
        if name not in counters:
            continue
        if sep and not tags.endswith("}"):
            raise ValueError(f"invalid metric labels {name}")
        labels = _labels(tags[:-1])
        if name == EXTERNAL and labels.get("source") != "external_kv_transfer":
            continue
        engine = labels.get("engine")
        if engine is not None:
            if not engine:
                raise ValueError("empty engine label")
            series = values.engines.setdefault((labels.get("model_name"), engine), {})
        value = float(raw)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid counter {name}")
        if position_width is not None and name in (*SPEC_COUNTERS, VERIFIED, ACCEPTED_POS, VERIFIED_POS):
            if not value.is_integer():
                raise ValueError(f"non-integral token counter {name}")
            if name in (ACCEPTED_POS, VERIFIED_POS):
                pos = labels.get("position", "")
                if not re.fullmatch(r"0|[1-9][0-9]*", pos) or int(pos) >= position_width:
                    raise ValueError(f"invalid draft position {pos!r}")
                name = f"{name}:{pos}"
            elif "position" in labels:
                raise ValueError(f"unexpected position on total {name}")
        if engine is None:
            aggregate = True
        else:
            if name in series:
                raise ValueError(f"duplicate metric {name} for engine {engine}")
            series[name] = value
        # Scheduler gauges identify even idle engines. Never sum them into
        # the counter totals or take differences between two gauge readings.
        if name not in _GAUGES:
            values[name] = values.get(name, 0) + value
    if aggregate and values.engines:
        raise ValueError("mixed aggregate and per-engine metrics")
    return values


def check_engines(before, after, *, side="decode", expected_engines=None,
                  require_idle=False, expected_model=None):
    """Check the managed engines, not the number of physical worker ranks."""
    start = getattr(before, "engines", {})
    end = getattr(after, "engines", {})
    if start.keys() != end.keys():
        raise ValueError(f"{side} metric engine set changed")
    strict = require_idle or expected_engines is not None or expected_model is not None
    if not start:
        if strict:
            raise ValueError(f"Expected per-engine {side} metrics with engine labels")
        return None  # Historical aggregate-only reports.
    if expected_engines is not None:
        if type(expected_engines) is not int or expected_engines < 1:
            raise ValueError("expected_engines must be a positive integer")
        if len(start) != expected_engines:
            raise ValueError(f"Expected {expected_engines} {side} engines, observed {len(start)}")
    models = {model for model, _ in start}
    if len(models) != 1 or (strict and not all(models)):
        raise ValueError(f"{side} model_name missing or ambiguous")
    model = models.pop()
    if expected_model is not None and model != expected_model:
        raise ValueError(f"{side} model_name {model!r} differs from {expected_model!r}")
    if side == "decode" and {idx for _, idx in start} != set(map(str, range(len(start)))):
        raise ValueError(f"{side} engine IDs must be 0..{len(start) - 1}")
    if require_idle:
        busy = None
        for name, scrape in (("before", start), ("after", end)):
            for identity, series in scrape.items():
                for gauge in _GAUGES:
                    if gauge not in series:
                        raise ValueError(f"missing metric {side} {identity} {gauge} {name}")
                    if series[gauge] and busy is None:
                        busy = f"no idle {side} {name}: {identity} {gauge}={series[gauge]}"
        if busy:
            raise EngineBusyError(busy)
    return model


def _engine_deltas(before, after, counters, side):
    # Historical snapshots have only totals. Never mix them with engine data.
    start = getattr(before, "engines", None) or {None: before}
    end = getattr(after, "engines", None) or {None: after}
    if start.keys() != end.keys():
        raise ValueError(f"{side} metric engine set changed")
    for identity, previous in start.items():
        current = end[identity]
        delta = {}
        for name in counters:
            if name not in previous or name not in current:
                raise ValueError(f"missing metric {side} {identity} {name}")
            change = current[name] - previous[name]
            if change < 0 or (name in ERRORS and change):
                raise ValueError(f"counter reset or error {side} {identity} {name} {change}")
            delta[name] = change
        yield delta


def speculative_deltas(before, after, width):
    """Only attribute decode work observed between the two snapshots."""
    if width < 1:
        raise ValueError("invalid draft width")
    change = dict.fromkeys(SPEC_COUNTERS, 0)
    for delta in _engine_deltas(before, after, SPEC_COUNTERS, "decode"):
        if delta[DRAFT_TOKENS] != width * delta[DRAFTS]:
            raise ValueError("unexpected draft width")
        if delta[ACCEPTED] > delta[DRAFT_TOKENS]:
            raise ValueError("invalid acceptance counters")
        for key in SPEC_COUNTERS:
            change[key] += delta[key]
    if not change[DRAFTS] or not change[DRAFT_TOKENS]:
        raise ValueError("no speculative decoding observed")
    return change


def _draft_counters(width):
    return (*SPEC_COUNTERS, VERIFIED,
            *(f"{key}:{i}" for key in (ACCEPTED_POS, VERIFIED_POS) for i in range(width)))


def check_draft_baseline(text, *, model, draft_width, expected_decode_engines=1):
    """Require all position series before spending a full evaluation window.

    A fresh Rust frontend exposes totals before the first draft has created
    the position series. A missing series cannot serve as a zero baseline.
    Historical counts do not establish acceptance during the upcoming run.
    """
    if not model or type(draft_width) is not int or draft_width < 1:
        raise ValueError("expected a model and a positive draft width")
    if type(expected_decode_engines) is not int or expected_decode_engines < 1:
        raise ValueError("expected_decode_engines must be a positive integer")
    snapshot = metrics(text, position_width=draft_width)
    check_engines(snapshot, snapshot, expected_model=model,
                  expected_engines=expected_decode_engines, require_idle=True)
    for identity, series in snapshot.engines.items():
        for key in _draft_counters(draft_width):
            if key not in series:
                raise ValueError(f"missing metric {identity} {key}, warm up each engine "
                                 "and take a new idle snapshot before evaluation")


def draft_position_deltas(before, after, width):
    """Check a fixed-width draft window per engine before merging position totals."""
    positions = range(width)
    accepted = [0] * width
    verified = [0] * width
    for delta in _engine_deltas(before, after, _draft_counters(width), "decode"):
        a = [int(delta[f"{ACCEPTED_POS}:{i}"]) for i in positions]
        v = [int(delta[f"{VERIFIED_POS}:{i}"]) for i in positions]
        if sum(a) != delta[ACCEPTED] or sum(v) != delta[VERIFIED] or sum(v) != delta[DRAFT_TOKENS]:
            raise ValueError("draft position sums differ from token totals")
        for i in positions:
            if v[i] != delta[DRAFTS] or a[i] > v[i] or (i and a[i] > a[i - 1]):
                raise ValueError(f"inconsistent draft counters at position {i}")
            accepted[i] += a[i]
            verified[i] += v[i]
    if not all(accepted):
        raise ValueError("not all draft positions were accepted in the window")
    return {"accepted_by_position": accepted, "verified_by_position": verified}


def validate(before, after, reference, answer, expected, *, require_idle=False, expected_model=None,
             expected_decode_engines=None):
    if reference != expected or answer != reference:
        raise ValueError(f"unexpected answer {reference=!r}, {answer=!r}")
    return transfer_deltas(before, after, require_idle=require_idle, expected_model=expected_model,
                           expected_decode_engines=expected_decode_engines)


def transfer_deltas(before, after, *, expected_decode_engines=None, require_idle=False,
                    expected_model=None):
    """Validate both ends of a transfer window with no other traffic."""
    receipt = {}
    counts = {side: len(getattr(before[side], "engines", {}))
              for side in ("prefill", "decode")}
    if bool(counts["prefill"]) != bool(counts["decode"]):
        raise ValueError("mixed aggregate and per-engine snapshots")
    model = check_engines(before["decode"], after["decode"],
                          expected_engines=expected_decode_engines,
                          require_idle=require_idle, expected_model=expected_model)
    check_engines(before["prefill"], after["prefill"], side="prefill",
                  require_idle=require_idle, expected_model=model)
    for side in ("prefill", "decode"):
        totals = dict.fromkeys(TRANSFER_COUNTERS, 0)
        for delta in _engine_deltas(before[side], after[side], TRANSFER_COUNTERS, side):
            if bool(delta[BYTES]) != bool(delta[TRANSFERS]):
                raise ValueError(f"no matching Mooncake transfer count and bytes on {side}")
            for key in TRANSFER_COUNTERS:
                totals[key] += delta[key]
        receipt[side] = totals
    if not any(side[BYTES] > 0 and side[TRANSFERS] > 0 for side in receipt.values()):
        raise ValueError("no completed Mooncake transfer")
    if receipt["decode"][EXTERNAL] <= 0:
        raise ValueError("no external KV consumed on decode")
    if counts["prefill"]:
        receipt["engines_checked"] = counts
        if model:
            receipt["model_name"] = model
    return receipt


def request(url, data=None):
    headers = {"Content-Type": "application/json"}
    payload = json.dumps(data).encode() if data else None
    with urllib.request.urlopen(urllib.request.Request(url, payload, headers),
                                timeout=180) as response:
        return response.read().decode()


def endpoints(args):
    urls = {}
    for name in ("prefill", "decode", "proxy", "reference"):
        if name == "reference" and getattr(args, "direct_decode_reference", False):
            continue
        host = ipaddress.ip_address(getattr(args, name + "_host"))
        port = getattr(args, name)
        if not 1 <= port <= 65535:
            raise ValueError("invalid service port")
        address = f"[{host}]" if host.version == 6 else str(host)
        urls[name] = f"http://{address}:{port}"
    if len(set(urls.values())) != len(urls):
        raise ValueError("use distinct service endpoints")
    if getattr(args, "direct_decode_reference", False):
        urls["reference"] = urls["decode"]
    return urls


def read_rdma_bytes(path):
    """Read one sysfs port counter, live or saved. Each unit is four octets."""
    raw = path.read_text().strip()
    if not re.fullmatch(r"[0-9]+", raw):
        raise ValueError("expected one nonnegative integer RDMA counter")
    return 4 * int(raw)


def rdma_delta_bytes(start, end, deltas):
    """Port-wide traffic must cover the transfer. It may include unrelated traffic."""
    if end < start:
        raise ValueError("RDMA counter reset")
    if end - start < max(deltas[side][BYTES] for side in ("prefill", "decode")):
        raise ValueError("no matching local RDMA traffic")
    return end - start


def rdma_bytes(device, side, port):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", device) or port < 1:
        raise ValueError("invalid local RDMA device or port")
    counter = "port_rcv_data" if side == "decode" else "port_xmit_data"
    path = Path("/sys/class/infiniband", device, "ports", str(port), "counters", counter)
    return read_rdma_bytes(path)


def receipt_prompt(expected):
    """Keep the random key in the first line and require an exact plain-text reply."""
    return (f"The receipt number is {expected}.\n" + "This line contains no numbers. " * 150
            + "\nCopy the receipt number from the first line. Reply with exactly five ASCII digits. "
            "No Markdown, bold, punctuation, spaces or explanation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--reference", type=int)
    reference.add_argument("--direct-decode-reference", action="store_true",
                           help="compare against D without KV transfer and with a fresh cache salt")
    parser.add_argument("--chat-template-kwargs", type=json.loads,
                        default={"enable_thinking": False},
                        help="JSON object accepted by the checkpoint chat template")
    parser.add_argument("--max-tokens", type=int, default=32,
                        help="generation limit for both reference and proxy (default: 32)")
    parser.add_argument("--draft-width", type=int, help="require this many proposed tokens per draft")
    parser.add_argument("--expected-decode-engines", type=int,
                        help="require exactly this many managed D engines in both snapshots")
    for name in ("prefill", "decode", "proxy", "reference"):
        if name != "reference":
            parser.add_argument("--" + name, type=int, required=True)
        parser.add_argument("--" + name + "-host", default="127.0.0.1")
    parser.add_argument("--rdma-device", help="local HCA, e.g. mlx5_1")
    parser.add_argument("--rdma-port", type=int, default=1)
    parser.add_argument("--rdma-side", choices=["prefill", "decode"], default="decode")
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be a positive integer")
    if args.expected_decode_engines is not None and args.expected_decode_engines < 1:
        parser.error("--expected-decode-engines must be a positive integer")
    if not isinstance(args.chat_template_kwargs, dict):
        parser.error("--chat-template-kwargs must be a JSON object")
    try:
        urls = endpoints(args)
    except ValueError as exc:
        parser.error(str(exc))
    expected = str(10000 + secrets.randbelow(90000))
    prompt = receipt_prompt(expected)

    def snapshot():
        return {side: metrics(request(urls[side] + "/metrics"))
                for side in ("prefill", "decode")}

    def chat(side):
        data = {"model": args.model, "temperature": 0, "max_tokens": args.max_tokens,
                "chat_template_kwargs": args.chat_template_kwargs,
                "messages": [{"role": "user", "content": prompt}]}
        if side == "reference" and args.direct_decode_reference:
            data["cache_salt"] = secrets.token_hex(16)
        result = json.loads(request(urls[side] + "/v1/chat/completions", data))
        choice = result["choices"][0]
        reason = choice.get("finish_reason")
        if reason != "stop":
            raise ValueError(f"incomplete generation on {side} (finish_reason={reason!r}, "
                             f"--max-tokens={args.max_tokens})")
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            content = "".join(part["text"] for part in content
                              if isinstance(part, dict) and part.get("type") == "text"
                              and isinstance(part.get("text"), str))
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{side} returned no final text in message.content "
                             f"(--max-tokens={args.max_tokens})")
        return content.strip()

    # A direct request also increments the consumer's draft counters.
    # Take both transfer snapshots first in this mode.
    reference = expected if args.direct_decode_reference else chat("reference")
    before = snapshot()
    for side, values in before.items():
        check_engines(values, values, side=side, require_idle=True, expected_model=args.model,
                      expected_engines=args.expected_decode_engines if side == "decode" else None)
    if args.rdma_device:
        start = rdma_bytes(args.rdma_device, args.rdma_side, args.rdma_port)
    answer = chat("proxy")
    # Worker statistics can lag the HTTP response by a logging interval.
    for attempt in range(31):
        try:
            after = snapshot()
            deltas = validate(before, after, reference, answer, expected,
                              require_idle=True, expected_model=args.model,
                              expected_decode_engines=args.expected_decode_engines)
            if args.draft_width is not None:
                deltas["speculative"] = speculative_deltas(
                    before["decode"], after["decode"], args.draft_width)
            if args.rdma_device:
                end = rdma_bytes(args.rdma_device, args.rdma_side, args.rdma_port)
                deltas["rdma"] = dict(device=args.rdma_device, port=args.rdma_port,
                                      side=args.rdma_side,
                                      counter_bytes=rdma_delta_bytes(start, end, deltas))
        except ValueError as error:
            if attempt == 30 or not str(error).startswith("no "):
                raise
            time.sleep(1)
        else:
            if args.direct_decode_reference:
                reference = chat("reference")
                if reference != answer:
                    raise ValueError(f"direct decode answer differs: {reference!r} vs {answer!r}")
            print(json.dumps(dict(model=args.model, reference=reference, answer=answer,
                                  direct_decode_reference=args.direct_decode_reference,
                                  deltas=deltas), sort_keys=True))
            return


if __name__ == "__main__":
    main()
