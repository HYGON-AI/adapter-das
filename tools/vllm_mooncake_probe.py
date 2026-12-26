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
SPEC_COUNTERS = (DRAFTS, DRAFT_TOKENS, ACCEPTED)
TRANSFER_COUNTERS = (BYTES, TRANSFERS, EXTERNAL, *ERRORS)
_RUNNING = "num_requests_running"
_LABEL = re.compile(r'\s*([A-Za-z_]\w*)\s*=\s*("(?:[^"\\]|\\.)*")\s*(?:,|$)')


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


def metrics(text):
    values = _Snapshot()
    aggregate = False
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        key, raw = line.rsplit(None, 1)
        name, sep, tags = key[5:].partition("{")
        if name not in (*TRANSFER_COUNTERS, *SPEC_COUNTERS, _RUNNING):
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
        # Core initializes this gauge for every managed engine, even idle ones.
        # Its value is not a counter. A filtered scrape can omit the gauge.
        if name == _RUNNING:
            continue
        value = float(raw)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid counter {name}")
        if engine is None:
            aggregate = True
        else:
            if name in series:
                raise ValueError(f"duplicate metric {name} for engine {engine}")
            series[name] = value
        values[name] = values.get(name, 0) + value
    if aggregate and values.engines:
        raise ValueError("mixed aggregate and per-engine metrics")
    return values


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


def validate(before, after, reference, answer, expected):
    if reference != expected or answer != reference:
        raise ValueError(f"unexpected answer {reference=!r}, {answer=!r}")
    return transfer_deltas(before, after)


def transfer_deltas(before, after):
    """Validate both ends of a transfer window with no other traffic."""
    receipt = {}
    counts = {side: len(getattr(before[side], "engines", {}))
              for side in ("prefill", "decode")}
    if bool(counts["prefill"]) != bool(counts["decode"]):
        raise ValueError("mixed aggregate and per-engine snapshots")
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


def rdma_bytes(device, side, port):
    """Local HCA counters are in units of four octets, including other traffic."""
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", device) or port < 1:
        raise ValueError("invalid local RDMA device or port")
    counter = "port_rcv_data" if side == "decode" else "port_xmit_data"
    path = Path("/sys/class/infiniband", device, "ports", str(port), "counters", counter)
    return 4 * int(path.read_text())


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
    if not isinstance(args.chat_template_kwargs, dict):
        parser.error("--chat-template-kwargs must be a JSON object")
    try:
        urls = endpoints(args)
    except ValueError as exc:
        parser.error(str(exc))
    expected = str(10000 + secrets.randbelow(90000))
    prompt = (f"The receipt number is {expected}. " +
              "This line contains no numbers. " * 150 +
              "Return the receipt number from the first line, digits only.")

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
    if args.rdma_device:
        start = rdma_bytes(args.rdma_device, args.rdma_side, args.rdma_port)
    answer = chat("proxy")
    # Worker statistics can lag the HTTP response by a logging interval.
    for attempt in range(31):
        try:
            after = snapshot()
            deltas = validate(before, after, reference, answer, expected)
            if args.draft_width is not None:
                deltas["speculative"] = speculative_deltas(
                    before["decode"], after["decode"], args.draft_width)
            if args.rdma_device:
                end = rdma_bytes(args.rdma_device, args.rdma_side, args.rdma_port)
                if end < start:
                    raise ValueError("RDMA counter reset")
                if end - start < max(deltas[side][BYTES] for side in ("prefill", "decode")):
                    raise ValueError("no matching local RDMA traffic")
                deltas["rdma"] = dict(device=args.rdma_device, port=args.rdma_port,
                                      side=args.rdma_side, counter_bytes=end - start)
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
