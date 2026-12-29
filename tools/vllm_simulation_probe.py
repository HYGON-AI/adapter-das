# SPDX-License-Identifier: Apache-2.0
"""Probe an isolated 0.36 benchmark server. Never use for accuracy runs."""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request

from tools.vllm_upstream_gate import write_json


def counters(text):
    """Read only the monotone counters needed for this private endpoint."""
    values = {}
    for line in text.splitlines():
        match = re.fullmatch(
            r"vllm:(prompt_tokens_by_source|spec_decode_num_(?:drafts|draft_tokens|"
            r"accepted_tokens|accepted_tokens_per_pos))_total(?:\{(.*)\})?\s+(\S+)", line)
        if not match:
            continue
        name, labels, raw = match.groups()
        tags = dict(re.findall(r'(\w+)="([^"]*)"', labels or ""))
        key = tags.get("source", name) if name == "prompt_tokens_by_source" else name
        if name.endswith("_per_pos"):
            key += "_" + tags["position"]
        count = float(raw)
        if not count.is_integer() or count < 0:
            raise ValueError(f"invalid counter {key}")
        values[key] = values.get(key, 0) + int(count)
    return values


def verify(kind, before, after):
    """Three 257-token prompts and 97 outputs each. MTP3 accepts [1,1,0]."""
    start, end = counters(before), counters(after)
    delta = {k: end.get(k, 0) - start.get(k, 0) for k in start.keys() | end.keys()}
    if kind == "fill":
        expected = {"external_kv_transfer": 768, "local_compute": 3, "local_cache_hit": 0}
    elif kind == "mtp3":
        expected = {"spec_decode_num_drafts": 96, "spec_decode_num_draft_tokens": 288,
                    "spec_decode_num_accepted_tokens": 192}
        for pos, count in enumerate((96, 96, 0)):
            expected[f"spec_decode_num_accepted_tokens_per_pos_{pos}"] = count
    else:
        raise ValueError("unknown simulation")
    if any(delta.get(key) != count for key, count in expected.items()):
        raise ValueError(f"{kind} expected {expected}, measured {delta}")
    return {key: delta[key] for key in expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["fill", "mtp3"])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"

    def read(path, body=None):
        payload = json.dumps(body).encode() if body else None
        request = urllib.request.Request(base + path, payload, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.read().decode()

    model = json.loads(read("/v1/models"))["data"][0]["id"]
    before = read("/metrics")
    for _ in range(3):
        body = {"model": model, "prompt": random.choices(range(128, 4096), k=257),
                "temperature": 0., "ignore_eos": True, "max_tokens": 97}
        usage = json.loads(read("/v1/completions", body))["usage"]
        if usage["prompt_tokens"] != 257 or usage["completion_tokens"] != 97:
            raise ValueError(f"unexpected usage: {usage}")
    deadline = time.monotonic() + 35
    while True:
        try:
            data = verify(args.kind, before, read("/metrics"))
            break
        except ValueError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)
    result = {"simulation": args.kind, "model": model, "counter_delta": data}
    write_json(args.out, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
