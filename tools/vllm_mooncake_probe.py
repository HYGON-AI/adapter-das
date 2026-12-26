# SPDX-License-Identifier: Apache-2.0
"""Check one isolated vLLM Mooncake P/D pair against a standalone server."""

import argparse
import json
import math
import secrets
import time
import urllib.request

BYTES = "mooncake_bytes_transferred_sum"
TRANSFERS = "mooncake_bytes_transferred_count"
EXTERNAL = "prompt_tokens_by_source_total"
ERRORS = ("mooncake_num_failed_recvs_total", "mooncake_num_failed_transfers_total",
          "mooncake_num_kv_expired_reqs_total")


def metrics(text):
    values = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        key, raw = line.rsplit(None, 1)
        name = key[5:].split("{", 1)[0]
        if name not in (BYTES, TRANSFERS, EXTERNAL, *ERRORS):
            continue
        if name == EXTERNAL and 'source="external_kv_transfer"' not in key:
            continue
        value = float(raw)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid counter {name}")
        values[name] = values.get(name, 0) + value
    return values


def validate(before, after, reference, answer, expected):
    if reference != expected or answer != reference:
        raise ValueError(f"unexpected answer {reference=!r}, {answer=!r}")
    receipt = {}
    for side in ("prefill", "decode"):
        deltas = {}
        for key in (BYTES, TRANSFERS, EXTERNAL, *ERRORS):
            if key not in before[side] or key not in after[side]:
                raise ValueError(f"missing metric {side} {key}")
            change = after[side][key] - before[side][key]
            if change < 0 or (key in ERRORS and change):
                raise ValueError(f"counter reset or error {side} {key} {change}")
            deltas[key] = change
        receipt[side] = deltas
    if not any(side[BYTES] > 0 and side[TRANSFERS] > 0 for side in receipt.values()):
        raise ValueError("no completed Mooncake transfer")
    if receipt["decode"][EXTERNAL] <= 0:
        raise ValueError("no external KV consumed on decode")
    return receipt


def request(url, data=None):
    headers = {"Content-Type": "application/json"}
    payload = json.dumps(data).encode() if data else None
    with urllib.request.urlopen(urllib.request.Request(url, payload, headers),
                                timeout=180) as response:
        return response.read().decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    for name in ("prefill", "decode", "proxy", "reference"):
        parser.add_argument("--" + name, type=int, required=True)
    args = parser.parse_args()
    ports = {name: value for name, value in vars(args).items() if name != "model"}
    if len(set(ports.values())) != 4:
        parser.error("use four distinct ports on localhost")
    urls = {name: f"http://127.0.0.1:{port}" for name, port in ports.items()}
    expected = str(10000 + secrets.randbelow(90000))
    prompt = (f"The receipt number is {expected}. " +
              "This line contains no numbers. " * 150 +
              "Return the receipt number from the first line, digits only.")

    def snapshot():
        return {side: metrics(request(urls[side] + "/metrics"))
                for side in ("prefill", "decode")}

    def chat(side):
        data = {"model": args.model, "temperature": 0, "max_tokens": 32,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": prompt}]}
        result = json.loads(request(urls[side] + "/v1/chat/completions", data))
        choice = result["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError("incomplete generation")
        return choice["message"]["content"].strip()

    reference = chat("reference")
    before = snapshot()
    answer = chat("proxy")
    # Worker statistics can lag the HTTP response by a logging interval.
    for attempt in range(31):
        try:
            deltas = validate(before, snapshot(), reference, answer, expected)
        except ValueError as error:
            if attempt == 30 or not str(error).startswith("no "):
                raise
            time.sleep(1)
        else:
            print(json.dumps(dict(model=args.model, reference=reference, answer=answer,
                                  deltas=deltas), sort_keys=True))
            return


if __name__ == "__main__":
    main()
