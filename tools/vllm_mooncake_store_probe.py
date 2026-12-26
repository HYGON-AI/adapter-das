# SPDX-License-Identifier: Apache-2.0
"""Prove an external KV round trip between two isolated Mooncake Store engines."""
import argparse
import json
import math
import re
import secrets
import time

from tools.vllm_mooncake_probe import EXTERNAL, metrics, request

PREFIX = "vllm:mooncake_store_operation_"


def snapshot(text):
    counters = {"save_put": 0, "load_get": 0, "errors": 0,
                "external": metrics(text).get(EXTERNAL, 0)}
    for line in text.splitlines():
        if not line.startswith(PREFIX):
            continue
        metric, raw = line.rsplit(None, 1)
        name = metric[len(PREFIX):].split("{", 1)[0]
        if name not in ("bytes_total", "total", "failed_keys_total"):
            continue
        labels = dict(re.findall(r'(\w+)="([^"]*)"', metric))
        operation = labels["operation"]
        value = float(raw)
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid Mooncake Store metric")
        if name == "failed_keys_total" or (name == "total" and labels["status"] != "ok"):
            counters["errors"] += value
        if name == "bytes_total" and labels["status"] == "ok" and operation in ("save_put", "load_get"):
            counters[operation] += value
    return counters


def changes(before, after):
    delta = {key: after[key] - before[key] for key in before}
    if any(v < 0 for v in delta.values()) or delta["errors"]:
        raise ValueError(f"store error or counter reset: {delta}")
    return delta


def verify(writer, reader, expected, cold, warm):
    if cold != expected or warm != expected:
        raise ValueError("writer or reader produced the wrong answer")
    if writer["external"] or writer["load_get"]:
        raise ValueError("cold request unexpectedly read cached KV")
    if not (writer["save_put"] >= reader["load_get"] > 0 and reader["external"] > 0):
        raise ValueError("missing or inconsistent Mooncake Store transfer")
    if writer["errors"] or reader["errors"]:
        raise ValueError("store reported a failed operation")
    return dict(verdict="PASS", writer=writer, reader=reader, answer=warm)


def run(model, writer, reader, timeout=60):
    if writer == reader or not all(1 <= p <= 65535 for p in (writer, reader)):
        raise ValueError("two different local service ports required")
    expected = str(10000 + secrets.randbelow(90000))
    prompt = (f"The receipt number is {expected}. " + "This line contains no numbers. " * 150
              + "Return the receipt number from the first line, digits only.")
    body = dict(model=model, messages=[dict(role="user", content=prompt)], temperature=0,
                max_tokens=32, chat_template_kwargs={"enable_thinking": False},
                cache_salt=secrets.token_hex(16))

    def phase(port, operation):
        base = f"http://127.0.0.1:{port}"
        before = snapshot(request(base + "/metrics"))
        result = json.loads(request(base + "/v1/chat/completions", body))
        choice = result["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError("incomplete generation")
        deadline = time.monotonic() + timeout
        while True:
            delta = changes(before, snapshot(request(base + "/metrics")))
            if delta[operation] and (operation == "save_put" or delta["external"]):
                return delta, choice["message"]["content"].strip()
            if time.monotonic() >= deadline:
                raise ValueError(f"missing {operation} or external KV evidence: {delta}")
            time.sleep(1)

    write, cold = phase(writer, "save_put")
    read, warm = phase(reader, "load_get")
    return verify(write, read, expected, cold, warm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--writer", required=True, type=int)
    parser.add_argument("--reader", required=True, type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.writer, args.reader), sort_keys=True))


if __name__ == "__main__":
    main()
