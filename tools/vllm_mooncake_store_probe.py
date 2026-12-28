# SPDX-License-Identifier: Apache-2.0
"""Prove an external KV round trip between two isolated Mooncake Store engines."""
import argparse
import json
import math
import secrets
import time

from tools.vllm_mooncake_probe import (
    EXTERNAL, EngineBusyError, _labels, check_engines, metrics, request,
)

PREFIX = "vllm:mooncake_store_operation_"
FIELDS = ("total", "keys_total", "bytes_total", "failed_keys_total")
TRANSFERS = ("save_put", "load_get")


class _StoreSnapshot(dict):
    """Preserve the totals API and the labels needed to detect hidden errors."""

    def __init__(self, core):
        super().__init__(save_put=0, load_get=0, errors=0, external=core.get(EXTERNAL, 0))
        self.engines = core.engines
        self.operations = {}


def snapshot(text, *, expected_model=None):
    counters = _StoreSnapshot(metrics(text))
    if expected_model is not None:
        check_engines(counters, counters, side="store", expected_model=expected_model)
    for line in text.splitlines():
        if not line.startswith(PREFIX):
            continue
        metric, raw = line.rsplit(None, 1)
        name, _, raw_labels = metric[len(PREFIX):].partition("{")
        if name not in FIELDS:
            continue
        if not raw_labels.endswith("}"):
            raise ValueError("invalid Mooncake Store labels")
        labels = _labels(raw_labels[:-1])
        owner = labels.get("model_name"), labels.get("engine")
        operation, status = labels.get("operation"), labels.get("status")
        if not all(owner) or owner not in counters.engines or not operation or not status:
            raise ValueError("missing or mismatched Mooncake Store owner or operation labels")
        series = counters.operations.setdefault((owner, operation, status), {})
        if name in series:
            raise ValueError(f"duplicate Mooncake Store metric {name}")
        value = float(raw)
        if not math.isfinite(value) or value < 0 or not value.is_integer():
            raise ValueError("invalid Mooncake Store metric")
        series[name] = value
        if name == "failed_keys_total" or (name == "total" and status != "ok"):
            counters["errors"] += value
        if name == "bytes_total" and status == "ok" and operation in TRANSFERS:
            counters[operation] += value
    for key, series in counters.operations.items():
        if len(series) != len(FIELDS):
            raise ValueError(f"incomplete Mooncake Store operation metrics {key}")
    return counters


def changes(before, after, *, last=None):
    # The busy and partially published scrapes count for monotonicity, even
    # though the request's deltas always start at the original idle snapshot.
    if last is None:
        last = before
    model = check_engines(before, after, side="store")
    if not model or last.operations.keys() - after.operations.keys():
        raise ValueError("missing Mooncake Store model or operation metrics")
    external = set()
    for owner, previous in before.engines.items():
        current = after.engines[owner]
        if EXTERNAL not in previous or EXTERNAL not in current:
            raise ValueError(f"missing external KV metric {owner}")
        if current[EXTERNAL] < last.engines[owner][EXTERNAL]:
            raise ValueError(f"external KV counter reset {owner}")
        if current[EXTERNAL] > previous[EXTERNAL]:
            external.add(owner)
    delta = {key: after[key] - before[key] for key in before}
    delta["model_name"] = model
    loads = set()
    for key, series in after.operations.items():
        owner, operation, status = key
        # Core creates all four counters together on the first RPC.
        previous = before.operations.get(key, {})
        values = [series[name] - previous.get(name, 0) for name in FIELDS]
        calls, keys, size, failures = values
        prior = last.operations.get(key, {})
        if (any(series[name] < prior.get(name, 0) for name in FIELDS)
                or failures or (status != "ok" and any(values))):
            raise ValueError(f"store error or counter reset: {key} {values}")
        if operation in TRANSFERS and any(values):
            if not (calls and keys and size):
                raise ValueError(f"inconsistent Mooncake Store calls, keys and bytes: {key}")
            if operation == "load_get":
                loads.add(owner)
            for suffix, number in (("calls", calls), ("keys", keys)):
                field = f"{operation}_{suffix}"
                delta[field] = delta.get(field, 0) + number
    # Either counter can arrive first. phase() waits for both before passing.
    if loads and external and loads != external:
        raise ValueError("load_get and external KV belong to different engines")
    # Check ownership, monotonicity and operation failures before retrying
    # a busy endpoint. A later scrape must never hide malformed evidence.
    check_engines(before, after, side="store", require_idle=True)
    return delta


def verify(writer, reader, expected, cold, warm):
    if cold != expected or warm != expected:
        raise ValueError("writer or reader produced the wrong answer")
    if writer["external"] or writer["load_get"]:
        raise ValueError("cold request unexpectedly read cached KV")
    if writer.get("model_name") != reader.get("model_name"):
        raise ValueError("writer and reader model_name differ")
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
        before = snapshot(request(base + "/metrics"), expected_model=model)
        check_engines(before, before, side="store", require_idle=True)
        result = json.loads(request(base + "/v1/chat/completions", body))
        choice = result["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError("incomplete generation")
        deadline = time.monotonic() + timeout
        last = before
        while True:
            after = snapshot(request(base + "/metrics"))
            try:
                delta = changes(before, after, last=last)
            except EngineBusyError:
                if time.monotonic() >= deadline:
                    raise
            else:
                if delta[operation] and (operation == "save_put" or delta["external"]):
                    return delta, choice["message"]["content"].strip()
                if time.monotonic() >= deadline:
                    raise ValueError(f"missing {operation} or external KV evidence: {delta}")
            last = after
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
