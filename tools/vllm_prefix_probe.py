# SPDX-License-Identifier: Apache-2.0
"""Measure automatic prefix caching on one isolated local vLLM engine."""
import argparse
import json
import math
import secrets
import time
import urllib.request

from tools.vllm_mooncake_probe import _labels, request


def counters(text, model, rank):
    values = {}
    for line in text.splitlines():
        key, sep, rest = line.partition("{")
        if not sep or key not in ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"):
            continue
        raw, sep, number = rest.rpartition("}")
        if not sep:
            raise ValueError("malformed prefix metric")
        labels = _labels(raw)
        if labels.get("model_name") != model or labels.get("engine") != str(rank):
            continue
        value = float(number)
        if key in values or not math.isfinite(value) or value < 0 or not value.is_integer():
            raise ValueError("duplicate or invalid prefix metric")
        values[key] = int(value)
    if len(values) != 2:
        raise ValueError("missing per-engine prefix metrics")
    return values["vllm:prefix_cache_hits_total"], values["vllm:prefix_cache_queries_total"]


def measure(fetch, generate, *, extend=None):
    """Compare identical requests, optionally after priming a shorter prompt."""
    first, fresh = secrets.token_hex(16), secrets.token_hex(16)
    hits, outputs, lengths = [], [], []
    requests = [(generate, first), (generate, first), (generate, fresh)]
    if extend is not None:
        requests = [(generate, first), (extend, first), (extend, fresh), (extend, first)]
    for send, salt in requests:
        h0, q0 = fetch()
        reply = send(salt)
        choices = reply.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("expected one completion")
        choice = choices[0]
        ids = choice.get("token_ids")
        size = (reply.get("usage") or {}).get("prompt_tokens")
        if (choice.get("finish_reason") != "length" or not isinstance(ids, list)
                or len(ids) != 8 or not all(type(i) is int and i >= 0 for i in ids)
                or type(size) is not int or size <= 0):
            raise ValueError("incomplete prefix probe or missing token IDs")
        deadline = time.monotonic() + 15
        while True:
            h1, q1 = fetch()
            if h1 < h0 or q1 < q0:
                raise ValueError("prefix counters reset")
            if q1 > q0:
                break
            if time.monotonic() >= deadline:
                raise ValueError("no prefix query observed on requested engine")
            time.sleep(0.2)
        if q1 - q0 != size or h1 - h0 > size:
            raise ValueError("prefix counters do not match this request")
        hits.append(h1 - h0)
        outputs.append(ids)
        lengths.append(size)
    if extend is not None:
        if not lengths[0] < lengths[1] == lengths[2] == lengths[3]:
            raise ValueError("expected a longer, stable continuation prompt")
        cold, warm, isolated, replay = hits
        stable = outputs[1] == outputs[2] == outputs[3]
        # A cached generation can also overlap the continuation. Report the
        # observed count rather than assuming a particular physical block size.
        ok = cold == isolated == 0 and warm > 0 and replay > 0 and stable
        return dict(prompt_tokens=lengths[0], extended_tokens=lengths[1],
                    hits=hits, identical_token_ids=stable, verdict="PASS" if ok else "FAIL")
    if len(set(lengths)) != 1:
        raise ValueError("prefix prompt changed between runs")
    cold, warm, isolated = hits
    stable = outputs[0] == outputs[1] == outputs[2]
    return dict(prompt_tokens=lengths[0], hits=hits, identical_token_ids=stable,
                verdict="PASS" if cold == isolated == 0 and warm > 0 and stable else "FAIL")


def run(model, port, rank=0, *, extend_prompt=False):
    if not 0 < port < 65536 or rank < 0:
        raise ValueError("invalid port or DP rank")
    base = f"http://127.0.0.1:{port}"
    prompt = ("Here is an archive of numbered entries.\n"
              + "".join(f"Entry {i} has been checked.\n" for i in range(420))
              + "Continue counting by ones: 1, 2, 3, 4, 5, 6, 7,")

    def generate(salt, text=prompt):
        data = dict(model=model, prompt=text, temperature=0, max_tokens=8,
                    ignore_eos=True, return_token_ids=True, cache_salt=salt)
        req = urllib.request.Request(
            base + "/v1/completions", data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json", "X-data-parallel-rank": str(rank)})
        with urllib.request.urlopen(req, timeout=180) as response:
            answer = json.load(response)
        if not isinstance(answer, dict) or answer.get("model") != model:
            raise ValueError("unexpected prefix probe model")
        return answer

    def extend(salt):
        return generate(salt, prompt + " 8, 9, 10, 11, 12, 13, 14, 15,")

    return measure(lambda: counters(request(base + "/metrics"), model, rank), generate,
                   extend=extend if extend_prompt else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--extend-prompt", action="store_true",
                        help="prime a shorter prompt before testing a continuation")
    args = parser.parse_args()
    report = run(args.model, args.port, args.rank, extend_prompt=args.extend_prompt)
    print(json.dumps(report))
    raise SystemExit(0 if report["verdict"] == "PASS" else 1)
