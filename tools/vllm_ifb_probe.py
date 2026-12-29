# SPDX-License-Identifier: Apache-2.0
"""Check single-engine in-flight batching on a dedicated local vLLM server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import threading
import time
import urllib.request

from tools.vllm_mooncake_probe import _labels, check_engines, metrics


def _success(text, model, engines):
    counts = {}
    for line in text.splitlines():
        if not line.startswith("vllm:request_success_total"):
            continue
        key, raw = line.rsplit(None, 1)
        name, _, tags = key.partition("{")
        if name != "vllm:request_success_total":
            continue
        if not tags.endswith("}"):
            raise ValueError("missing per-engine success labels")
        labels = _labels(tags[:-1])
        engine, reason = labels.get("engine"), labels.get("finished_reason")
        value = float(raw)
        if (labels.get("model_name") != model or engine not in engines or not reason
                or (engine, reason) in counts or not value.is_integer() or value < 0):
            raise ValueError("invalid request success series")
        counts[engine, reason] = int(value)
    return counts


def check_rank(before, after, model, dp, rank):
    """Require two completions on the requested rank and none elsewhere."""
    check_engines(metrics(before), metrics(after), expected_model=model,
                  expected_engines=dp, require_idle=True)
    engines = set(map(str, range(dp)))
    start, end = (_success(text, model, engines) for text in (before, after))
    if not start.keys() <= end.keys():
        raise ValueError("lost request success series")
    changes = {key: value - start.get(key, 0) for key, value in end.items()
               if value != start.get(key, 0)}
    if changes != {(str(rank), "stop"): 1, (str(rank), "length"): 1}:
        raise ValueError(f"unexpected completion deltas: {changes}")


def read_stream(response, ready):
    ticks = []
    finish = None
    for line in response:
        line = line.strip()
        if not line:
            continue
        if line == b"data: [DONE]":
            if finish != "length":
                raise ValueError("long request did not reach its token budget")
            return ticks
        if not line.startswith(b"data: "):
            raise ValueError("unexpected stream event")
        choice, = json.loads(line[6:])["choices"]
        if finish is not None:
            raise ValueError("received tokens after the finish event")
        delta = choice["delta"]
        if any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
            ticks.append(time.monotonic())
            if len(ticks) == 3:
                ready.set()
        finish = choice.get("finish_reason")
    raise ValueError("truncated stream")


def summarize(ticks, sent, received, answer):
    if (answer.get("finish_reason") != "stop"
            or (answer["message"].get("content") or "").strip() != "51"):
        raise ValueError("short request did not answer 51")
    if (len(ticks) < 4 or not all(map(math.isfinite, ticks))
            or ticks != sorted(ticks) or not ticks[2] <= sent < received < ticks[-1]):
        raise ValueError("short answer did not complete inside the active stream")
    return dict(chunks=len(ticks), continued=sum(t > received for t in ticks),
                short_seconds=received - sent, stream_seconds=ticks[-1] - ticks[0])


def run(model, port, dp, rank):
    if not 0 <= rank < dp:
        raise ValueError("rank outside DP group")
    base = f"http://127.0.0.1:{port}"
    ready = threading.Event()

    def snapshot():
        # Wait for vLLM's periodic stats publication outside the measured window.
        time.sleep(12)
        with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
            return r.read().decode()

    def chat(prompt, tokens, stream):
        body = dict(model=model, messages=[dict(role="user", content=prompt)],
                    max_tokens=tokens, temperature=0, stream=stream)
        if stream:
            body.update(min_tokens=tokens, ignore_eos=True)
        req = urllib.request.Request(
            base + "/v1/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-data-parallel-rank": str(rank)})
        return urllib.request.urlopen(req, timeout=200)

    def generate():
        with chat("List all integers from 1 to 600, separated by commas.", 512, True) as r:
            return read_stream(r, ready)

    before = snapshot()
    state = metrics(before)
    check_engines(state, state, expected_model=model, expected_engines=dp, require_idle=True)
    with ThreadPoolExecutor(1) as pool:
        long = pool.submit(generate)
        if not ready.wait(120):
            if long.done():
                long.result()
            raise TimeoutError("long request did not produce three nonempty deltas")
        sent = time.monotonic()
        with chat("Compute 21 + 30. Answer with just the integer.", 160, False) as r:
            answer, = json.load(r)["choices"]
        received = time.monotonic()
        report = summarize(long.result(), sent, received, answer)
    check_rank(before, snapshot(), model, dp, rank)
    return dict(model=model, dp=dp, rank=rank, **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dp", required=True, type=int)
    parser.add_argument("--rank", type=int, default=0)
    print(json.dumps(run(**vars(parser.parse_args()))))
