# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Small, deterministic upgrade canaries. Not a benchmark score or a merge gate."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import re
import statistics
import time


SAMPLES = 6
QUESTIONS = (
    ("17 + 25", "42"), ("90 - 34", "56"), ("7 * 8", "56"), ("144 / 12", "12"),
    ("13 + 29", "42"), ("71 - 19", "52"), ("9 * 6", "54"), ("81 / 9", "9"),
)


def observe(ask):
    """Sample one warmed server. Keep per-call lengths with wall-clock latency."""
    prompts = [f"Compute {expr}. Reply with just the number." for expr, _ in QUESTIONS]
    answers = [ask(prompt)[0].rstrip(".!") for prompt in prompts]
    correct = [answer == truth for answer, (_, truth) in zip(answers, QUESTIONS)]
    result = {"correct": sum(correct), "total": len(correct), "answers": answers, "samples": {}}
    # Alternate suffixes so a stale prefix-cache result is visible. Exclude warmup.
    for bucket, repeats in (("short", 1), ("long", 256)):
        prefix = "This is a page in the reference book.\n" * repeats
        pair = [prefix + "Reply with only the number " + value + "." for value in ("37", "82")]
        prompts.extend(pair)
        ask(pair[0])
        samples = []
        for i in range(SAMPLES):
            start = time.monotonic()
            text, usage = ask(pair[i % 2])
            elapsed = 1000 * (time.monotonic() - start)
            n, m = usage["prompt_tokens"], usage["completion_tokens"]
            if not (type(n) is int and type(m) is int and n > 0 and m > 0):
                raise ValueError("missing token counts")
            if bucket == "long" and n < 2048:
                raise ValueError("long observation prompt too short")
            samples.append(dict(ms=elapsed, prompt_tokens=n, completion_tokens=m,
                                answer=text, correct=text.rstrip(".!") == ("37", "82")[i % 2]))
        result["samples"][bucket] = samples
    result["workload"] = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    result["median_ms"] = {name: statistics.median(x["ms"] for x in rows)
                           for name, rows in result["samples"].items()}
    return result


def _validate_gsm8k(gsm, side):
    if not isinstance(gsm, dict) or not gsm.get("workload") or gsm.get("total") != 100:
        raise ValueError(f"{side}: invalid GSM8K workload")
    statuses = gsm.get("statuses")
    if (not isinstance(statuses, list) or len(statuses) != 100
            or any(s not in ("correct", "wrong", "truncated", "unparsed") for s in statuses)):
        raise ValueError(f"{side}: incomplete GSM8K statuses")
    misses = [i for i, status in enumerate(statuses) if status != "correct"]
    counts = ("correct", "truncated", "unparsed")
    if gsm.get("misses") != misses or any(gsm.get(k) != statuses.count(k) for k in counts):
        raise ValueError(f"{side}: inconsistent GSM8K results")


def _validate_observation(record, side):
    if not isinstance(record, dict) or record.get("verdict") != "PASS" or "observation_error" in record:
        raise ValueError(f"{side}: failed server gates or observation")
    data = record.get("observation")
    if not isinstance(data, dict) or not data.get("workload"):
        raise ValueError(f"{side}: missing observation workload")
    answers = data.get("answers")
    if (not isinstance(answers, list) or len(answers) != len(QUESTIONS)
            or data.get("total") != len(QUESTIONS) or not all(isinstance(x, str) for x in answers)
            or data.get("correct") != sum(x == q[1] for x, q in zip(answers, QUESTIONS))):
        raise ValueError(f"{side}: incomplete or inconsistent answers")
    samples, medians = data.get("samples"), data.get("median_ms")
    if not isinstance(samples, dict) or not isinstance(medians, dict):
        raise ValueError(f"{side}: missing latency data")
    for key in ("short", "long"):
        rows = samples.get(key)
        if not isinstance(rows, list) or len(rows) != SAMPLES:
            raise ValueError(f"{side}: expected {SAMPLES} {key} samples")
        for row in rows:
            if (not isinstance(row, dict)
                    or any(type(row.get(k)) is not int or row[k] <= 0
                           for k in ("prompt_tokens", "completion_tokens"))
                    or type(row.get("ms")) not in (float, int) or not math.isfinite(row["ms"])
                    or row["ms"] < 0 or not isinstance(row.get("answer"), str)
                    or type(row.get("correct")) is not bool):
                raise ValueError(f"{side}: invalid {key} sample")
        median = medians.get(key)
        if (type(median) not in (float, int) or median <= 0
                or median != statistics.median(row["ms"] for row in rows)):
            raise ValueError(f"{side}: invalid {key} median")
    if "gsm8k" in data:
        _validate_gsm8k(data["gsm8k"], side)
    return data


def compare(before, after):
    """Refuse unrelated checkpoints and report length drift separately from timing."""
    a = _validate_observation(before, "baseline")
    b = _validate_observation(after, "candidate")
    for key in ("id", "model_config_sha256", "model_path", "devices"):
        if not before.get(key) or before[key] != after.get(key):
            raise ValueError(f"baseline mismatch: {key}")
    if a["workload"] != b["workload"] or a["total"] != b["total"]:
        raise ValueError("workload drift")
    result = {"correct_delta": b["correct"] - a["correct"], "latency_ratio": {},
              "changed_answers": [i for i, pair in enumerate(zip(a["answers"], b["answers"]))
                                  if pair[0] != pair[1]]}
    if ("gsm8k" in a) != ("gsm8k" in b):
        missing = "candidate" if "gsm8k" in a else "baseline"
        raise ValueError(f"{missing}: missing GSM8K results")
    if "gsm8k" in a:
        if a["gsm8k"]["workload"] != b["gsm8k"]["workload"]:
            raise ValueError("GSM8K workload drift")
        result["gsm8k_delta"] = b["gsm8k"]["correct"] - a["gsm8k"]["correct"]
        result["gsm8k_changed"] = sorted(set(a["gsm8k"]["misses"]) ^ set(b["gsm8k"]["misses"]))
    for key in ("short", "long"):
        def lengths(data):
            return [(x["prompt_tokens"], x["completion_tokens"]) for x in data["samples"][key]]
        if lengths(a) != lengths(b):
            result["latency_ratio"][key] = "incomparable-token-counts"
        else:
            result["latency_ratio"][key] = b["median_ms"][key] / a["median_ms"][key]
    return result


def gsm8k(path, complete):
    """First 100 local main/test rows, raw prompt and extraction as in tests/bench."""
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for _, line in zip(range(100), source)]
    if len(rows) != 100:
        raise ValueError("GSM8K requires at least 100 records")
    pattern = re.compile(r"####\s*([-0-9.,]+)")
    examples = []
    for row in rows:
        match = pattern.search(row["answer"])
        if not match or not row["question"].strip():
            raise ValueError("missing GSM8K question or gold answer")
        prompt = row["question"] + "\nPlease reason step by step, and put your final answer after '####'."
        examples.append((prompt, float(match[1].replace(",", "").rstrip("."))))

    def score(example):
        prompt, gold = example
        choice = complete(prompt)
        if choice["finish_reason"] == "length":
            return "truncated"
        if choice["finish_reason"] != "stop" or not choice["text"].strip():
            raise ValueError("invalid GSM8K completion")
        answer = choice["text"].split("</think>")[-1]
        candidates = pattern.findall(answer) or re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", answer)
        try:
            got = float(candidates[-1].replace(",", "").rstrip("."))
        except (ValueError, IndexError):
            return "unparsed"
        return "correct" if abs(got - gold) < 1e-4 else "wrong"

    with ThreadPoolExecutor(max_workers=16) as pool:
        statuses = list(pool.map(score, examples))
    return dict(total=len(rows), correct=statuses.count("correct"),
                truncated=statuses.count("truncated"), unparsed=statuses.count("unparsed"),
                workload=hashlib.sha256(json.dumps(examples).encode()).hexdigest(),
                misses=[i for i, status in enumerate(statuses) if status != "correct"],
                statuses=statuses)
