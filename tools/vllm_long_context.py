# SPDX-License-Identifier: Apache-2.0
"""Verify long chat retrieval and prefix reuse on an isolated local vLLM engine."""

import argparse
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import random
import re
import secrets
import time

from tools import vllm_mooncake_probe as probe
from tools.vllm_chat_replay import request
from tools.vllm_evalscope import _chat_window, _check_frontend
from tools.vllm_metric_window import snapshot, verify_pair
from tools.vllm_model_suite import graph_evidence, is_device_fault
from tools.vllm_prefix_probe import _token_ids, counters


CASES = ("cold", "changed", "junction", "repeat", "isolated")


def ledger(count, target):
    """Calibrate on raw user tokens. The gate checks the served, templated length."""
    rng = random.Random(41036)
    values = rng.sample(range(100000, 1000000), min(target, 99999))
    lines = [f"Record {i:05d} has code {v}." for i, v in enumerate(values)]

    def question(n, key):
        text = ("Read this record ledger and look up one entry. Each record ID is unique.\n"
                + "\n".join(lines[:n]) + f"\nWhat is the code for record {key:05d}? "
                "Return only the six digits of its code, without punctuation or explanation.")
        return text, str(values[key])

    n = min(512, len(lines))
    for _ in range(8):
        size = count(question(n, n // 2)[0])
        if target <= size <= target + 128:
            return tuple(question(n, key) for key in (n // 2, 3 * n // 4, n // 4))
        n = max(4, min(len(lines), round(n * (target + 64) / size)))
    raise ValueError("could not calibrate ledger within input budget")


def prompt_size(port, model, prompt):
    """Use the serving tokenizer, including custom tokenizers and model aliases."""
    encoded = json.loads(local_request(port, "/tokenize", dict(
        model=model, prompt=prompt, add_special_tokens=False)))
    if (not isinstance(encoded, dict) or not _token_ids(encoded.get("tokens"))
            or type(encoded.get("count")) is not int or encoded["count"] != len(encoded["tokens"])):
        raise ValueError("invalid token count from served tokenizer")
    return encoded["count"]


def local_request(port, path, payload=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"{path} HTTP {response.status}")
        return response.read().decode()
    finally:
        conn.close()


def answer_status(content, expected):
    """Describe the failure without persisting either code or the response."""
    if content is None:
        return "empty"
    if not isinstance(content, str):
        return "other"
    answer = content.strip()
    if not answer:
        return "empty"
    if answer == expected:
        return "exact"
    if re.fullmatch(r"[0-9]{6}", answer):
        return "wrong_code"
    if re.findall(r"\d+", answer) == [expected]:
        return "expected_with_text"
    return "other"


def inspect_reply(reply, expected, args, limit):
    if type(reply) is int:
        raise ValueError(f"chat HTTP {reply}")
    if reply["model"] != args.model or len(reply["choices"]) != 1:
        raise ValueError("wrong served model or choice count")
    choice = reply["choices"][0]
    msg = choice["message"]
    if not isinstance(msg, dict) or choice["finish_reason"] not in ("stop", "length"):
        raise ValueError("invalid chat message or completion status")
    usage = reply["usage"]
    size, generated, total = (usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
    if (not all(type(n) is int and n > 0 for n in (size, generated, total))
            or total != size + generated or generated > args.max_tokens
            or not args.input_tokens <= size <= args.input_tokens + 1024
            or size + args.max_tokens > limit):
        raise ValueError("invalid chat usage or out-of-range context")
    tokens = reply.get("prompt_token_ids")
    if not _token_ids(tokens) or len(tokens) != size:
        raise ValueError("missing or invalid served prompt IDs")
    reasoning = msg.get("reasoning") or msg.get("reasoning_content")
    details = usage.get("completion_tokens_details")
    if details is not None and not isinstance(details, dict):
        raise ValueError("invalid completion token details")
    reasoning_tokens = (details or {}).get("reasoning_tokens")
    if reasoning_tokens is not None and (
        type(reasoning_tokens) is not int or not 0 <= reasoning_tokens <= generated
    ):
        raise ValueError("invalid reasoning token count")
    status = answer_status(msg.get("content"), expected)
    return tokens, dict(prompt=size, generated=generated, total=total, finish=choice["finish_reason"],
                        reasoning=isinstance(reasoning, str) and bool(reasoning.strip()),
                        reasoning_tokens=reasoning_tokens,
                        correct=status == "exact", answer_status=status)


def prefix_delta(fetch, before, size):
    deadline = time.monotonic() + 15
    while True:
        hits, queries = fetch()
        h, q = hits - before[0], queries - before[1]
        if h < 0 or q < 0 or h > size:
            raise ValueError("invalid prefix counter delta")
        if q == size:
            return h
        if q > size or time.monotonic() >= deadline:
            raise ValueError("prefix queries differ from served prompt length")
        time.sleep(0.2)


def verify_prefix(prompts, hits):
    cold, changed, junction, repeat, isolated = prompts
    if cold == changed or junction in (cold, changed) or not junction == repeat == isolated:
        raise ValueError("expected three distinct queries and two exact replays")
    if hits[0] or hits[4] or hits[3] <= 0:
        raise ValueError("expected two cold controls and a positive exact replay hit")
    # Core can retain just the replay boundary until a shared branch is
    # discovered. Keep the first change visible and probe a third distinct key.
    for index in (1, 2, 3):
        count = hits[index]
        current = prompts[index]
        if not 0 <= count < len(current) or not any(
            prev[:count] == current[:count] for prev in prompts[:index]
        ):
            raise ValueError("cache hit exceeds shared token prefix")
    if hits[2] <= 0:
        raise ValueError("no shared-prefix hit on the third distinct query")


def collect(args, limit, questions, send, fetch):
    salt = secrets.token_hex(32)
    rows, prompts = [], []
    for name, (question, answer) in zip(CASES, (*questions, questions[-1], questions[-1]), strict=True):
        body = dict(model=args.model, messages=[dict(role="user", content=question)],
                    temperature=0, max_tokens=args.max_tokens, return_token_ids=True,
                    chat_template_kwargs={"enable_thinking": args.thinking},
                    cache_salt=secrets.token_hex(32) if name == "isolated" else salt)
        if (budget := getattr(args, "thinking_token_budget", None)) is not None:
            body["thinking_token_budget"] = budget
        start = time.monotonic()
        row = {"case": name}
        stage = "metrics_before"
        try:
            before = fetch()
            stage = "chat"
            reply = send(body)
            stage = "reply"
            tokens, fields = inspect_reply(reply, answer, args, limit)
            row.update(fields)
            prompts.append(tokens)
            stage = "metrics_after"
            row["hits"] = prefix_delta(fetch, before, row["prompt"])
        except (HTTPException, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            row["error_stage"] = stage
            row["error"] = str(exc) if type(exc) is ValueError else type(exc).__name__
        row["seconds"] = round(time.monotonic() - start, 2)
        rows.append(row)
        with (args.out / "requests.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(row), file=stream)
        print(json.dumps(row), flush=True)
    return rows, prompts


def check_totals(rows, before, after):
    if (after[0] - before[0] != sum(r["hits"] for r in rows)
            or after[1] - before[1] != sum(r["prompt"] for r in rows)):
        raise ValueError("per-request prefix counts differ from the bound metric window")


def audit(args, result, prompts, start, end):
    data0, log0 = start
    data1, log1 = end
    result["run"] = verify_pair(log0, log1, data0, data1)
    rows = result["requests"]
    if [r["case"] for r in rows] != list(CASES) or any("error" in r for r in rows):
        raise ValueError("incomplete request evidence")
    result["allocator_warnings"] = log1[len(log0):].count("memory allocation failed with OOM")
    check_totals(rows, counters(data0.decode(), args.model, 0), counters(data1.decode(), args.model, 0))
    result["retrieval"] = all(r["correct"] and r["finish"] == "stop" for r in rows)
    result["require_thinking"] = args.thinking
    result["reasoning"] = all(r["reasoning"] for r in rows)
    result["prefix"] = False
    try:
        verify_prefix(prompts, [r["hits"] for r in rows])
    except ValueError as exc:
        result["prefix_error"] = str(exc)
    else:
        result["prefix"] = True
    a, b = (probe.metrics(data.decode(), position_width=args.draft_width, request_window=True)
            for data in (data0, data1))
    probe.check_engines(a, b, expected_engines=1, require_idle=True, expected_model=args.model)
    window = probe.request_window(a, b, side="decode", requests=len(rows), require_active=True,
                                  output_lengths=[r["generated"] for r in rows])
    result["window"] = window
    if args.draft_width:
        result["speculative"] = probe.speculative_deltas(a, b, args.draft_width)
        # Keep the position counts and graph evidence even when coverage is incomplete.
        result["speculative"].update(probe.draft_position_deltas(
            a, b, args.draft_width, require_all_accepted=False))
        if result["speculative"][probe.ACCEPTED] > window["output_tokens"]:
            raise ValueError("accepted drafts exceed total generated tokens")
    delta = log1[len(log0):]
    chats = _chat_window(delta, len(rows), check_source=True)
    if chats["verdict"] != "PASS":
        raise ValueError("unverified chat window")
    graphs = graph_evidence(log1, previous_log=log0, expected_mode=args.expected_graph_mode,
                            exclude_buffered_table=True)
    _check_frontend(args.frontend, log0, delta, chats, graphs, decode_window=window,
                    require_active_decode_engines=True)
    result["graphs"] = graphs
    errors = []
    if not result["prefix"]:
        errors.append(result["prefix_error"])
    if graphs["verdict"] != "PASS":
        errors.append("graph dispatch failed")
    if not result["retrieval"]:
        errors.append("exact retrieval failed")
    if args.thinking and not result["reasoning"]:
        errors.append("missing reasoning content")
    budget = getattr(args, "thinking_token_budget", None)
    if budget is not None and any(
        type(row.get("reasoning_tokens")) is not int or not 0 < row["reasoning_tokens"] <= budget
        for row in rows
    ):
        errors.append("missing or out-of-budget reasoning usage")
    if args.draft_width and not all(result["speculative"]["accepted_by_position"]):
        errors.append("not all draft positions were accepted in the window")
    if errors:
        raise ValueError(", ".join(errors))


def finish(args, result, prompts, start, capture):
    """Keep the request journal even when a failed engine no longer serves metrics."""
    result["verdict"] = "FAIL"
    try:
        end = capture("after")
        if any(is_device_fault(line) for line in end[1].splitlines()):
            raise ValueError("HCU device memory fault in server log")
        audit(args, result, prompts, start, end)
    except (HTTPException, OSError) as exc:
        result["error"] = f"final snapshot unavailable ({type(exc).__name__})"
        try:
            with args.server_log.open(encoding="utf-8", errors="replace") as stream:
                if any(is_device_fault(line) for line in stream):
                    result["error"] = "HCU device memory fault in server log"
        except OSError:
            pass
    except ValueError as exc:
        result["error"] = str(exc)
    else:
        result["verdict"] = "PASS"


def run(args):
    models = json.loads(local_request(args.port, "/v1/models"))["data"]
    limit, = [m["max_model_len"] for m in models if m["id"] == args.model]
    if type(limit) is not int or limit < args.input_tokens + args.max_tokens:
        raise ValueError("insufficient advertised context")
    base = f"http://127.0.0.1:{args.port}"
    questions = ledger(lambda s: prompt_size(args.port, args.model, s), args.input_tokens)
    run_id = secrets.token_hex(16)

    def capture(phase):
        data, log = snapshot(base, args.server_log, phase, run_id)
        (args.out / f"eval.{phase}").write_bytes(data)
        (args.out / f"evalgraph.{phase}").write_bytes(log.encode())
        return data, log

    result = dict(model=args.model, frontend=args.frontend, context=limit, target=args.input_tokens,
                  max_tokens=args.max_tokens, verdict="FAIL")
    if (budget := getattr(args, "thinking_token_budget", None)) is not None:
        result["thinking_token_budget"] = budget
    start = capture("before")
    result["requests"], prompts = collect(
        args, limit, questions, lambda body: request(args.port, 1200, body),
        lambda: counters(local_request(args.port, "/metrics"), args.model, 0),
    )
    time.sleep(12)  # Core emits graph dispatch tables on a periodic timer.
    finish(args, result, prompts, start, capture)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-thinking", action="store_false", dest="thinking",
                        help="Use only for a planned non-thinking run. Still require exact answers.")
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frontend", choices=("python", "rust"), default="python")
    parser.add_argument("--expected-graph-mode", default="FULL_AND_PIECEWISE",
                        choices=("FULL_AND_PIECEWISE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY"))
    parser.add_argument("--draft-width", type=int)
    parser.add_argument("--input-tokens", type=int, default=120000)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--thinking-token-budget", type=int,
                        help="Optional Core reasoning budget within --max-tokens for a separate run.")
    args = parser.parse_args()
    if args.thinking_token_budget is not None and (
        not args.thinking or not 0 < args.thinking_token_budget < args.max_tokens
    ):
        parser.error("thinking budget requires thinking and must leave room for an answer")
    if (args.input_tokens < 4096 or args.max_tokens < 1 or not 0 < args.port <= 65535
            or (args.draft_width is not None and args.draft_width < 1)):
        parser.error("invalid input, generation, port or draft budget")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    result = run(args)
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(result["verdict"] != "PASS")


if __name__ == "__main__":
    main()
