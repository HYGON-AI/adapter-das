# SPDX-License-Identifier: Apache-2.0
"""Validate a single EvalScope 1.16 HumanEval run without executing responses."""

import argparse
import json
import math
from pathlib import Path

TASKS = tuple(f"HumanEval/{i}" for i in range(32))


def _one(root, pattern):
    files = list(root.glob(pattern))
    if len(files) != 1:
        raise ValueError(f"Expected one {pattern}, found {len(files)}")
    return files[0]


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _index(rows, field):
    found = {}
    for row in rows:
        task = field(row)
        if task in found or task not in TASKS:
            raise ValueError(f"Duplicate or unexpected task {task}")
        found[task] = row
    if len(found) != len(TASKS):
        raise ValueError("Incomplete HumanEval 0-31 run")
    return found


def _has_final_answer(choice):
    """A stop token and positive reasoning usage do not imply a final answer."""
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return bool(content.strip())
    return isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") == "text"
        and isinstance(part.get("text"), str) and part["text"].strip()
        for part in content
    )


def _reasoning_chars(choice):
    """Count structured, unredacted content separately from server token usage."""
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, list):
        return 0
    return sum(
        len(part["reasoning"])
        for part in content
        if isinstance(part, dict) and part.get("type") == "reasoning"
        and not part.get("redacted") and isinstance(part.get("reasoning"), str)
        and part["reasoning"].strip()
    )


def _repeated_tail(choice):
    """Report a short exact cycle in the last 2048 chars, without retaining text."""
    content = choice.get("message", {}).get("content")
    if isinstance(content, str):
        content = [{"text": content}]
    for part in reversed(content or []):
        if not isinstance(part, dict):
            continue
        value = part.get("text") or part.get("reasoning")
        if not isinstance(value, str) or len(value) < 2048:
            continue
        tail = value[-2048:]
        if any(tail[period:] == tail[:-period] for period in range(1, 33)):
            return True
    return False


def _generation(root, expected):
    # Never copy the whole task configuration. It may contain API credentials.
    import yaml

    path = _one(root, "configs/task_config.yaml")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))["generation_config"]
    keys = ("max_tokens", "temperature", "top_p", "top_k", "min_p", "seed",
            "repetition_penalty", "presence_penalty", "batch_size", "timeout", "retries")
    actual = {k: config[k] for k in keys if type(config.get(k)) in (int, float)}
    extra = config.get("extra_body") or {}
    template = extra.get("chat_template_kwargs") or {}
    if template.get("reasoning_effort") in ("low", "medium", "high", "xhigh"):
        actual["reasoning_effort"] = template["reasoning_effort"]
    if type(template.get("enable_thinking")) is bool:
        actual["enable_thinking"] = template["enable_thinking"]
    if not isinstance(expected, dict) or not expected:
        raise ValueError("Expected generation settings must be a nonempty JSON object")
    for key, value in expected.items():
        if (key not in actual or actual[key] != value
                or isinstance(actual[key], bool) != isinstance(value, bool)):
            raise ValueError(f"Unexpected or missing generation option: {key}")
    return actual


def inspect_run(root, model, *, require_thinking=False, require_reasoning_content=False,
                expected_generation=None):
    report = _one(root, "reports/*/humaneval.json")
    summary = json.loads(report.read_text(encoding="utf-8"))
    if (summary["dataset_name"] != "humaneval" or summary["num"] != 32
            or summary["model_name"] != report.parent.name):
        raise ValueError("Unexpected model or dataset summary")
    folder = report.parent.name
    basename = "humaneval_openai_humaneval.jsonl"
    preds = _index(_rows(root / "predictions" / folder / basename),
                   lambda row: row["metadata"]["task_id"])
    reviews = _index(_rows(root / "reviews" / folder / basename),
                     lambda row: row["sample_score"]["score"]["metadata"]["task_id"])
    if {p["index"] for p in preds.values()} != set(range(32)):
        raise ValueError("Unexpected or duplicated sample indices")
    items = []
    for task in TASKS:
        pred, review = preds[task], reviews[task]
        output = pred["model_output"]
        score = review["sample_score"]["score"]
        if (pred["index"] != review["index"] or pred["model"] != model
                or output.get("error") or len(output["choices"]) != 1
                or score["status"] != "success" or type(score["value"]["acc"]) is not bool):
            raise ValueError(f"Invalid inference or scoring evidence for {task}")
        usage = output["usage"]
        reasoning = usage.get("reasoning_tokens")
        if reasoning is None:
            reasoning = 0
        length = usage["output_tokens"]
        reason = output["choices"][0]["stop_reason"]
        if (type(length) is not int or length < 1 or type(reasoning) is not int
                or not 0 <= reasoning <= length or reason not in ("stop", "max_tokens")
                or (require_thinking and not reasoning)):
            raise ValueError(f"Invalid generation or missing reasoning evidence for {task}")
        items.append(dict(task_id=task, passed=score["value"]["acc"], stop=reason,
                          output_tokens=length, reasoning_tokens=reasoning))
        if require_reasoning_content:
            chars = _reasoning_chars(output["choices"][0])
            if not chars:
                raise ValueError(f"Missing structured reasoning content for {task}")
            items[-1]["reasoning_chars"] = chars
    passed = sum(x["passed"] for x in items)
    metrics = [m for m in summary["metrics"] if m["identity"] == {
        "name": "accuracy", "aggregation": "pass_at_k", "dimensions": {"k": 1},
    }]
    if (len(metrics) != 1 or metrics[0]["num"] != 32
            or not math.isclose(metrics[0]["score"], passed / 32, abs_tol=0.000051)):
        raise ValueError("EvalScope pass@1 disagrees with individual reviews")
    truncated = [x["task_id"] for x in items if x["stop"] == "max_tokens"]
    empty = [task for task in TASKS
             if not _has_final_answer(preds[task]["model_output"]["choices"][0])]
    repeated = [task for task in truncated
                if _repeated_tail(preds[task]["model_output"]["choices"][0])]
    result = dict(model=model, passed=passed, total=len(items), truncated=truncated,
                  empty_answers=empty, repeated_tail=repeated, results=items)
    if expected_generation is not None:
        result["generation"] = _generation(root, expected_generation)
    return result


def inspect_mooncake(paths, *, draft_width=None, transfers_per_task=1,
                     expected_decode_engines=None):
    """Check the isolated transfer total after validating each visible engine.

    Core aggregates worker statistics before exporting them. Engine counts do
    not determine the expected number of producer transfers per task.
    """
    from tools import vllm_mooncake_probe as probe

    if type(transfers_per_task) is not int or transfers_per_task < 1:
        raise ValueError("transfers_per_task must be a positive integer")
    if expected_decode_engines is not None and (
        type(expected_decode_engines) is not int or expected_decode_engines < 1
    ):
        raise ValueError("expected_decode_engines must be a positive integer")
    p0, p1, d0, d1 = (probe.metrics(path.read_text(encoding="utf-8")) for path in paths)
    delta = probe.transfer_deltas(dict(prefill=p0, decode=d0), dict(prefill=p1, decode=d1))
    if expected_decode_engines is not None:
        checked = delta.get("engines_checked", {}).get("decode")
        if checked is None:
            raise ValueError("Expected per-engine decode metrics with engine labels")
        if checked != expected_decode_engines:
            raise ValueError(f"Expected {expected_decode_engines} decode engines, observed {checked}")
    expected = len(TASKS) * transfers_per_task
    observed = delta["prefill"][probe.TRANSFERS]
    if observed != expected:
        raise ValueError(f"Expected {expected} producer transfers "
                         f"({len(TASKS)} tasks × {transfers_per_task}), observed {observed}")
    if delta["prefill"][probe.BYTES] <= 0:
        raise ValueError("Expected positive producer transfer bytes")
    if draft_width is not None:
        delta["speculative"] = probe.speculative_deltas(d0, d1, draft_width)
    return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--require-thinking", action="store_true",
                        help="require positive server-reported reasoning token counts")
    parser.add_argument("--require-reasoning-content", action="store_true",
                        help="require structured nonempty reasoning content on every task")
    parser.add_argument("--minimum-passed", type=int, choices=range(33))
    parser.add_argument("--expected-generation", type=json.loads,
                        help="JSON subset to check against EvalScope task_config.yaml")
    parser.add_argument("--mooncake-metrics", nargs=4, type=Path,
                        metavar=("P_BEFORE", "P_AFTER", "D_BEFORE", "D_AFTER"),
                        help="Check prefill and decode counters per exposed engine, "
                             "or totals for legacy unlabeled snapshots")
    parser.add_argument("--transfers-per-task", type=int,
                        help="Expected successful producer transfers per task (default 1)")
    parser.add_argument("--expected-decode-engines", type=int,
                        help="Require complete labeled metrics for exactly this many decode "
                             "engines in both snapshots (e.g. 8 for DP8)")
    parser.add_argument("--draft-width", type=int,
                        help="Verify the observed decode draft width from metrics")
    parser.add_argument("--graph-logs", nargs=2, type=Path, metavar=("BEFORE", "AFTER"),
                        help="Snapshots of one server log around the isolated requests")
    parser.add_argument("--expected-graph-mode",
                        choices=("FULL_AND_PIECEWISE", "PIECEWISE", "FULL"))
    args = parser.parse_args()
    if bool(args.graph_logs) != bool(args.expected_graph_mode):
        parser.error("--graph-logs and --expected-graph-mode must be supplied together")
    if args.draft_width is not None and (not args.mooncake_metrics or args.draft_width < 1):
        parser.error("--draft-width requires positive width and --mooncake-metrics")
    if args.transfers_per_task is not None and (
        not args.mooncake_metrics or args.transfers_per_task < 1
    ):
        parser.error("--transfers-per-task requires a positive integer and --mooncake-metrics")
    if args.expected_decode_engines is not None and (
        not args.mooncake_metrics or args.expected_decode_engines < 1
    ):
        parser.error("--expected-decode-engines requires a positive integer and --mooncake-metrics")
    result = inspect_run(args.run, args.model, require_thinking=args.require_thinking,
                         require_reasoning_content=args.require_reasoning_content,
                         expected_generation=args.expected_generation)
    if args.mooncake_metrics:
        result["mooncake"] = inspect_mooncake(
            args.mooncake_metrics, draft_width=args.draft_width,
            transfers_per_task=1 if args.transfers_per_task is None else args.transfers_per_task,
            expected_decode_engines=args.expected_decode_engines,
        )
    if args.graph_logs:
        from tools.vllm_model_suite import graph_evidence

        before, after = (path.read_text(encoding="utf-8", errors="replace")
                         for path in args.graph_logs)
        result["graphs"] = graph_evidence(after, previous_log=before,
                                          expected_mode=args.expected_graph_mode)
        if result["graphs"]["verdict"] != "PASS":
            raise ValueError(f"Unexpected graph dispatches: {result['graphs']}")
    print(json.dumps(result, indent=2))
    if result["truncated"] or result["empty_answers"] or (
        args.minimum_passed is not None and result["passed"] < args.minimum_passed
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
