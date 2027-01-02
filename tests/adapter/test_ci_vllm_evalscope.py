# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import re
import shlex
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from tools.vllm_evalscope import inspect_run


@pytest.mark.parametrize("mode,dispatch,valid", [
    ("FULL_DECODE_ONLY", "FULL", True),
    ("FULL_DECODE_ONLY", "NONE", False),
    ("FULL_DECODE_ONLY", "PIECEWISE", False),
    ("FULL", "FULL", False),
    ("FULL_AND_PIECEWISE", "FULL", False),
])
def test_full_decode_only_eval_window(tmp_path, monkeypatch, capsys, mode, dispatch, valid):
    from tools.vllm_evalscope import main

    make_run(tmp_path)
    before, after = tmp_path / "start.log", tmp_path / "end.log"
    capture = "Graph capturing finished in 4 secs, took 0.5 GiB\n"
    prior = "- Mode: FULL_DECODE_ONLY\n**CUDAGraph Stats:**\n| 1 | 1 | 0 | FULL | 3 |\n"
    before.write_text(capture + prior)
    after.write_text(capture + prior + prior + f"- Mode: {mode}\n**CUDAGraph Stats:**\n"
                     f"| 1 | 1 | 0 | {dispatch} | 2 |\n| 9 | 9 | 0 | NONE | 1 |\n")
    monkeypatch.setattr("sys.argv", [
        "check", str(tmp_path), "--model", "/models/model",
        "--graph-logs", str(before), str(after), "--expected-graph-mode", "FULL_DECODE_ONLY",
    ])
    if not valid:
        with pytest.raises(ValueError, match="graph"):
            main()
        return
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1  # The independent truncation check still fails.
    report = json.loads(capsys.readouterr().out)["graphs"]
    assert report["dispatches"] == {"FULL": 2, "PIECEWISE": 0, "NONE": 1}
    assert report["verdict"] == "PASS"
    assert report["excluded_boundary_dispatches"] == {"FULL": 3}


@pytest.mark.parametrize("extra", ["", "| 1 | 1 | 0 | NONE | 32 |", "| malformed |"])
def test_buffered_full_never_proves_current_decode(extra):
    from tools.vllm_model_suite import graph_evidence

    start = "Graph capturing finished in 4 secs\n"
    header = "- Mode: FULL_DECODE_ONLY\n**CUDAGraph Stats:**\n"
    stale = header + "| 1 | 1 | 0 | FULL | 1 |\n| 9 | 9 | 0 | NONE | 32 |\n"
    if extra == "| malformed |":
        stale += extra + "\n" + header + "| 1 | 1 | 0 | FULL | 2 |\n"
    elif extra:
        stale += header + extra + "\n"
    result = graph_evidence(start + stale, previous_log=start, expected_mode="FULL_DECODE_ONLY")
    assert result["verdict"] == "FAIL"
    assert result["excluded_boundary_dispatches"] == {"FULL": 1, "NONE": 32}


@pytest.mark.parametrize("fault", [
    None, "old_only", "rotated", "recapture", "wrong_mode", "full", "padding", "no_capture",
    "unexpected_boundary", "only_boundary",
])
def test_eval_graph_window(tmp_path, monkeypatch, capsys, fault):
    from tools.vllm_evalscope import main

    make_run(tmp_path)
    before = tmp_path / "before.log"
    after = tmp_path / "after.log"
    capture = "Graph capturing finished in 4 secs, took 0.5 GiB\n"
    table = "- Mode: PIECEWISE\n**CUDAGraph Stats:**\n| 5 | 8 | 3 | PIECEWISE | 13 |\n"
    prefix = ("no capture\n" if fault == "no_capture" else capture) + table
    before.write_text(prefix)
    window = {
        "old_only": "Health check\n",
        "recapture": capture + table,
        "wrong_mode": table.replace("Mode: PIECEWISE", "Mode: FULL_AND_PIECEWISE"),
        "full": table + "| 1 | 1 | 0 | FULL | 1 |\n",
        "padding": table.replace("| 3 |", "| 0 |"),
    }.get(fault, table)
    boundary = table.replace("PIECEWISE | 13", "FULL | 13") if fault == "unexpected_boundary" else table
    after.write_text(("rotated\n" if fault == "rotated" else prefix)
                     + ("" if fault == "only_boundary" else boundary) + window)
    monkeypatch.setattr("sys.argv", [
        "check", str(tmp_path), "--model", "/models/model",
        "--graph-logs", str(before), str(after), "--expected-graph-mode", "PIECEWISE",
    ])
    if fault:
        with pytest.raises(ValueError, match="graph"):
            main()
        return
    # Keep the original truncation failure even with valid graph evidence.
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["graphs"]["dispatches"] == {"PIECEWISE": 13, "FULL": 0, "NONE": 0}
    assert result["graphs"]["excluded_boundary_dispatches"] == {"PIECEWISE": 13}
    assert result["graphs"]["verdict"] == "PASS"


@pytest.mark.parametrize("options", [
    ["--expected-graph-mode", "PIECEWISE"], ["--graph-logs", "a", "b"],
    ["--verify-chat-window"],
    ["--expected-frontend", "rust", "--graph-logs", "a", "b", "--expected-graph-mode", "FULL"],
])
def test_eval_graph_window_requires_explicit_mode(monkeypatch, options):
    from tools.vllm_evalscope import main

    monkeypatch.setattr("sys.argv", ["check", "run", "--model", "model", *options])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def make_run(root, fault=None, *, model="/models/model", complete=False, task_count=32):
    folder = Path(model).name
    for name in ("reports", "predictions", "reviews"):
        (root / name / folder).mkdir(parents=True)
    perfect = complete and fault != "low_score"
    metric = dict(identity=dict(name="accuracy", aggregation="pass_at_k", dimensions={"k": 1}),
                  num=task_count, score=1.0 if perfect or fault == "metric" else round(1 - 1 / task_count, 4))
    (root / "reports" / folder / "humaneval.json").write_text(json.dumps(dict(
        dataset_name="humaneval", num=task_count, model_name=folder, metrics=[metric])))
    preds, reviews = [], []
    for i in range(task_count):
        meta = {"task_id": f"HumanEval/{i}"}
        usage = dict(reasoning_tokens=0 if fault == "thinking" else 2, output_tokens=3)
        choice = dict(stop_reason="stop" if complete or i else "max_tokens")
        if complete:
            parts = [dict(type="text", text="answer")]
            if fault != "reasoning":
                parts.insert(0, dict(type="reasoning", reasoning="private"))
            choice["message"] = {"content": parts}
        output = dict(usage=usage, choices=[choice])
        preds.append(dict(index=i, model=model, metadata=meta, model_output=output))
        passed = perfect or i > 0
        execution = dict(**meta, passed=passed, result="passed" if passed else "failed: ")
        score = dict(status="success", prediction="answer" if complete else "",
                     metadata=dict(**meta, execution_result=execution), value=dict(acc=passed))
        reviews.append(dict(index=i, sample_score=dict(score=score, sample_metadata=meta)))
    if fault == "duplicate":
        reviews[3] = reviews[2]
    if fault == "missing":
        preds.pop()
    if fault == "mismatch":
        preds[1]["index"] = 3
    if fault == "scorer":
        reviews[0]["sample_score"]["score"]["status"] = "error"
    if fault == "model":
        preds[1]["model"] = "other"
    if fault == "transport":
        preds[3]["model_output"]["error"] = "timeout"
    for name, rows in (("predictions", preds), ("reviews", reviews[::-1])):
        (root / name / folder / "humaneval_openai_humaneval.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows))


def set_review_answers(root, answers):
    path = next(root.glob("reviews/*/*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["index"] in answers:
            row["sample_score"]["score"]["prediction"] = answers[row["index"]]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("task_count", [32, 64])
@pytest.mark.parametrize("fault", [
    "missing", "sample", "execution", "nonbool", "false_pass", "result", "missing_result", "other_run",
])
def test_evalscope_aggregate_cannot_override_execution(tmp_path, task_count, fault):
    make_run(tmp_path, complete=True, task_count=task_count)
    path = next(tmp_path.glob("reviews/*/*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    sample = rows[0]["sample_score"]
    metadata = sample["score"]["metadata"]
    execution = metadata["execution_result"]
    if fault == "missing":
        del metadata["execution_result"]
    elif fault == "sample":
        sample["sample_metadata"]["task_id"] = "HumanEval/0"
    elif fault == "execution":
        execution["task_id"] = "HumanEval/0"
    elif fault == "nonbool":
        execution["passed"] = 1
    elif fault == "false_pass":
        execution.update(passed=False, result="failed: ")
    elif fault == "result":
        execution["result"] = "timed out"
    elif fault == "other_run":
        sample["score"]["prediction"] = "answer from a different run"
    else:
        del execution["result"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="execution"):
        inspect_run(tmp_path, "/models/model", task_count=task_count)


@pytest.mark.parametrize("detail,status", [
    ("failed: ", "failed"), ("failed: do not log this", "failed"), ("timed out", "timeout"),
    ("passed", None), (None, None), ("", None),
])
def test_evalscope_failed_execution_is_sanitized(tmp_path, detail, status):
    make_run(tmp_path, fault="low_score", complete=True)
    path = next(tmp_path.glob("reviews/*/*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["sample_score"]["score"]["metadata"]["execution_result"]["result"] = detail
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if status is None:
        with pytest.raises(ValueError, match="execution"):
            inspect_run(tmp_path, "/models/model")
        return
    report = inspect_run(tmp_path, "/models/model")
    assert report["passed"] == 31 and not report["truncated"]
    assert report["results"][0]["execution"] == status
    assert report["results"][1]["execution"] == "passed"
    assert "do not log this" not in json.dumps(report)


def test_unordered_reviews_and_truncation(tmp_path):
    make_run(tmp_path)
    report = inspect_run(tmp_path, "/models/model", require_thinking=True)
    assert report["truncated"] == ["HumanEval/0"]
    assert report["passed"] == 31
    assert "messages" not in report["results"][0]


def test_evalscope_uses_only_final_text_with_exact_part_separators(tmp_path):
    make_run(tmp_path, complete=True)
    path = next(tmp_path.glob("predictions/*/*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["model_output"]["choices"][0]["message"]["content"] = [
        dict(type="text", text="first"), dict(type="reasoning", reasoning="private"),
        dict(type="text", text=" second "),
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    set_review_answers(tmp_path, {0: "first\n second "})
    result = inspect_run(tmp_path, "/models/model")
    assert result["passed"] == 32
    assert not any(text in json.dumps(result) for text in ("private", "first", "second"))
    set_review_answers(tmp_path, {0: "first second "})
    with pytest.raises(ValueError, match="execution"):
        inspect_run(tmp_path, "/models/model")


@pytest.mark.parametrize("task_count", [32, 64])
def test_extracted_code_passes_do_not_imply_complete_answers(tmp_path, task_count):
    from tools import vllm_evalscope as suite

    make_run(tmp_path, fault="low_score", complete=True, task_count=task_count)
    path = next(tmp_path.glob("predictions/*/*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    choices = [row["model_output"]["choices"][0] for row in rows]
    choices[0]["stop_reason"] = "max_tokens"  # Already failed its code test.
    choices[1]["stop_reason"] = "max_tokens"  # First code block passed.
    choices[2]["message"]["content"] = []
    choices[-1].update(stop_reason="max_tokens", message={"content": ""})
    set_review_answers(tmp_path, {2: "", task_count - 1: ""})
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))

    report = inspect_run(tmp_path, "/models/model", task_count=task_count)
    assert report["passed"] == task_count - 1
    assert report["complete_passed"] == task_count - 4
    assert report["incomplete_passes"] == [
        "HumanEval/1", "HumanEval/2", f"HumanEval/{task_count - 1}",
    ]
    args = suite.parse_args([str(tmp_path), "--model", "/models/model",
                             "--task-count", str(task_count), "--minimum-passed", "0"])
    assert not suite.passed(args, report)


def test_stop_without_final_text_fails_even_above_minimum(tmp_path, monkeypatch, capsys):
    from tools.vllm_evalscope import main

    make_run(tmp_path, fault="low_score", complete=True)
    path = next(tmp_path.glob("predictions/*/*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    monkeypatch.setattr("sys.argv", ["check", str(tmp_path), "--model", "/models/model",
                                    "--minimum-passed", "31"])
    for content, answer in (
        (None, ""), ("", ""), ("  ", "  "), ([{"type": "reasoning", "reasoning": "private"}], ""),
        ([{"type": "text", "text": "  "}], "  "), ([{"type": "reasoning", "text": "x"}], ""),
    ):
        rows[0]["model_output"]["choices"][0]["message"] = {"content": content}
        set_review_answers(tmp_path, {0: answer})
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 1
        out = capsys.readouterr().out
        result = json.loads(out)
        assert result["empty_answers"] == ["HumanEval/0"]
        assert result["passed"] == 31 and result["truncated"] == []
        assert "private" not in out
    rows[0]["model_output"]["choices"][0]["message"] = {"content": "wrong answer"}
    set_review_answers(tmp_path, {0: "wrong answer"})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    main()
    assert json.loads(capsys.readouterr().out)["empty_answers"] == []


@pytest.mark.parametrize("fault", [
    "duplicate", "missing", "mismatch", "transport", "metric", "model", "scorer", "thinking",
])
def test_invalid_evidence(tmp_path, fault):
    make_run(tmp_path, fault)
    with pytest.raises(ValueError):
        inspect_run(tmp_path, "/models/model", require_thinking=True)


@pytest.mark.parametrize("field", ["text", "reasoning"])
@pytest.mark.parametrize("period", [1, 2, 32, 354, 512])
def test_truncated_exact_cycle(tmp_path, field, period):
    make_run(tmp_path)
    path = next(tmp_path.glob("predictions/*/*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    sample = ("q" * (period - 1) + "z") * (2048 // period + 2)
    for row in rows[:2]:
        row["model_output"]["choices"][0]["message"] = {"content": [{field: sample}]}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = inspect_run(tmp_path, "/models/model")
    assert report["repeated_tail"] == ["HumanEval/0"]
    assert sample not in json.dumps(report)


def test_tail_diagnostic_requires_four_exact_cycles():
    from tools.vllm_output_diagnostics import repeated_tail

    paragraph = "a" * 353 + "b"
    assert repeated_tail((paragraph * 97)[:-71])
    assert not repeated_tail((paragraph * 97)[:-71] + "c")
    assert not repeated_tail(("a" * 512 + "b") * 5)
    assert not repeated_tail("a" * 2047)


@pytest.mark.parametrize("args", [
    ["--minimum-passed", "33"], ["--minimum-passed", "-1"], ["--task-count", "31"],
    ["--task-count", "64", "--minimum-passed", "65"],
])
def test_humaneval_rejects_invalid_size_or_threshold(args):
    from tools.vllm_evalscope import parse_args

    with pytest.raises(SystemExit):
        parse_args(["run", "--model", "model", *args])


def test_task_count_must_be_selected_before_reading_results(tmp_path):
    from tools import vllm_evalscope as suite

    make_run(tmp_path, "low_score", complete=True, task_count=64)
    cli = [str(tmp_path), "--model", "/models/model"]
    with pytest.raises(ValueError, match="summary"):
        suite.validate(suite.parse_args(cli))
    args = suite.parse_args(cli + ["--task-count", "64", "--minimum-passed", "64"])
    report = suite.validate(args)
    assert report["total"] == 64 and report["passed"] == 63
    assert report["complete_passed"] == 63 and report["incomplete_passes"] == []
    assert report["results"][-1]["task_id"] == "HumanEval/63"
    assert not suite.passed(args, report)
    args.minimum_passed = 63
    assert suite.passed(args, report)
    with pytest.raises(ValueError, match="Output count"):
        suite.inspect_mooncake([], task_count=64, output_lengths=[1] * 32)


@pytest.mark.parametrize("fault", ["duplicate", "missing", "mismatch", "metric", "scorer"])
def test_humaneval_64_rejects_incomplete_or_inconsistent_artifacts(tmp_path, fault):
    make_run(tmp_path, fault, task_count=64)
    with pytest.raises(ValueError):
        inspect_run(tmp_path, "/models/model", task_count=64)


def test_structured_evidence_is_independent_of_token_accounting(tmp_path):
    make_run(tmp_path, "thinking")
    set_review_answers(tmp_path, dict.fromkeys(range(32), "answer"))
    path = next(tmp_path.glob("predictions/*/*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        parts = [dict(type="reasoning", reasoning="private"), dict(type="text", text="answer")]
        row["model_output"]["choices"][0]["message"] = {"content": parts}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = inspect_run(tmp_path, "/models/model", require_reasoning_content=True)
    assert all(r["reasoning_chars"] == 7 and r["reasoning_tokens"] == 0 for r in result["results"])
    assert "private" not in json.dumps(result)
    with pytest.raises(ValueError, match="missing reasoning evidence"):
        inspect_run(tmp_path, "/models/model", require_reasoning_content=True, require_thinking=True)


@pytest.mark.parametrize("content", [
    "ordinary text", [], [dict(type="text", reasoning="other")],
    [dict(type="reasoning", reasoning="  ")], [dict(type="reasoning", reasoning=1)],
    [dict(type="reasoning", reasoning="hidden", redacted=True)],
])
def test_reject_unusable_reasoning_content_even_with_tokens(tmp_path, content):
    make_run(tmp_path)
    path = next(tmp_path.glob("predictions/*/*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for i, row in enumerate(rows):
        valid = [dict(type="reasoning", reasoning="private")]
        row["model_output"]["choices"][0]["message"] = {"content": valid if i != 31 else content}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="HumanEval/31"):
        inspect_run(tmp_path, "/models/model", require_reasoning_content=True)


@pytest.mark.parametrize("budget", [2, 3, -1])
def test_request_thinking_budget(tmp_path, budget):
    make_run(tmp_path)
    (tmp_path / "configs").mkdir()
    config = tmp_path / "configs/task_config.yaml"
    expected = {"thinking_token_budget": budget}
    config.write_text(json.dumps({"generation_config": {"extra_body": expected}}))
    report = inspect_run(tmp_path, "/models/model", expected_generation=expected)
    assert report["generation"] == expected
    config.write_text(json.dumps({"generation_config": {"extra_body": {"chat_template_kwargs": expected}}}))
    with pytest.raises(ValueError, match="missing generation option"):
        inspect_run(tmp_path, "/models/model", expected_generation=expected)


@pytest.mark.parametrize("budget", [0, 1, True, 2.0, -2])
def test_reject_invalid_or_exceeded_thinking_budget(tmp_path, budget):
    make_run(tmp_path)
    (tmp_path / "configs").mkdir()
    expected = {"thinking_token_budget": budget}
    (tmp_path / "configs/task_config.yaml").write_text(json.dumps({"generation_config": {"extra_body": expected}}))
    with pytest.raises(ValueError, match="thinking_token_budget"):
        inspect_run(tmp_path, "/models/model", expected_generation=expected)


def test_partial_expected_settings_cannot_hide_budget_overrun(tmp_path):
    make_run(tmp_path)
    (tmp_path / "configs").mkdir()
    config = {"max_tokens": 16, "extra_body": {"thinking_token_budget": 1}}
    (tmp_path / "configs/task_config.yaml").write_text(json.dumps({"generation_config": config}))
    with pytest.raises(ValueError, match="exceeds thinking_token_budget"):
        inspect_run(tmp_path, "/models/model", expected_generation={"max_tokens": 16})


def test_missing_usage_cannot_prove_zero_budget(tmp_path):
    make_run(tmp_path)
    path = next(tmp_path.glob("predictions/*/*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        del row["model_output"]["usage"]["reasoning_tokens"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "configs").mkdir()
    expected = {"thinking_token_budget": 0}
    (tmp_path / "configs/task_config.yaml").write_text(json.dumps({"generation_config": {"extra_body": expected}}))
    with pytest.raises(ValueError, match="Missing reasoning usage"):
        inspect_run(tmp_path, "/models/model", expected_generation=expected)


@pytest.mark.parametrize("config", [
    {"reasoning_effort": "high"},
    {"extra_body": {"reasoning_effort": "high"}},
    {"reasoning_effort": "high", "extra_body": {
        "chat_template_kwargs": {"reasoning_effort": "high"}}},
])
def test_request_reasoning_effort(tmp_path, config):
    make_run(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/task_config.yaml").write_text(json.dumps({"generation_config": config}))
    expected = {"reasoning_effort": "high"}
    assert inspect_run(tmp_path, "/models/model", expected_generation=expected)["generation"] == expected


@pytest.mark.parametrize("source", ["request", "extra_body"])
def test_conflicting_reasoning_effort(tmp_path, source):
    make_run(tmp_path)
    (tmp_path / "configs").mkdir()
    extra = {"chat_template_kwargs": {"reasoning_effort": "high"}}
    config = {"extra_body": extra}
    target = config if source == "request" else extra
    target["reasoning_effort"] = "low"
    (tmp_path / "configs/task_config.yaml").write_text(json.dumps({"generation_config": config}))
    with pytest.raises(ValueError, match="reasoning_effort"):
        inspect_run(tmp_path, "/models/model", expected_generation={"reasoning_effort": "high"})


@pytest.mark.parametrize("effort", ["high", "max"])
def test_generation_settings(tmp_path, effort):
    make_run(tmp_path)
    directory = tmp_path / "configs"
    directory.mkdir()
    config = {"seed": 0, "timeout": 1800, "retries": 0,
              "temperature": 0.6, "max_tokens": 7168, "extra_body": {
        "chat_template_kwargs": {"reasoning_effort": effort, "enable_thinking": True},
        "private": "omit-this-value",
    }}
    (directory / "task_config.yaml").write_text(json.dumps({
        "generation_config": config, "api_key": "omit-this-value", "seed": 42,
    }))
    report = inspect_run(tmp_path, "/models/model", expected_generation={
        "seed": 0, "reasoning_effort": effort, "enable_thinking": True,
        "timeout": 1800, "retries": 0,
    })
    assert report["generation"]["max_tokens"] == 7168
    assert report["generation"]["reasoning_effort"] == effort
    assert "omit-this-value" not in json.dumps(report)
    assert report["repeated_tail"] == []
    for invalid in ({"seed": 42}, {"seed": False}, {"enable_thinking": 1},
                    {"timeout": 600}, {"retries": False},
                    {"top_p": 1.0}, {"reasoning_effort": "xhigh"}, {}):
        with pytest.raises(ValueError):
            inspect_run(tmp_path, "/models/model", expected_generation=invalid)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("duplicate", [False, True])
def test_multiple_calls_are_counted_and_still_fail(monkeypatch, capsys, stream, duplicate):
    import io
    from tools import vllm_tool_probe as probe

    function = dict(name="lookup_order", arguments='{"order_id":4731}')
    other = function if duplicate else dict(name="private", arguments="private args")
    if stream:
        events = _tool_events()
        # Calls can arrive interleaved and share a chunk.
        events[3]["choices"][0]["delta"]["tool_calls"].append(
            dict(index=1, id="call-b", type="function", function=dict(name=other["name"])))
        events[4]["choices"][0]["delta"]["tool_calls"].append(
            dict(index=1, function=dict(arguments=other["arguments"])))
        response = _tool_sse(events)
    else:
        calls = [dict(type="function", function=f) for f in (function, other)]
        message = dict(reasoning="hidden", tool_calls=calls)
        choice = dict(finish_reason="tool_calls", message=message)
        response = io.BytesIO(json.dumps(dict(choices=[choice])).encode())
    monkeypatch.setattr(probe.urllib.request, "urlopen", lambda *a, **kw: response)
    monkeypatch.setattr("sys.argv", ["probe", "8000", "model"] + (["--stream"] if stream else []))
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 1
    output = capsys.readouterr().out
    result = json.loads(output)
    assert not result["tool_ok"] and not result["structured_ok"]
    assert result["call_error"] == "call_count"
    assert result["tool_call_count"] == 2
    assert result["matching_call_count"] == (2 if duplicate else 1)
    for private in ("lookup_order", "private", "hidden", "call-b", "4731"):
        assert private not in output


@pytest.mark.parametrize("arguments,issue", [
    ('{"order_id":4721}', "argument_value"),
    ('{"order_id":"4731"}', "argument_type"),
    ('{"order_id":4731.0}', "argument_type"),
    ('{"order_id":true}', "argument_type"),
    ('{"order_id":4731,"private":1}', "argument_keys"),
    ('[["order_id",4731]]', "argument_keys"),
    ('{"order_id":4721,"order_id":4731}', "argument_json"),
    ('not json', "argument_json"),
    (None, "argument_json"),
])
def test_tool_failure_category_hides_response(arguments, issue):
    from tools.vllm_tool_probe import check_call

    call = dict(type="function", function=dict(name="lookup_order", arguments=arguments))
    message = dict(reasoning="private", tool_calls=[call])
    result = check_call(dict(choices=[dict(message=message, finish_reason="tool_calls")]))
    assert not result["tool_ok"] and result["matching_call_count"] == 0
    assert result["call_error"] == issue
    assert all(key not in json.dumps(result) for key in ("private", "4721", "4731", "order_id"))


def test_parsed_tool_call_requires_one_typed_argument_and_reasoning():
    from tools.vllm_tool_probe import check_call

    function = dict(name="lookup_order", arguments='{"order_id":4731}')
    call = dict(type="function", function=function)
    message = dict(reasoning_content="not for export", tool_calls=[call])
    choice = dict(finish_reason="tool_calls", message=message)
    reply = dict(choices=[choice])
    assert check_call(reply)["tool_ok"]
    assert "not for export" not in json.dumps(check_call(reply))
    for arguments in ('{"order_id":4731.0}', '{"order_id":"4731"}', '{}', 'broken',
                      '{"order_id":4731,"extra":true}', None):
        assert not check_call(dict(choices=[dict(choice, message=dict(
            message, tool_calls=[dict(call, function=dict(function, arguments=arguments))],
        ))]))["tool_ok"]
    for invalid in ([], [choice, choice], [dict(choice, finish_reason="stop")],
                    [dict(choice, message=dict(message, tool_calls=[call, call]))]):
        assert not check_call(dict(choices=invalid))["tool_ok"]
    message["reasoning_content"] = " "
    assert not check_call(reply)["tool_ok"]
    assert check_call(reply)["structured_ok"] and not check_call(reply)["has_reasoning"]
    call["type"] = "other"
    result = check_call(reply, require_thinking=False)
    assert not result["structured_ok"] and result["call_error"] == "call_type"
    call["type"] = "function"
    assert check_call(reply, require_thinking=False)["tool_ok"]
    function["name"] = "other_tool"
    result = check_call(reply, require_thinking=False)
    assert not result["tool_ok"] and result["call_error"] == "function_name"


@pytest.mark.parametrize("mode,finish", [
    ("auto", "tool_calls"), ("required", "tool_calls"), ("named", "stop"),
])
@pytest.mark.parametrize("single", [False, True])
def test_tool_finish_matches_official_choice(monkeypatch, capsys, mode, finish, single):
    import io
    import sys
    from tools import vllm_tool_probe as probe

    call = dict(type="function", function=dict(name="lookup_order", arguments='{"order_id":4731}'))
    choice = dict(message=dict(tool_calls=[call]), finish_reason=finish)

    def reply(request, timeout):
        expected = dict(type="function", function=dict(name="lookup_order")) if mode == "named" else mode
        payload = json.loads(request.data)
        assert request.full_url == "http://127.0.0.1:8000/v1/chat/completions"
        assert "presence_penalty" not in payload and "return_token_ids" not in payload
        assert "cache_salt" not in payload
        assert payload["tool_choice"] == expected
        if single:
            assert payload["parallel_tool_calls"] is False
        else:
            assert "parallel_tool_calls" not in payload
        return io.BytesIO(json.dumps(dict(choices=[choice])).encode())

    monkeypatch.setattr(probe.urllib.request, "urlopen", reply)
    options = ["--no-parallel-tool-calls"] if single else []
    monkeypatch.setattr(sys, "argv", ["probe", "8000", "model", "--without-thinking",
                                     "--tool-choice", mode, *options])
    probe.main()
    result = json.loads(capsys.readouterr().out)
    assert result["tool_ok"]
    assert "call_error" not in result
    assert result.get("parallel_tool_calls") is (False if single else None)
    for bad in {"stop", "tool_calls", "length"} - {finish}:
        choice["finish_reason"] = bad
        with pytest.raises(SystemExit):
            probe.main()
        result = json.loads(capsys.readouterr().out)
        assert not result["tool_ok"] and result["call_error"] == "finish_reason"


@pytest.mark.parametrize("host,authority", [
    ("prefill-1.example", "prefill-1.example"), ("192.0.2.10", "192.0.2.10"),
    ("::1", "[::1]"), ("[2001:db8::1]", "[2001:db8::1]"),
])
def test_tool_remote_host_and_cold_cache(monkeypatch, capsys, host, authority):
    import io
    import sys
    from tools import vllm_tool_probe as probe

    call = dict(type="function", function=dict(name="lookup_order", arguments='{"order_id":4731}'))
    message = dict(tool_calls=[call], reasoning="private reasoning")

    def reply(request, timeout):
        assert request.full_url == f"http://{authority}:8000/v1/chat/completions"
        payload = json.loads(request.data)
        assert payload["cache_salt"] == "cold-run-01"
        assert "host" not in payload
        return io.BytesIO(json.dumps(dict(choices=[
            dict(message=message, finish_reason="tool_calls")])).encode())

    monkeypatch.setattr(probe.urllib.request, "urlopen", reply)
    monkeypatch.setattr(sys, "argv", ["probe", "8000", "model", "--host", host,
                                      "--cache-salt", "cold-run-01"])
    probe.main()
    output = capsys.readouterr().out
    assert json.loads(output)["tool_ok"]
    assert "private reasoning" not in output and "cold-run-01" not in output
    message["tool_calls"] = []
    with pytest.raises(SystemExit) as exc:
        probe.main()
    output = capsys.readouterr().out
    assert exc.value.code == 1 and not json.loads(output)["tool_ok"]
    assert "private reasoning" not in output


@pytest.mark.parametrize("option,value", [
    ("--cache-salt", ""), ("--host", ""), ("--host", " "), ("--host", "p:8000"),
    ("--host", "http://p"), ("--host", "user@p"), ("--host", "p/path"),
    ("--host", "p?query"), ("--host", "p#fragment"), ("--host", "p\\path"),
    ("--host", "p\nother"), ("--host", "[::1]@other"), ("--host", "::1%zone/path"),
])
def test_tool_rejects_invalid_host_or_empty_salt_before_request(monkeypatch, capsys, option, value):
    import sys
    from tools import vllm_tool_probe as probe

    monkeypatch.setattr(probe.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("network"))
    monkeypatch.setattr(sys, "argv", ["probe", "8000", "model", option, value])
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2 and option in capsys.readouterr().err


@pytest.mark.parametrize("option,value", [
    ("--presence-penalty", "nan"), ("--presence-penalty", "inf"),
    ("--presence-penalty", "-2.1"), ("--presence-penalty", "2.1"),
    ("--tool-start-token-id", "-1"),
])
def test_tool_sampling_validation(monkeypatch, capsys, option, value):
    from tools import vllm_tool_probe as probe

    monkeypatch.setattr(probe.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("network"))
    monkeypatch.setattr("sys.argv", ["probe", "8000", "model", option, value])
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2 and option in capsys.readouterr().err


@pytest.mark.parametrize("body", [b"", b"null", b"{}", b'{"choices":[]}'])
def test_tool_rejects_empty_response_even_without_thinking(monkeypatch, body):
    import io
    import sys
    from tools import vllm_tool_probe as probe

    monkeypatch.setattr(probe.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(body))
    monkeypatch.setattr(sys, "argv", ["probe", "8000", "model", "--without-thinking"])
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code


def _tool_events(finish="tool_calls", count=12):
    def chunk(**delta):
        return dict(choices=[dict(index=0, delta=delta, finish_reason=None)], usage=None)

    return [
        chunk(role="assistant", reasoning="hidden "),
        chunk(reasoning_content="thought", content="private answer"),
        chunk(tool_calls=[dict(index=0, id="call-a", type="function",
                               function=dict(name="lookup_", arguments=""))]),
        chunk(tool_calls=[dict(index=0, function=dict(name="order", arguments='{"order_'))]),
        chunk(tool_calls=[dict(index=0, function=dict(arguments='id":4731}'))]),
        dict(choices=[dict(index=0, delta={}, finish_reason=finish)]),
        dict(choices=[], usage=dict(completion_tokens=27,
                                    completion_tokens_details=dict(reasoning_tokens=count))),
    ]


def _tool_sse(events, done=True):
    import io
    chunks = "".join(f"data: {json.dumps(event)}\r\n\r\n" for event in events)
    return io.BytesIO((": keep-alive\n\n" + chunks + ("data: [DONE]\n\n" if done else "")).encode())


@pytest.mark.parametrize("stream", [False, True])
def test_tool_rejects_duplicate_wire_fields(monkeypatch, stream):
    import io
    from tools import vllm_tool_probe as probe

    if stream:
        raw = _tool_sse(_tool_events()).read()
    else:
        call = dict(type="function", function=dict(name="lookup_order", arguments='{"order_id":4731}'))
        message = dict(tool_calls=[call], reasoning="private")
        raw = json.dumps(dict(choices=[dict(message=message, finish_reason="tool_calls")])).encode()
    raw = raw.replace(b'"choices":', b'"choices": [], "choices":', 1)
    monkeypatch.setattr(probe.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(raw))
    with pytest.raises(ValueError, match="invalid"):
        probe.run_probe(["8000", "model"] + (["--stream"] if stream else []))


@pytest.mark.parametrize("mode,finish", [
    ("auto", "tool_calls"), ("required", "tool_calls"), ("named", "stop"),
])
@pytest.mark.parametrize("stream", [False, True])
def test_tool_usage_and_stream(monkeypatch, capsys, mode, finish, stream):
    import io
    from tools import vllm_tool_probe as probe

    events = _tool_events(finish)

    def reply(request, timeout):
        payload = json.loads(request.data)
        if stream:
            assert payload["stream"] is True and payload["stream_options"] == {"include_usage": True}
            return _tool_sse(events)
        assert "stream" not in payload and "stream_options" not in payload
        call = dict(type="function", function=dict(name="lookup_order", arguments='{"order_id":4731}'))
        message = dict(tool_calls=[call], reasoning="hidden thought", content="private answer")
        return io.BytesIO(json.dumps(dict(choices=[dict(message=message, finish_reason=finish)],
                                          usage=events[-1]["usage"])).encode())

    monkeypatch.setattr(probe.urllib.request, "urlopen", reply)
    argv = ["probe", "8000", "model", "--tool-choice", mode, "--require-reasoning-usage"]
    monkeypatch.setattr("sys.argv", argv + (["--stream"] if stream else []))
    probe.main()
    output = capsys.readouterr().out
    assert "hidden" not in output and "thought" not in output and "private" not in output
    result = json.loads(output)
    assert result["tool_ok"] and result["reasoning_usage_ok"] and result["structured_ok"]
    assert result["reasoning_chars"] == len("hidden thought")
    assert result["tokens"] == events[-1]["usage"]
    assert result.get("stream", False) is stream
    events[-1]["usage"]["completion_tokens_details"]["reasoning_tokens"] = 0
    with pytest.raises(SystemExit) as exc:
        probe.main()
    result = json.loads(capsys.readouterr().out)
    assert exc.value.code == 1 and result["structured_ok"] and not result["tool_ok"]
    assert not result["reasoning_usage_ok"]


@pytest.mark.parametrize("count", [None, 0, -1, 1.5, True, "3", 28])
def test_tool_usage_requires_positive_integer(count):
    from tools import vllm_tool_probe as probe

    reply = probe.stream_reply(_tool_sse(_tool_events(count=count)))
    assert probe.check_call(reply)["tool_ok"]
    assert not probe.check_call(reply, require_reasoning_usage=True)["tool_ok"]


@pytest.mark.parametrize("fault", [
    "empty", "truncated", "no_finish", "no_done", "missing_usage", "broken_event",
    "second_index", "second_id", "second_call", "second_choice", "bad_args", "after_finish",
])
def test_tool_stream_rejects_incomplete_or_mixed_calls(monkeypatch, capsys, fault):
    from tools import vllm_tool_probe as probe

    events = _tool_events("length" if fault == "truncated" else "tool_calls")
    fragments = events[3]["choices"][0]["delta"]["tool_calls"]
    if fault == "empty":
        events = []
    elif fault == "no_finish":
        del events[-2:]
    elif fault == "missing_usage":
        events.pop()
    elif fault == "second_index":
        fragments[0]["index"] = 1
    elif fault == "second_id":
        fragments[0]["id"] = "call-b"
    elif fault == "second_call":
        fragments.append(dict(index=1, id="call-b"))
    elif fault == "second_choice":
        events[3]["choices"][0]["index"] = 1
    elif fault == "bad_args":
        del events[4]
    elif fault == "after_finish":
        events.insert(-1, events[0])
    elif fault == "broken_event":
        events.insert(2, dict(error="private error"))
    monkeypatch.setattr(probe.urllib.request, "urlopen", lambda *a, **kw: _tool_sse(events, fault != "no_done"))
    monkeypatch.setattr("sys.argv", ["probe", "8000", "model", "--stream", "--require-reasoning-usage"])
    with pytest.raises(SystemExit) as exc:
        probe.main()
    captured = capsys.readouterr()
    assert exc.value.code
    for text in ("hidden", "thought", "private", "call-a", "call-b"):
        assert text not in captured.out + captured.err + str(exc.value)


@pytest.mark.parametrize('options,expected', [
    ([], {'top_p': 1.0}),
    (['--top-p', '0.95', '--top-k', '0'], {'top_p': 0.95, 'top_k': 0}),
])
def test_calculated_order_keeps_tool_schema_and_sampling(monkeypatch, capsys, options, expected):
    import io
    import sys
    from tools import vllm_tool_probe as probe

    def reply(request, timeout):
        payload = json.loads(request.data)
        prompt = payload['messages'][0]['content']
        assert '4731' not in prompt and '67 times 71 minus 26' in prompt
        assert payload['chat_template_kwargs'] == {'reasoning_effort': 'high'}
        assert payload['seed'] == 0 and payload['temperature'] == 0.9
        assert payload['tool_choice'] == 'auto'
        assert {key: payload[key] for key in expected} == expected
        function = dict(name='lookup_order', arguments=json.dumps({'order_id': 67 * 71 - 26}))
        msg = dict(tool_calls=[dict(type='function', function=function)], reasoning='private')
        return io.BytesIO(json.dumps(dict(choices=[
            dict(message=msg, finish_reason='tool_calls')])).encode())

    monkeypatch.setattr(probe.urllib.request, 'urlopen', reply)
    monkeypatch.setattr(sys, 'argv', ['probe', '18943', 'model', '--compute-order',
                                     '--effort', 'high', '--temperature', '0.9', '--seed', '0', *options])
    probe.main()
    output = capsys.readouterr().out
    assert 'private' not in output
    result = json.loads(output)
    assert result['tool_ok'] and result['structured_ok'] and result['has_reasoning']


@pytest.mark.parametrize("expected,ids", [
    ("changed", [[1], [2], [3], [1]]),
    ("indistinguishable", [[1], [2], [2]]),
    ("unstable", [[1], [2], [3], [4]]),
    ("name_unchanged", [[1], [1]]),
    ("parameter_unchanged", [[1], [2], [1]]),
    ("prompt_mismatch", [[4]]),
    ("unavailable", [[]]),
    ("unavailable", [[False]]),
    ("unavailable", [[-1]]),
    ("unavailable", [None]),
])
@pytest.mark.parametrize("stream", [False, True])
def test_tool_render_checks_input_not_echoed_schema(monkeypatch, expected, ids, stream):
    import io
    from tools import vllm_tool_probe as probe

    calls = []

    def reply(request, timeout):
        payload = json.loads(request.data)
        calls.append(payload)
        if len(calls) == 1:
            assert request.full_url.endswith("/v1/chat/completions")
            assert payload["return_token_ids"] is True
            if stream:
                events = _tool_events("tool_calls")
                events[0]["prompt_token_ids"] = [1]
                events[-1]["usage"]["prompt_tokens"] = 1
                return _tool_sse(events)
            function = dict(name="lookup_order", arguments='{"order_id":4731}')
            message = dict(tool_calls=[dict(type="function", function=function)])
            return io.BytesIO(json.dumps(dict(prompt_token_ids=[1], usage=dict(prompt_tokens=1), choices=[
                dict(message=message, finish_reason="tool_calls")])).encode())
        assert request.full_url == "http://127.0.0.1:8000/tokenize"
        assert set(payload) == {"messages", "model", "tools", "chat_template_kwargs"}
        assert payload["chat_template_kwargs"] == calls[0]["chat_template_kwargs"]
        assert payload["messages"] == calls[0]["messages"]
        pos = len(calls) - 2
        if pos in (0, 3):
            assert payload["tools"] == calls[0]["tools"]
        fn = payload["tools"][0]["function"]
        assert fn["name"] == ("lookup_invoice" if pos == 1 else "lookup_order")
        key = "invoice_id" if pos == 2 else "order_id"
        assert fn["parameters"]["required"] == [key]
        assert fn["parameters"]["properties"] == {key: {"type": "integer"}}
        return io.BytesIO(json.dumps(dict(request_id=pos, tools=payload["tools"],
                                          count=1, tokens=ids[pos])).encode())

    monkeypatch.setattr(probe.urllib.request, "urlopen", reply)
    args = ["8000", "model", "--check-tool-render", "--without-thinking", "--effort", "high"]
    receipt = probe.run_probe(args + (["--stream"] if stream else []))
    assert len(calls) == 1 + len(ids)
    assert receipt["structured_ok"] and receipt["tool_render"] == expected
    assert receipt["tool_ok"] is (expected == "changed")
    assert not any(k in json.dumps(receipt) for k in ("token_ids", "invoice", "4731"))


@pytest.mark.parametrize("reply", [None, [], {"choices": []}])
def test_tool_render_invalid_reply_returns_failure(monkeypatch, reply):
    import io
    from tools import vllm_tool_probe as probe

    response = Mock(return_value=io.BytesIO(json.dumps(reply).encode()))
    monkeypatch.setattr(probe.urllib.request, "urlopen", response)
    result = probe.run_probe(["8000", "model", "--check-tool-render"])
    assert not result["tool_ok"] and result["tool_render"] == "unavailable"
    response.assert_called_once()


@pytest.mark.parametrize("prompts,count", [
    ([], 1), ([[1], [1]], 1), ([[True]], 1), ([[1]], True), ([[1]], 2), ([[1]], None),
])
def test_tool_render_requires_unique_generation_prompt(monkeypatch, prompts, count):
    from tools import vllm_tool_probe as probe

    monkeypatch.setattr(probe.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("unexpected IO"))
    assert probe._render_check("", {}, prompts, {"prompt_tokens": count}) == "unavailable"


@pytest.mark.parametrize("mode", ["named", "required"])
def test_tool_render_rejects_forced_choice_before_io(monkeypatch, mode):
    from tools import vllm_tool_probe as probe

    monkeypatch.setattr(probe.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("unexpected IO"))
    with pytest.raises(SystemExit) as error:
        probe.run_probe(["8000", "model", "--check-tool-render", "--tool-choice", mode])
    assert error.value.code == 2


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ids,count", [
    ([82783, 88321, 4], 1), ([88321, 88321, 4], 2), ([82783, 4, 4], 0),
    ([88321, 4], None), (None, None), ([False, 88321, 4], None),
])
def test_tool_generated_markers(monkeypatch, capsys, stream, ids, count):
    import io
    from tools import vllm_tool_probe as probe

    events = _tool_events()
    events[-1]["usage"] = {"completion_tokens": 3}

    def reply(request, timeout):
        body = json.loads(request.data)
        assert body["presence_penalty"] == 1.5 and body["return_token_ids"] is True
        assert "tool_start_token_id" not in body
        if stream:
            events[0]["prompt_token_ids"] = [88321]
            if ids is not None:
                events[1]["choices"][0]["token_ids"] = ids[:1]
                events[2]["choices"][0]["token_ids"] = ids[1:]
            return _tool_sse(events)
        call = dict(type="function", function=dict(name="lookup_order", arguments='{"order_id":4731}'))
        message = dict(tool_calls=[call], reasoning="private")
        choice = dict(message=message, finish_reason="tool_calls", token_ids=ids)
        return io.BytesIO(json.dumps(dict(choices=[choice], prompt_token_ids=[88321],
                                          usage=events[-1]["usage"])).encode())

    monkeypatch.setattr(probe.urllib.request, "urlopen", reply)
    argv = ["probe", "8000", "model", "--presence-penalty", "1.5", "--tool-start-token-id", "88321"]
    monkeypatch.setattr("sys.argv", argv + (["--stream"] if stream else []))
    if count == 1:
        probe.main()
    else:
        with pytest.raises(SystemExit) as exc:
            probe.main()
        assert exc.value.code == 1
    captured = capsys.readouterr()
    for private in ("82783", "88321", "private", "hidden", "thought"):
        assert private not in captured.out + captured.err
    result = json.loads(captured.out)
    assert result["generated_tool_starts"] == count
    assert result["presence_penalty"] == 1.5
    assert result["structured_ok"] and result["tool_ok"] == (count == 1)


class SpeculativeWindowTests(unittest.TestCase):
    model = "/llm-models/ZhipuAI/GLM-4.7-Flash"

    def scrape(self, engine=0, drafts=4, accepted=5, *, tokens=None, waiting=0, running=0):
        from tools import vllm_mooncake_probe as probe

        tags = f'model_name="{self.model}",engine="{engine}"'
        counters = {probe.DRAFTS: drafts, probe.DRAFT_TOKENS: drafts * 3 if tokens is None else tokens,
                    probe.ACCEPTED: accepted, "num_requests_running": running, "num_requests_waiting": waiting}
        return "".join(f"vllm:{key}{{{tags}}} {value}\n" for key, value in counters.items() if value is not None)

    def inspect(self, before, after, n=1, **options):
        from tools.vllm_evalscope import inspect_speculative

        paths = [Mock(read_text=Mock(return_value=text)) for text in (before, after)]
        return inspect_speculative(paths, model=self.model, draft_width=3, expected_decode_engines=n, **options)

    def positions(self, engine=0, drafts=4, accepted=(4, 3, 2), *, verified=None,
                  accepted_total=None, verified_total=None, running=0, waiting=0):
        verified = (drafts,) * len(accepted) if verified is None else verified
        total = sum(accepted) if accepted_total is None else accepted_total
        text = self.scrape(engine, drafts, total, tokens=drafts * len(accepted),
                           running=running, waiting=waiting)
        tags = f'engine="{engine}",model_name="{self.model}"'
        checked = sum(verified) if verified_total is None else verified_total
        text += f"vllm:spec_decode_num_verified_tokens_total{{{tags}}} {checked}\n"
        for name, counts in (("accepted", accepted), ("verified", verified)):
            for pos, value in enumerate(counts):
                text += (f'vllm:spec_decode_num_{name}_tokens_per_pos_total'
                         f'{{{tags},position="{pos}"}} {value}\n')
        return text

    def test_draft_preflight_cli_requires_matching_baseline(self):
        from tools.vllm_draft_preflight import main

        args = ["preflight", "metrics.before", "--model", self.model, "--draft-width", "3"]
        with patch("sys.argv", args), patch("pathlib.Path.read_text", return_value=self.positions()), \
                patch("builtins.print") as message:
            main()
            self.assertIn("Draft baseline ready", message.call_args.args[0])
        with patch("sys.argv", args), patch("pathlib.Path.read_text", return_value=self.scrape()), \
                patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)

    def test_draft_baseline_requires_complete_counters_but_not_prior_acceptance(self):
        from tools.vllm_mooncake_probe import check_draft_baseline

        zero = self.positions(drafts=0, accepted=(0, 0, 0))
        for text in (zero, self.positions(accepted=(0, 0, 0))):
            self.assertIsNone(check_draft_baseline(text, model=self.model, draft_width=3))
        multi = self.positions(1) + zero
        self.assertIsNone(check_draft_baseline(multi, model=self.model, draft_width=3,
                                               expected_decode_engines=2))

    def test_draft_baseline_rust_totals_without_positions_need_warmup(self):
        from tools.vllm_mooncake_probe import check_draft_baseline

        zero = self.positions(drafts=0, accepted=(0, 0, 0))
        cold = "".join(line for line in zero.splitlines(keepends=True) if "_per_pos_total" not in line)
        with self.assertRaisesRegex(ValueError, "warm"):
            check_draft_baseline(cold, model=self.model, draft_width=3)

    def test_draft_baseline_rejects_partial_foreign_or_busy_engines(self):
        from tools.vllm_mooncake_probe import check_draft_baseline

        text = self.positions()
        for line in text.splitlines(keepends=True):
            if 'position="1"' not in line and "verified_tokens_total" not in line:
                continue
            for bad in (text.replace(line, ""), text + line):
                with self.subTest(metric=line, length=len(bad)), self.assertRaises(ValueError):
                    check_draft_baseline(bad, model=self.model, draft_width=3)
        second = self.positions(1)
        missing = next(line for line in second.splitlines(keepends=True) if 'position="2"' in line)
        for fault, snapshot, width, engines in (
            ("model", text.replace(self.model, "other"), 3, 1),
            ("running", self.positions(running=1), 3, 1),
            ("short-width", text, 2, 1),
            ("long-width", text, 4, 1),
            ("missing-engine", text, 3, 2),
            ("partial-engine", text + second.replace(missing, ""), 3, 2),
            ("waiting-engine", text + self.positions(1, waiting=1), 3, 2),
        ):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                check_draft_baseline(snapshot, model=self.model, draft_width=width,
                                     expected_decode_engines=engines)

    def test_all_draft_positions_sum_window_deltas_across_engines(self):
        from tools import vllm_mooncake_probe as probe

        start = self.positions() + self.positions(1)
        # Only engine 0 accepts the final position during this window.
        end = self.positions(1, 6, (6, 4, 2)) + self.positions(0, 8, (8, 6, 3))
        result = self.inspect(start, end, 2, require_all_draft_positions=True)
        self.assertEqual(result["accepted_by_position"], [6, 4, 1])
        self.assertEqual(result["verified_by_position"], [6, 6, 6])
        for key in ("accepted_by_position", "verified_by_position"):
            self.assertTrue(all(type(value) is int for value in result[key]))
        self.assertEqual(result[probe.ACCEPTED], 11)
        self.assertEqual(result[probe.DRAFTS], 6)
        self.assertEqual(result[probe.DRAFT_TOKENS], 18)

    def test_all_draft_positions_opt_in_preserves_legacy_totals(self):
        start, end = self.scrape(), self.scrape(0, 8, 13)
        legacy = self.inspect(start, end)
        self.assertEqual(self.inspect(start, end, require_all_draft_positions=False), legacy)
        self.assertNotIn("accepted_by_position", legacy)
        self.assertNotIn("verified_by_position", legacy)
        with self.assertRaises(ValueError):
            self.inspect(start, end, require_all_draft_positions=True)
        # Historical acceptances do not cover a position with no new acceptances.
        for accepted in ((8, 6, 2), (4, 3, 2)):
            start, end = self.positions(), self.positions(0, 8, accepted)
            self.assertNotIn("accepted_by_position", self.inspect(start, end))
            with self.subTest(accepted=accepted), self.assertRaises(ValueError):
                self.inspect(start, end, require_all_draft_positions=True)

    def test_all_draft_positions_require_exact_series_at_both_boundaries(self):
        start, end = self.positions(), self.positions(0, 8, (8, 6, 3))
        for boundary, text in enumerate((start, end)):
            for line in text.splitlines(keepends=True):
                if "verified_tokens_total" not in line and 'position="2"' not in line:
                    continue
                invalid = [text.replace(line, ""), text + line]
                if 'position="2"' in line:
                    invalid.extend(text.replace(line, bad) for bad in (
                        line.replace('position="2"', 'position="3"'),
                        line.replace('position="2"', 'position="02"'),
                        line.replace(',position="2"', ""),
                        line.rsplit(" ", 1)[0] + " 2.5\n",
                        line.replace('engine="0"', 'engine="1"'),
                        line.replace(self.model, "foreign"),
                    ))
                for bad in invalid:
                    with self.subTest(boundary=boundary, metric=line), self.assertRaises(ValueError):
                        self.inspect(bad if boundary == 0 else start, end if boundary == 0 else bad,
                                     require_all_draft_positions=True)

    def test_all_draft_positions_check_each_engine_before_aggregation(self):
        start = self.positions() + self.positions(1)
        # Each bad pair still has plausible aggregate counters and position sums.
        for fault, first, second in (
            ("reset", dict(accepted=(8, 6, 1)), dict(accepted=(8, 6, 4))),
            ("increasing", dict(accepted=(6, 6, 3)), dict(accepted=(8, 5, 3))),
            ("over-accepted", dict(accepted=(9, 6, 3)), dict(accepted=(7, 5, 3))),
            ("verified-width", dict(verified=(7, 9, 8), accepted=(7, 5, 3)), dict(verified=(9, 7, 8))),
            ("verified-total", dict(verified_total=23), dict(verified_total=25)),
            ("accepted-total", dict(accepted_total=16), dict(accepted_total=18)),
        ):
            def finish(engine, change):
                return self.positions(engine, drafts=8, **{"accepted": (8, 6, 3), **change})
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.inspect(start, finish(0, first) + finish(1, second), 2, require_all_draft_positions=True)

    def test_two_engines_one_idle(self):
        from tools import vllm_mooncake_probe as probe

        start = self.scrape() + self.scrape(1)
        end = self.scrape(1) + self.scrape(0, 8, 13)
        self.assertEqual(self.inspect(start, end, 2), {
            "engines_checked": 2, "draft_width": 3, probe.DRAFTS: 4,
            probe.DRAFT_TOKENS: 12, probe.ACCEPTED: 8,
        })
        with self.assertRaisesRegex(ValueError, "Expected 1 decode engines"):
            self.inspect(start, end)

    def test_require_every_engine_to_produce_new_drafts(self):
        from tools import vllm_mooncake_probe as probe
        from tools.vllm_evalscope import inspect_speculative

        before = self.scrape() + self.scrape(1)
        options = dict(model=self.model, draft_width=3, expected_decode_engines=2,
                       require_active_decode_engines=True)
        paths = [Mock(read_text=Mock(return_value=before)), Mock()]
        paths[1].read_text.return_value = self.scrape(1) + self.scrape(0, 8, 13)
        with self.assertRaisesRegex(ValueError, "decode engine 1"):
            inspect_speculative(paths, **options)
        paths[1].read_text.return_value = self.scrape(1, 6, 5) + self.scrape(0, 8, 13)
        activity = inspect_speculative(paths, **options)["decode_activity"]
        self.assertEqual(activity["0"][probe.DRAFTS], 4)
        self.assertEqual(activity["1"][probe.ACCEPTED], 0)

    def test_per_engine_faults_cannot_cancel(self):
        start = self.scrape() + self.scrape(1)
        for end, error in (
            (self.scrape(0, 3, 4) + self.scrape(1, 9, 14), "counter reset"),
            (self.scrape(0, 6, 8, tokens=17) + self.scrape(1, 6, 8, tokens=19), "draft width"),
            (self.scrape(0, 5, 9) + self.scrape(1, 7, 6), "acceptance counters"),
            (self.scrape(0, 8, 13) + self.scrape(1, accepted=None), "missing metric"),
            (self.scrape(0, 8, 13) + self.scrape(1, waiting=1), "no idle"),
            (self.scrape(0, 8, 13), "engine set changed"),
            (start, "no speculative decoding"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.inspect(start, end, 2)

    def test_rejects_incomplete_or_foreign_evidence(self):
        start, end = self.scrape(), self.scrape(0, 8, 13)
        for before, after, n, error in (
            (start, end, 2, "Expected 2 decode engines"),
            (self.scrape(1), self.scrape(1, 8, 13), 1, "engine IDs"),
            (start, end.replace(self.model, "other"), 1, "engine set changed"),
            (start.replace(self.model, "other"), end.replace(self.model, "other"), 1, "model_name"),
            (start.replace(',engine="0"', ""), end.replace(',engine="0"', ""), 1, "engine labels"),
            (self.scrape(running=1), end, 1, "no idle"),
            (self.scrape(waiting=None), end, 1, "missing metric"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.inspect(before, after, n)

    def test_cli_keeps_accuracy_failure(self):
        import io
        from tools import vllm_evalscope as suite

        args = ["check", "run", "--model", self.model, "--speculative-metrics", "before", "after",
                "--draft-width", "3"]
        report = dict(passed=31, truncated=[], empty_answers=["HumanEval/14"], results=[dict(output_tokens=3)] * 32)
        scrapes = [self.scrape() + _finished(self.model, 0, 0),
                   self.scrape(0, 8, 13) + _finished(self.model, 0, 32)]
        with patch("sys.argv", args), patch.object(suite, "inspect_run", return_value=report), \
                patch.object(suite.Path, "read_text", side_effect=scrapes), \
                patch("sys.stdout", new_callable=io.StringIO) as output, self.assertRaises(SystemExit) as exc:
            suite.main()
        self.assertEqual(exc.exception.code, 1)
        result = json.loads(output.getvalue())
        self.assertEqual(result["empty_answers"], ["HumanEval/14"])
        self.assertEqual(result["speculative"]["engines_checked"], 1)
        self.assertNotIn("mooncake", result)

    def test_invalid_cli_combinations(self):
        from tools.vllm_evalscope import main

        pair = ["--speculative-metrics", "before", "after"]
        width = ["--draft-width", "3"]
        for options in (pair, width, pair + ["--draft-width", "0"],
                        pair + width + ["--expected-decode-engines", "-1"],
                        pair + width + ["--transfers-per-task", "2"],
                        ["--require-all-draft-positions"],
                        ["--mooncake-metrics", "p0", "p1", "d0", "d1", *width, "--require-all-draft-positions"],
                        pair + width + ["--mooncake-metrics", "p0", "p1", "d0", "d1"]):
            with self.subTest(options=options), patch("sys.argv", ["check", "run", "--model", "m", *options]), \
                    patch("sys.stderr"), self.assertRaises(SystemExit) as exc:
                main()
            self.assertEqual(exc.exception.code, 2)


def _mooncake_window(tmp_path, transfers, fault=None):
    from tools import vllm_mooncake_probe as probe

    def snapshot(name, **counts):
        fields = (probe.TRANSFERS, probe.BYTES, probe.EXTERNAL,
                  *probe.ERRORS, *probe.SPEC_COUNTERS)
        dest = tmp_path / name
        dest.write_text(''.join(
            f'vllm:{key}{{source="external_kv_transfer"}} {counts.get(key, 0)}\n'
            for key in fields))
        return dest

    # One probe before the measurement. Ignore previous failures but flag new ones.
    p0 = snapshot('p0', **{probe.TRANSFERS: 1, probe.BYTES: 33})
    p1 = snapshot('p1', **{
        probe.TRANSFERS: transfers + 1,
        probe.BYTES: 0 if fault == 'reset' else 200})
    d0 = snapshot('d0', **{probe.ERRORS[0]: 1})
    d1 = snapshot('d1', **{probe.EXTERNAL: 0 if fault == 'local' else 4299,
                            probe.ERRORS[0]: 2 if fault == 'failure' else 1,
                            probe.DRAFTS: 100, probe.DRAFT_TOKENS: 300, probe.ACCEPTED: 42})
    return [p0, p1, d0, d1]


@pytest.mark.parametrize('fault', [None, 'retry', 'miss', 'local', 'reset', 'failure', 'width'])
def test_mooncake_window_excludes_probe_and_retries(tmp_path, fault):
    from tools import vllm_mooncake_probe as probe
    from tools.vllm_evalscope import inspect_mooncake

    paths = _mooncake_window(tmp_path, {'retry': 33, 'miss': 31}.get(fault, 32), fault)
    if fault is None:
        delta = inspect_mooncake(paths, draft_width=3)
        assert delta['prefill'][probe.TRANSFERS] == 32
        assert delta['speculative'][probe.ACCEPTED] == 42
        assert "engines_checked" not in delta
    else:
        with pytest.raises(ValueError):
            inspect_mooncake(paths, draft_width=5 if fault == 'width' else 3)


@pytest.mark.parametrize("fault, error", [
    (None, None),
    ("reset", "counter reset"),
    ("hidden_error", "counter reset or error"),
    ("engine_gone", "engine set changed"),
    ("unexposed", "Expected 8 decode engines, observed 7"),
    ("model_changed", "engine set changed"),
    ("wrong_id", "engine IDs"),
    ("busy_p", "no idle prefill"),
    ("busy_d", "no idle decode"),
    ("missing_waiting", "missing metric"),
    ("gauge_only", "missing metric"),
    ("missing_error", "missing metric"),
    ("missing_spec", "missing metric"),
    ("width", "draft width"),
    ("accepted", "acceptance counters"),
])
def test_mooncake_dspark_per_engine_window(tmp_path, fault, error):
    from tools import vllm_mooncake_probe as probe
    from tools.vllm_evalscope import inspect_mooncake

    paths = _dspark_window(tmp_path, fault)
    options = dict(draft_width=5, transfers_per_task=8)
    if fault == "unexposed":
        # Both windows omit the same D engine while P still reports 256 transfers.
        assert inspect_mooncake(paths, **options)["engines_checked"]["decode"] == 7
        inspect_mooncake(paths, expected_decode_engines=7, **options)
    if error:
        with pytest.raises(ValueError, match=error):
            inspect_mooncake(paths, expected_decode_engines=8, **options)
    else:
        delta = inspect_mooncake(paths, expected_decode_engines=8, expected_model="ds,flash", **options)
        with pytest.raises(ValueError, match="model_name"):
            inspect_mooncake(paths, expected_decode_engines=8, expected_model="other", **options)
        with pytest.raises(ValueError, match="Expected 7 decode engines, observed 8"):
            inspect_mooncake(paths, expected_decode_engines=7, **options)
        assert delta["engines_checked"] == {"prefill": 1, "decode": 8}
        assert delta["prefill"][probe.TRANSFERS] == 256
        assert delta["decode"][probe.EXTERNAL] == 100
        assert delta["speculative"][probe.ACCEPTED] == 6


def _dspark_window(tmp_path, fault=None, model_name="ds,flash", *, all_active=False):
    from tools import vllm_mooncake_probe as probe

    # One P engine with eight workers and eight D engines, six of them idle.
    def snapshot(side, after):
        rows = []
        for engine in range(8 if side == "d" else 1):
            if engine == 7 and (fault == "unexposed" or (after and fault == "engine_gone")):
                continue
            model = "other" if engine == 7 and after and fault == "model_changed" else model_name
            idx = 8 if fault == "wrong_id" and engine == 7 else engine
            labels = [f'model_name="{model}"', f'engine="{idx}"']
            tags = ",".join(reversed(labels) if after else labels)
            completed = 32 if side == "p" else 4 if all_active else 16 if engine < 2 else 0
            rows.append(_finished(model, idx, completed if after else 0).strip())
            busy = side == "p" and not after and fault == "busy_p"
            rows.append(f"vllm:num_requests_running{{{tags}}} {int(busy)}")
            if engine != 7 or fault != "missing_waiting":
                waiting = engine == 7 and after and fault == "busy_d"
                rows.append(f"vllm:num_requests_waiting{{{tags}}} {int(waiting)}")
            if engine == 7 and fault == "gauge_only":
                continue
            counts = dict.fromkeys(probe.TRANSFER_COUNTERS, 0)
            if side == "p":
                if after:
                    counts.update({probe.TRANSFERS: 256, probe.BYTES: 50000})
            else:
                counts.update(dict.fromkeys(probe.SPEC_COUNTERS, 0))
                if engine == 0:
                    counts[probe.EXTERNAL] = 0 if after and fault == "reset" else 40
                    counts[probe.ERRORS[0]] = 0 if after and fault == "hidden_error" else 1
                if after and engine == 1:
                    counts[probe.EXTERNAL] = 100
                    counts[probe.ERRORS[0]] = int(fault == "hidden_error")
                if after and engine < 2:
                    counts[probe.DRAFTS] = 1
                    counts[probe.DRAFT_TOKENS] = (4, 6)[engine] if fault == "width" else 5
                    counts[probe.ACCEPTED] = (6, 0)[engine] if fault == "accepted" else 3
                if engine == 7 and fault == "missing_error":
                    del counts[probe.ERRORS[1]]
                if engine == 7 and fault == "missing_spec":
                    del counts[probe.ACCEPTED]
                if after and all_active:
                    if engine != 7 or fault != "no_kv":
                        counts[probe.EXTERNAL] += 1
                    if engine != 7 or fault != "no_drafts":
                        counts[probe.DRAFTS] += 1
                        counts[probe.DRAFT_TOKENS] += 5
            for key, value in counts.items():
                source = ',source="external_kv_transfer"' if key == probe.EXTERNAL else ""
                rows.append(f"vllm:{key}{{{tags}{source}}} {value}")
        dest = tmp_path / f"{side}{after}"
        dest.write_text("\n".join(rows))
        return dest

    return [snapshot(side, after) for side in ("p", "d") for after in (False, True)]


@pytest.mark.parametrize("fault", [None, "no_kv", "no_drafts"])
def test_mooncake_engine_activity_uses_deltas(tmp_path, fault):
    from tools import vllm_mooncake_probe as probe
    from tools.vllm_evalscope import inspect_mooncake

    paths = _dspark_window(tmp_path, fault, all_active=True)
    opts = dict(expected_decode_engines=8, transfers_per_task=8, require_active_decode_engines=True)
    if fault:
        with pytest.raises(ValueError, match="decode engine 7"):
            inspect_mooncake(paths, draft_width=5, **opts)
    else:
        activity = inspect_mooncake(paths, draft_width=5, **opts)["decode_activity"]
        assert len(activity) == 8
        assert activity["0"][probe.EXTERNAL] == 1
        assert activity["7"][probe.DRAFT_TOKENS] == 5
    if fault != "no_kv":
        assert inspect_mooncake(paths, **opts)["decode_activity"]["7"] == {probe.EXTERNAL: 1}


def test_activity_cli_requires_engine_count(tmp_path, monkeypatch, capsys):
    from tools import vllm_evalscope as suite

    monkeypatch.setattr("sys.argv", ["check", str(tmp_path), "--model", "test",
                                    "--require-active-decode-engines"])
    with pytest.raises(SystemExit) as error:
        suite.main()
    assert error.value.code == 2
    assert "--require-active-decode-engines requires --expected-decode-engines" in capsys.readouterr().err


_RUST_CHAT = (
    '(RustFrontend pid=832898) INFO 12-28 00:43:20 [access_log.rs:47] HTTP response '
    'client=127.0.0.1:47288 \x1b[3mmethod\x1b[0m\x1b[2m=\x1b[0mPOST '
    'uri="/v1/chat/completions" version=HTTP/1.1 status=200 latency=2.73210537s\n'
)


@pytest.mark.parametrize("request_line", [
    'INFO: 127.0.0.1:4123 - "POST /v1/chat/completions HTTP/1.1" 200 OK\n',
    _RUST_CHAT,
])
@pytest.mark.parametrize("count,extra,passed", [
    (32, "", True), (0, "", False), (31, "", False), (34, "", False),
    (31, '"POST /v1/chat/completions HTTP/1.1" 500', False),
    (32, '"POST /v1/completions HTTP/1.1" 200', False),
    (32, '"POST /v1/responses HTTP/1.1" 200', False),
])
def test_eval_chat_window(tmp_path, monkeypatch, capsys, request_line, count, extra, passed):
    from tools.vllm_evalscope import main

    make_run(tmp_path)
    before, after = tmp_path / "before", tmp_path / "after"
    old = "Graph capturing finished in 4 secs\n" + request_line * 2
    if request_line == _RUST_CHAT:
        old, _, graphs = _frontend_logs("rust")
    else:
        graphs = ("- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n| 1 | 1 | 0 | NONE | 1 |\n"
                  "- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n"
                  "| 4 | 4 | 0 | FULL | 20 |\n| 212 | 256 | 44 | PIECEWISE | 2 |\n")
    before.write_text(old)
    if extra:
        extra = "INFO: 127.0.0.1:4123 - " + extra
    after.write_text(old + request_line * count + extra + '\n"GET /health HTTP/1.1" 200 OK\n' + graphs)
    monkeypatch.setattr("sys.argv", [
        "check", str(tmp_path), "--model", "/models/model", "--graph-logs", str(before), str(after),
        "--expected-graph-mode", "FULL_AND_PIECEWISE", "--verify-chat-window",
    ])
    if passed:
        # The fixture deliberately contains a truncated answer. A clean
        # traffic window cannot turn that into a successful accuracy check.
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 1
    else:
        with pytest.raises(ValueError, match="Unverified chat window"):
            main()
    result = json.loads(capsys.readouterr().out)
    assert result["chat_window"]["requests"] == count + bool(extra)
    assert result["chat_window"]["verdict"] == ("PASS" if passed else "FAIL")
    assert ("graphs" in result) is passed
    assert ("unverified_graphs" in result) is not passed
    if passed and request_line == _RUST_CHAT:
        assert result["graphs"]["source"] == "worker_dispatch"
    assert result["total"] == 32


@pytest.mark.parametrize("count,extra,passed", [
    (31, _RUST_CHAT.replace('completions"', 'completions/?a=1"'), True),
    (32, _RUST_CHAT.replace("POST", "GET").replace("/v1/chat/completions", "/metrics"), True),
    (31, _RUST_CHAT.replace("status=200", "status=500"), False),
    (32, _RUST_CHAT.replace("/chat/completions", "/completions"), False),
    (32, _RUST_CHAT.replace("/chat/completions", "/responses"), False),
    (31, _RUST_CHAT.replace("832898", "832899"), False),
    (31, '"POST /v1/chat/completions HTTP/1.1" 200 OK\n', False),
    (32, _RUST_CHAT.replace("status=200", "status=200 status=500"), False),
    (32, _RUST_CHAT.replace("status=200", "status=2000"), False),
    (32, _RUST_CHAT.replace("status=200 ", ""), False),
    (32, _RUST_CHAT.replace("access_log.rs", "other.rs"), False),
    (32, _RUST_CHAT.replace("RustFrontend", "Other"), False),
    (32, _RUST_CHAT.strip() + " " + _RUST_CHAT, False),
])
def test_rust_chat_window_requires_one_source(count, extra, passed):
    from tools.vllm_evalscope import _chat_window

    result = _chat_window(_RUST_CHAT * count + extra, 32)
    assert result["verdict"] == ("PASS" if passed else "FAIL")


def _finished(model, engine, count, *, tokens=None):
    labels = f'model_name="{model}",engine="{engine}"'
    prefix = "vllm:request_generation_tokens_"
    return (f'{prefix}count{{{labels}}} {count}.0\n'
            f'{prefix}sum{{{labels}}} {3 * count if tokens is None else tokens}.0\n')


def _marked_window(start, delta, before, after, *, frontend="python", round_id="a" * 32):
    def marker(phase, path):
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        url = f"/v1/models?hcu_metric={phase}.{round_id}.{digest}"
        if frontend == "rust":
            return _RUST_CHAT.replace("POST", "GET").replace("/v1/chat/completions", url)
        return f'INFO:     127.0.0.1:43122 - "GET {url} HTTP/1.1" 200 OK\n'

    start += marker("before", before)
    return start, start + delta + marker("after", after)


def _layerwise_case(root, *, fault=None, full_only=True, task_count=32, packed=False):
    """Two real log shapes, including the producer rank-zero bootstrap server."""
    from tools import vllm_mooncake_probe as probe

    samples = SpeculativeWindowTests()
    make_run(root, model=samples.model, complete=True, task_count=task_count)
    paths = []
    for tag in ("p", "d"):
        producer = tag == "p"
        count = 1 if producer else 2
        role = "kv_producer" if producer else "kv_consumer"
        rank = "PCP" if producer else "DP"
        cfg = dict(kv_connector="MooncakeConnector", kv_role=role,
                   kv_connector_extra_config=dict(device_name=tag, transfer_mode="layerwise"))
        opts = dict(model=samples.model, cudagraph_metrics=True, enable_expert_parallel=True,
                    prefill_context_parallel_size=2 if producer else 1, data_parallel_size=count,
                    speculative_config=dict(method="mtp", num_speculative_tokens=3),
                    all2all_backend="deepep_high_throughput" if producer else "deepep_low_latency",
                    kv_transfer_config=cfg)
        if packed:
            opts.update(attention_backend="FLASHMLA_SPARSE", kv_cache_dtype="fp8_ds_mla")
        start, access, graph = _frontend_logs("python")
        start = "".join(line for line in start.splitlines(keepends=True)
                        if "Graph capturing finished" not in line)
        start += f"[startup.py:96] non-default args: {opts!r}\n"
        start += f"Using DeepEP{'HT' if producer else 'LL'}All2AllManager all2all manager.\n"
        for i in range(2):
            prefix = f"(Worker_{rank}{i}_EP{i} pid={30+i}) INFO [mooncake_connector.py:2419] "
            capture = prefix.replace("mooncake_connector", "model_runner")
            if fault == "foreign_capture" and i:
                capture = capture.replace("pid=31", "pid=94")
            if fault != "missing_capture" or i:
                start += capture + "Graph capturing finished in 5 secs\n"
            start += prefix + "Initializing Mooncake Transfer Engine worker id\n"
            if fault == "mixed_protocol" and not producer and not i:
                start += prefix + "The Mooncake Transfer Engine is using tcp as its protocol.\n"
            if fault != "protocol" or producer or not i:
                start += prefix + "The Mooncake Transfer Engine is using rdma as its protocol.\n"
        if packed:
            # Core publishes its inventory once, not once for every EP rank.
            row = f"(Worker_{rank}0_EP0 pid=30) INFO [utils.py:486]   attention | "
            layer = "FLASHMLA_SPARSE [kv_cache=fp8_ds_mla] | model.layers."
            start += row + "78 | " + layer + "[0-77].self_attn\n"
            start += row + ("21 | DEEPSEEK_V32_INDEXER | "
                            "model.layers.[0-74 (21)].self_attn.indexer.k_cache\n")
            start += row + "1 | " + layer + "[78].mtp_block.self_attn\n"
        if producer:
            if fault not in ("override", "mixed_prefill"):
                start += ("(APIServer pid=42) WARNING 12-29 00:57:43 [rocm.py:1188] "
                          "Prefill context parallel (PCP) is enabled, which is incompatible with "
                          "full CUDA graphs. Overriding cudagraph_mode to PIECEWISE.\n")
            start += "INFO:     Started server process [30]\n"
            if fault == "bootstrap":
                start = start.replace("[30]", "[31]")
            if fault == "worker":
                start = start.replace("PCP1_EP1", "PCP0_EP0")
            if fault != "mixed_prefill":
                graph = graph.replace("FULL_AND_PIECEWISE", "PIECEWISE")
                graph = "".join(row for row in graph.splitlines(keepends=True) if "| FULL |" not in row)
        elif full_only:
            graph = "".join(row for row in graph.splitlines(keepends=True) if "| PIECEWISE |" not in row)
            graph = graph.replace("8 | 8", "4 | 4")
            if fault == "bad_width":
                graph = graph.replace("4 | 4", "3 | 3")
            if fault in ("bad_row", "bad_color_row"):
                graph += graph.splitlines()[-1].replace("4 | 4", "4 | 3") + "\n"
                if fault == "bad_color_row":
                    graph = graph.replace("] |", "] \x1b[37m|")
            if fault == "fallback":
                graph += graph.splitlines()[-1].replace("FULL", "NONE") + "\n"
        delta = access * (task_count - int(fault == "missing_" + tag)) + graph
        if fault == "new_worker" and not producer:
            delta += prefix.replace("pid=31", "pid=32") + "Initializing Mooncake Transfer Engine worker id\n"
        if fault == "late_protocol" and producer:
            delta += prefix + "The Mooncake Transfer Engine is using tcp as its protocol.\n"
        for step in (0, 1):
            metrics = ""
            for i in range(count):
                labels = f'model_name="{samples.model}",engine="{i}"'
                transfer = dict.fromkeys(probe.TRANSFER_COUNTERS, 0)
                metrics += _finished(samples.model, i, 5 + step * (task_count // count))
                if producer:
                    transfer.update({probe.TRANSFERS: task_count * step, probe.BYTES: 200 * step})
                    metrics += samples.scrape(i, 0, 0)
                else:
                    transfer[probe.EXTERNAL] = 0 if i and fault == "idle" else step * 42
                    values = (3, 2, 0 if fault == "position" else 1) if step else (0, 0, 0)
                    metrics += samples.positions(i, 4 * step, values)
                for key, value in transfer.items():
                    metrics += f'vllm:{key}{{{labels},source="external_kv_transfer"}} {value}\n'
            metrics_path = root / (tag + str(step))
            phase = "after" if step else "before"
            side = "prefill" if producer else "decode"
            node = ("1" if producer else "2") * 64
            header = f"# hcu_rdma {phase} {'a' * 32} {side} {tag} 1 {node} {100 * step}\n"
            metrics_path.write_bytes((header + metrics).encode())
            paths.append(str(metrics_path))
        start, end = _marked_window(start, delta, *paths[-2:])
        (root / (tag + ".start")).write_text(start)
        (root / (tag + ".end")).write_text(end)
    return [str(root), "--model", samples.model, "--layerwise-mtp", "p.start", "p.end",
            "--graph-logs", "d.start", "d.end", "--rdma-devices", "p", "d",
            "--parallel-size", "2", "--draft-width", "3", "--mooncake-metrics", *paths]


@pytest.mark.parametrize("side", ["p", "d"])
@pytest.mark.parametrize("fault", [
    None, "foreign_pid", "foreign_rank", "split", "other_backend", "other_kv", "no_draft",
    "untagged", "wrong_startup", "wrong_cli", "wrong_draft", "wrong_draft_kv", "late_inventory",
])
def test_layerwise_packed_mla_binds_both_inventories(tmp_path, monkeypatch, side, fault):
    from tools import vllm_evalscope as suite

    monkeypatch.chdir(tmp_path)
    argv = _layerwise_case(tmp_path, packed=True, full_only=False)
    args = suite.parse_args(argv + ["--require-packed-mla"])
    rank = "PCP" if side == "p" else "DP"
    for phase in ("start", "end"):
        path = tmp_path / f"{side}.{phase}"
        text = path.read_text()
        draft = next(line for line in text.splitlines() if "mtp_block" in line)
        if fault == "late_inventory" and phase == "end":
            records = text.splitlines(keepends=True)
            records.insert(-1, draft + "\n")
            text = "".join(records)
        if fault == "wrong_startup":
            text = text.replace("'kv_cache_dtype': 'fp8_ds_mla'", "'kv_cache_dtype': 'auto'")
        if fault == "wrong_cli":
            text = text.replace("'attention_backend': 'FLASHMLA_SPARSE'",
                                "'attention_backend': 'TRITON_MLA'")
        if fault == "wrong_draft":
            text = text.replace("'method': 'mtp'", "'method': 'mtp', 'attention_backend': 'FLASHMLA'")
        if fault == "wrong_draft_kv":
            text = text.replace("'method': 'mtp'", "'method': 'mtp', 'kv_cache_dtype': 'bfloat16'")
        if fault in ("foreign_pid", "foreign_rank"):
            old = f"Worker_{rank}0_EP0 pid=30) INFO [utils.py:"
            new = (old.replace("pid=30", "pid=77") if fault == "foreign_pid"
                   else old.replace("0_EP0", "1_EP1"))
            text = text.replace(old, new)
        replacement = {
            "split": draft.replace("0_EP0 pid=30", "1_EP1 pid=31"),
            "other_kv": draft.replace("fp8_ds_mla", "fp8_e4m3"),
            "other_backend": draft.replace("FLASHMLA_SPARSE", "ROCM_AITER_MLA_SPARSE"),
            "no_draft": "",
            "untagged": draft.replace(" [kv_cache=fp8_ds_mla]", ""),
        }.get(fault, draft)
        path.write_text(text.replace(draft, replacement))
    if fault:
        with pytest.raises(ValueError, match="attention|packed MLA"):
            suite.validate(args)
    else:
        report = suite.validate(args)
        assert suite.passed(args, report)
        assert report["layerwise"]["packed_mla"] == {
            name: {"target": "FLASHMLA_SPARSE", "draft": "FLASHMLA_SPARSE"}
            for name in ("prefill", "decode")
        }


@pytest.mark.parametrize("value", [
    "'attention_backend': 'flashmla_sparse'",
    "'attention_backend': 'auto'",
    "'attention_config': AttentionConfig(backend=<AttentionBackendEnum.FLASHMLA_SPARSE: "
    "'vllm.v1.attention.backends.mla.flashmla_sparse.FlashMLASparseBackend'>)",
    "'attention_config': {'backend': 'TRITON_MLA', "
    "'backend_per_kind': {'mla_attention': 'FLASHMLA_SPARSE'}}",
])
def test_layerwise_packed_mla_core_backend_selection(tmp_path, value):
    from tools.vllm_parallel_profile import check_layerwise_startup

    _layerwise_case(tmp_path, packed=True)
    log = (tmp_path / "d.start").read_text().replace("'attention_backend': 'FLASHMLA_SPARSE'", value)
    assert check_layerwise_startup(log, SpeculativeWindowTests.model, "decode", 2, 3, "d",
                                   require_packed_mla=True) == 2


def test_packed_mla_requires_layerwise_endpoints():
    from tools import vllm_evalscope as suite

    with pytest.raises(SystemExit) as exc:
        suite.parse_args(["run", "--model", "m", "--require-packed-mla"])
    assert exc.value.code == 2


@pytest.mark.parametrize("full_only", [False, True])
@pytest.mark.parametrize("task_count", [32, 64])
def test_eval_layerwise_mtp_same_window(tmp_path, monkeypatch, full_only, task_count):
    from tools import vllm_evalscope as suite

    monkeypatch.chdir(tmp_path)
    args = suite.parse_args(_layerwise_case(tmp_path, full_only=full_only, task_count=task_count)
                            + ["--task-count", str(task_count)])
    report = suite.validate(args)
    assert report["metric_round"] == "a" * 32
    for key, side, device in (("rdma_tx", "prefill", "p"), ("rdma", "decode", "d")):
        link = report["mooncake"][key]
        assert (link["side"], link["device"], link["port"]) == (side, device, 1)
        assert link["metric_round"] == report["metric_round"]
        assert link["counter_bytes"] == 400
    assert report["layerwise"]["prefill"]["graphs"]["dispatches"]["PIECEWISE"] == 2
    assert report["layerwise"]["prefill"]["chat_window"]["successful_chat"] == task_count
    assert report["chat_window"]["successful_chat"] == task_count
    assert report["layerwise"]["role_dispatch"] == "PASS"
    assert report["mooncake"]["speculative"]["accepted_by_position"] == [6, 4, 2]
    assert report["mooncake"]["speculative"]["verified_by_position"] == [8, 8, 8]
    if full_only:
        assert report["graphs"]["verdict"] == "FAIL"
        with pytest.raises(ValueError, match="no PIECEWISE"):
            suite.passed(args, report)
    else:
        assert suite.passed(args, report)


@pytest.mark.parametrize("fault", [None, "bad_width", "fallback", "worker_override"])
def test_layerwise_decode_ignores_buffered_piecewise_for_role_only(tmp_path, monkeypatch, fault):
    from tools import vllm_evalscope as suite

    monkeypatch.chdir(tmp_path)
    args = suite.parse_args(_layerwise_case(tmp_path, fault=fault))
    log = tmp_path / "d.end"
    before = "| 1 | 1 | 0 | NONE | 1 |"
    assert log.read_text().count(before) == 1
    log.write_text(log.read_text().replace(before, "| 10 | 16 | 6 | PIECEWISE | 1 |"))
    if fault == "worker_override":
        warning = ("CUDAGraphMode.FULL_AND_PIECEWISE is not supported with TestBackend "
                   "backend (support: AttentionCGSupport.NEVER); setting cudagraph_mode=NONE\n")
        for path in (tmp_path / "d.start", log):
            path.write_text(warning + path.read_text())
    report = suite.validate(args)
    graphs = report["graphs"]
    assert graphs["dispatches"]["PIECEWISE"] == 0
    assert graphs["excluded_boundary_dispatches"] == {"PIECEWISE": 1}
    assert graphs["verdict"] == "FAIL"
    if fault == "worker_override":
        assert "missing_dispatches_only" not in graphs
    assert report["layerwise"]["role_dispatch"] == ("FAIL" if fault else "PASS")
    with pytest.raises(ValueError, match="PIECEWISE dispatch only in excluded boundary table"):
        suite.passed(args, report)


@pytest.mark.parametrize("fault", ["override", "protocol", "bootstrap", "worker", "missing_p",
                                    "missing_d", "idle", "position", "bad_width", "bad_row",
                                    "fallback", "different_role", "wrong_device", "mixed_protocol",
                                    "late_protocol", "new_worker", "mixed_prefill", "bad_color_row",
                                    "foreign_capture", "missing_capture"])
def test_eval_layerwise_mtp_rejects_wrong_window(tmp_path, monkeypatch, fault):
    from tools import vllm_evalscope as suite

    monkeypatch.chdir(tmp_path)
    argv = _layerwise_case(tmp_path, fault=fault)
    if fault == "different_role":
        argv[argv.index("p.start")] = "d.start"
    if fault == "wrong_device":
        argv[argv.index("--rdma-devices") + 1] = "other"
    args = suite.parse_args(argv)
    try:
        result = suite.validate(args)
    except ValueError:
        return
    assert result.get("layerwise", {}).get("role_dispatch") != "PASS"
    with pytest.raises(ValueError):
        suite.passed(args, result)


@pytest.mark.parametrize("file,old,new", [
    ("p1", "37.0", "38.0"), ("d0", "5.0", "6.0"), ("d1", "63.0", "62.0"),
    ("d1", "63.0", "63.5"), ("d1", "21.0", "0.0"),
])
def test_layerwise_rejects_mixed_metric_windows(tmp_path, monkeypatch, file, old, new):
    from tools import vllm_evalscope as single

    monkeypatch.chdir(tmp_path)
    args = single.parse_args(_layerwise_case(tmp_path, full_only=False))
    path = tmp_path / file
    text = path.read_text()
    assert f"}} {old}\n" in text
    original = hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_text(text.replace(f"}} {old}\n", f"}} {new}\n", 1))
    # Preserve valid capture markers to exercise the counter checks themselves.
    changed = hashlib.sha256(path.read_bytes()).hexdigest()
    for log in (args.layerwise_mtp if file.startswith("p") else args.graph_logs):
        log.write_text(log.read_text().replace(original, changed))
    with pytest.raises(ValueError, match="request|output|counter"):
        single.validate(args)


@pytest.mark.parametrize("fault", ["p", "d", "round"])
def test_layerwise_binds_both_metric_pairs_to_one_round(tmp_path, monkeypatch, fault):
    from tools import vllm_evalscope as suite

    monkeypatch.chdir(tmp_path)
    args = suite.parse_args(_layerwise_case(tmp_path, full_only=False))
    if fault == "round":
        # Both endpoints have valid receipts, but from different evaluations.
        for path in args.layerwise_mtp:
            path.write_text(path.read_text().replace("a" * 32, "b" * 32))
    else:
        # Swap an entire pair. Both scrapes still agree on the new origin,
        # and request counts, token totals and draft distributions are unchanged.
        for path in (Path(fault + "0"), Path(fault + "1")):
            path.write_bytes(b"process_start_time_seconds 42.0\n" + path.read_bytes())
    with pytest.raises(ValueError, match="metric rounds differ" if fault == "round" else None):
        suite.validate(args)


@pytest.mark.parametrize("fault", [None, "created", "buckets", "missing"])
def test_mtp_scrapes_with_equal_totals_still_check_source_and_distribution(tmp_path, fault):
    from tools import vllm_evalscope as single

    samples = SpeculativeWindowTests()
    labels = f'model_name="{samples.model}",engine="0"'
    make_run(tmp_path, model=samples.model, complete=True)
    for i, name in enumerate(("before", "after")):
        stamp = 100 + int(bool(i) and fault == "created")
        text = samples.positions(0, 4 * i, (3 * i, 2 * i, i)) + _finished(samples.model, 0, 32 * i)
        text += f'vllm:request_generation_tokens_created{{{labels}}} {stamp}.0\n'
        if not (i and fault == "missing"):
            # A pair of outputs with lengths 2 and 4 has the same total as 3 and 3.
            text += f'vllm:request_generation_tokens_bucket{{{labels},le="2.0"}} {int(i and fault == "buckets")}\n'
        text += f'vllm:request_generation_tokens_bucket{{{labels},le="+Inf"}} {32 * i}\n'
        (tmp_path / name).write_text(text)
    args = single.parse_args([str(tmp_path), "--model", samples.model, "--draft-width", "3",
                              "--speculative-metrics", str(tmp_path / "before"), str(tmp_path / "after")])
    if fault:
        with pytest.raises(ValueError, match="origin|bucket"):
            single.validate(args)
    else:
        assert single.passed(args, single.validate(args))


@pytest.mark.parametrize("fault", [
    None, "unmarked", "swapped", "other_graph", "other_api", "no_posts", "unknown_worker",
    "buffered_piecewise", "buffered_full", "only_boundary", "malformed_boundary",
])
def test_graphs_and_metrics_use_one_capture_even_without_layout(tmp_path, monkeypatch, fault):
    from tools import vllm_evalscope as suite

    samples = SpeculativeWindowTests()
    make_run(tmp_path, model=samples.model, complete=True)
    before, after = tmp_path / "before", tmp_path / "after"
    for phase, path in enumerate((before, after)):
        path.write_text(samples.scrape(drafts=4 * phase, accepted=3 * phase)
                        + _finished(samples.model, 0, 32 * phase))
    frontend = "rust" if fault == "unknown_worker" else "python"
    start, access, rows = _frontend_logs(frontend)
    if fault == "other_graph":
        rows = rows.replace("APIServer pid=42", "APIServer pid=93")
    if fault == "unknown_worker":
        rows = rows.replace("pid=63", "pid=98")
    delta = access * (0 if fault == "no_posts" else 32) + rows
    buffered = fault in ("buffered_piecewise", "buffered_full", "only_boundary", "malformed_boundary")
    if buffered:
        full = "| 4 | 4 | 0 | FULL | 32 |"
        piecewise = "| 10 | 16 | 6 | PIECEWISE | 1 |"
        # A Python stats flush can follow the marker before any measured request.
        prior, current = {
            "buffered_piecewise": (_python_graph_table(piecewise), _python_graph_table(full)),
            "buffered_full": (_python_graph_table(full), _python_graph_table(piecewise)),
            "only_boundary": (_python_graph_table(full, piecewise), ""),
            "malformed_boundary": (_python_graph_table("| 4 | 4 | 1 | FULL | 1 |"), rows),
        }[fault]
        delta = prior + access * 32 + current
    if fault == "unmarked":
        end = start + delta
    else:
        start, end = _marked_window(start, delta, before, after, frontend=frontend)
    if fault == "other_api":
        start, end = (text.replace("INFO:     127.", "(APIServer pid=99) INFO:     127.")
                      for text in (start, end))
    logs = tmp_path / "start", tmp_path / "end"
    for path, text in zip(logs, (start, end)):
        path.write_text(text)
    args = suite.parse_args([str(tmp_path), "--model", samples.model, "--draft-width", "3",
                             "--speculative-metrics", str(before), str(after),
                             "--graph-logs", *map(str, logs), "--expected-graph-mode", "FULL_AND_PIECEWISE"])
    if fault == "swapped":
        for path in (before, after):
            path.write_bytes(b"process_start_time_seconds 42.0\n" + path.read_bytes())
    if buffered:
        report = suite.validate(args)
        assert report["chat_window"]["verdict"] == "PASS"
        assert report["speculative"]["draft_width"] == 3
        with pytest.raises(ValueError, match="Unexpected graph dispatches"):
            suite.passed(args, report)
        return
    if fault:
        with pytest.raises(ValueError):
            suite.passed(args, suite.validate(args))
        return

    # Replacing the source file immediately after its first read must not
    # change the bytes used for calculation after verifying the markers.
    read = Path.read_bytes

    def replace_on_read(path):
        data = read(path)
        if path in (before, after):
            path.write_bytes(b"")
        return data

    monkeypatch.setattr(Path, "read_bytes", replace_on_read)
    report = suite.validate(args)
    assert report["metric_round"] == "a" * 32
    assert report["graphs"]["excluded_boundary_dispatches"] == {"NONE": 1}
    assert suite.passed(args, report)


@pytest.mark.parametrize("side,exit_code", [("prefill", 0), ("decode", 1)])
@pytest.mark.parametrize("task_count", [32, 64])
def test_layerwise_local_logs_keep_strict_graph_result(tmp_path, monkeypatch, capsys, side, exit_code, task_count):
    from tools.vllm_parallel_profile import main

    monkeypatch.chdir(tmp_path)
    _layerwise_case(tmp_path, task_count=task_count)
    tag = side[0]
    startup = ["--server-log", tag + ".end", "--model", SpeculativeWindowTests.model,
               "--side", side, "--rdma-device", tag, "--size", "2", "--width", "3"]
    assert main(startup) == 0
    assert json.loads(capsys.readouterr().out)["startup"] == "PASS"
    flags = [] if task_count == 32 else ["--task-count", str(task_count)]
    assert main([*startup, "--before-log", tag + ".start", *flags]) == exit_code
    data = capsys.readouterr().out
    assert "127.0.0.1" not in data and SpeculativeWindowTests.model not in data
    report = json.loads(data)
    assert report["chat_window"]["successful_chat"] == task_count
    assert report["role_dispatch"] == "PASS"
    assert report["graphs"]["verdict"] == ("FAIL" if exit_code else "PASS")


@pytest.mark.parametrize("flag,n", [("--draft-width", 1), ("--parallel-size", 1), ("--graph-logs", 2),
                                   ("--rdma-devices", 2), ("--mooncake-metrics", 4)])
def test_layerwise_mtp_requires_paired_evidence(tmp_path, flag, n):
    from tools.vllm_evalscope import parse_args

    argv = _layerwise_case(tmp_path)
    index = argv.index(flag)
    del argv[index:index + 1 + n]
    with pytest.raises(SystemExit) as error:
        parse_args(argv)
    assert error.value.code == 2


@pytest.mark.parametrize("option", ["--rdma-rx-counters", "--rdma-tx-counters"])
def test_layerwise_rejects_detached_rdma_files(tmp_path, option):
    from tools.vllm_evalscope import parse_args

    with pytest.raises(SystemExit):
        parse_args(_layerwise_case(tmp_path) + [option, "unrelated.before", "unrelated.after"])


@pytest.mark.parametrize("fault", [
    "missing", "duplicate", "phase", "round", "device", "role", "port", "same_node",
    "reboot", "reset", "insufficient", "overflow", "changed_after_capture",
])
def test_layerwise_rejects_unbound_rdma(tmp_path, monkeypatch, fault):
    from tools import vllm_evalscope as suite

    monkeypatch.chdir(tmp_path)
    args = suite.parse_args(_layerwise_case(tmp_path, full_only=False))
    for step, path in enumerate(args.mooncake_metrics[2:]):
        old = path.read_bytes()
        line, payload = old.split(b"\n", 1)
        header = line.decode().split()
        if fault == "role":
            header[4] = "prefill"
        elif fault == "device":
            header[5] = "other"
        elif fault == "same_node":
            header[7] = "1" * 64
        elif step:
            if fault == "phase":
                header[2] = "before"
            elif fault == "round":
                header[3] = "b" * 32
            elif fault == "port":
                header[6] = "2"
            elif fault == "reboot":
                header[7] = "3" * 64
            elif fault == "insufficient":
                header[8] = "49"  # 196 bytes cannot cover a 200-byte transfer
            elif fault == "overflow":
                header[8] = str(2**64)
            elif fault == "changed_after_capture":
                header[8] = "101"
        elif fault == "reset":
            header[8] = "101"
        count = {"missing": 0, "duplicate": 2}.get(fault, 1)
        new = (" ".join(header).encode() + b"\n") * count + payload
        path.write_bytes(new)
        # Keep marker digests valid except when testing post-capture tampering.
        if fault != "changed_after_capture":
            for log in args.graph_logs:
                log.write_text(log.read_text().replace(hashlib.sha256(old).hexdigest(),
                                                        hashlib.sha256(new).hexdigest()))
    with pytest.raises(ValueError, match="RDMA|metric marker"):
        suite.validate(args)


def _python_graph_table(*rows):
    prefix = "(APIServer pid=42) INFO 12-27 23:48:52 [cuda_graph.py:122] "
    return "".join(prefix + line + "\n" for line in (
        "- Mode: FULL_AND_PIECEWISE", "**CUDAGraph Stats:**", *rows))


def _frontend_logs(frontend, *, dp=1, topology=True):
    parent = "(MainProcess pid=42) INFO 12-28 01:30:13 "
    worker = "(Worker_TP0_EP0 pid=63) INFO 12-28 01:31:50 "
    selection = parent + f"[frontend_selection.py:266] Frontend selection: frontend={frontend} mode=forced\n"
    capture = worker + "[model_runner.py:1295] Graph capturing finished in 5 secs\n"
    if frontend == "rust":
        launch = parent + "[utils.py:492] Launching Rust frontend: /tmp/vllm-rs frontend --listen-fd 20\n"
        startup = selection + launch + capture + _RUST_CHAT
        header = (worker + "[vllm_graph_worker.py:46] HCU worker dispatch dp=0 rank=0 "
                  "- Mode: FULL_AND_PIECEWISE **CUDAGraph Stats:** ")
        graph = header + "| 8 | 8 | 0 | FULL | 1 |\n" + header + "| 10 | 16 | 6 | PIECEWISE | 1 |\n"
        if topology:
            args = dict(tensor_parallel_size=2, enable_expert_parallel=True, data_parallel_size=dp)
            engine = "EngineCore_DP0" if dp > 1 else "EngineCore"
            startup = (f"[startup.py:96] non-default args: {args!r}\n"
                       f"({engine} pid=60) INFO 12-28 01:30:48 [core.py:162] Initializing a V1 LLM engine "
                       f"(v0.36.0) with config: model='m', tensor_parallel_size=2, pipeline_parallel_size=1, "
                       f"data_parallel_size={dp}, decode_context_parallel_size=1, dcp_comm_backend=ag_rs\n"
                       + startup)
            if dp > 1:
                startup = startup.replace("Worker_TP0", "Worker_DP0_TP0")
                graph = graph.replace("Worker_TP0", "Worker_DP0_TP0")
                for index in range(1, dp):
                    startup += f"(Worker_DP{index}_TP0_EP{2*index} pid={97+index}) INFO loading model\n"
        return startup, _RUST_CHAT, graph
    startup = selection + capture + "INFO:     Started server process [42]\n"
    access = 'INFO:     127.0.0.1:59204 - "POST /v1/chat/completions HTTP/1.1" 200 OK\n'
    graph = (_python_graph_table("| 1 | 1 | 0 | NONE | 1 |")
             + _python_graph_table("| 8 | 8 | 0 | FULL | 20 |", "| 10 | 16 | 6 | PIECEWISE | 2 |"))
    return startup, access, graph


def _debug_paths(log):
    for path in ("entrypoints/common/startup.py", "entrypoints/launchers/frontend_selection.py",
                 "v1/utils.py", "v1/worker/gpu/model_runner.py", "v1/engine/core.py",
                 "distributed/parallel_state.py", "compilation/cuda_graph.py",
                 "src/server/src/middleware/access_log.rs"):
        log = log.replace(f"[{path.split('/')[-1]}:", f"\x1b[2m[{path}:\x1b[0m")
    return log


def _rust_debug_request(method, uri):
    prefix = ("(RustFrontend pid=832898) \x1b[34mDEBUG\x1b[0m 12-31 15:29:15 "
              "[/root/.cargo/registry/src/rsproxy.cn-e3de039b2554c837/tower-http-0.6.8/src/trace/")
    span = f"request{{method={method} uri={uri} version=HTTP/1.1}}: "
    latency = 0 if method == "GET" else 3568
    trace = (prefix + "on_request.rs:80] " + span + "started processing request\n"
             + prefix + "on_response.rs:114] " + span
             + f"finished processing request latency={latency} ms status=200\n")
    info = _debug_paths(_RUST_CHAT.replace("POST", method).replace("/v1/chat/completions", uri))
    return trace, info


@pytest.mark.parametrize("phase,options", [
    ("before", ["--model", "m"]),
    ("before", ["--draft-width", "3"]),
    ("before", ["--expected-decode-engines", "1"]),
    ("before", ["--model", " ", "--draft-width", "3"]),
    ("before", ["--model", "m", "--draft-width", "0"]),
    ("before", ["--model", "m", "--draft-width", "3", "--expected-decode-engines", "-1"]),
    ("before", ["--model", "m", "--draft-width", "3", "--rdma-side", "prefill", "--rdma-device", "hca"]),
    ("after", ["--model", "m", "--draft-width", "3"]),
])
def test_draft_preflight_options_fail_before_sampling(tmp_path, phase, options):
    from tools import vllm_metric_window as metrics

    with patch.object(metrics, "snapshot") as sample, pytest.raises(SystemExit) as error:
        metrics.main([phase, "--server-log", "unused", "--out", str(tmp_path), *options])
    assert error.value.code == 2
    sample.assert_not_called()


def test_decode_before_rejects_cold_engine_without_publishing_window(tmp_path, monkeypatch, capsys):
    import runpy
    from tools import vllm_metric_window as metrics

    # Exercise script mode, where -ISB excludes both the project and tools from sys.path.
    main = runpy.run_path(metrics.__file__)["main"]
    samples = SpeculativeWindowTests()
    zero = samples.positions(engine=1, drafts=0, accepted=(0, 0, 0))
    cold = "".join(line for line in zero.splitlines(keepends=True) if "_per_pos_total" not in line)
    flags = ["before", "--server-log", "unused", "--out", str(tmp_path),
             "--rdma-side", "decode", "--rdma-device", "hca", "--model", samples.model,
             "--draft-width", "3", "--expected-decode-engines", "2"]

    def capture(base, log, phase, run, *, rdma):
        assert rdma == ("decode", "hca", 1)
        header = f"# hcu_rdma before {run} decode hca 1 {'f' * 64} 7\n"
        data = (header + samples.positions() + next(scrapes)).encode()
        target = f"/v1/models?hcu_metric=before.{run}.{hashlib.sha256(data).hexdigest()}"
        return data, "".join(_rust_debug_request("GET", target))

    scrapes = iter([cold, zero])
    monkeypatch.setitem(main.__globals__, "snapshot", capture)
    with pytest.raises(SystemExit) as error:
        main(flags)
    assert error.value.code == 2
    assert "warm up" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    main(flags)
    data = (tmp_path / "eval.before").read_bytes()
    assert data.endswith(zero.encode())
    assert hashlib.sha256(data).hexdigest() in (tmp_path / "evalgraph.before").read_text()
    assert (tmp_path / "eval.endpoint").read_text() == "http://127.0.0.1:8000"


@pytest.mark.parametrize("preflight", [False, True])
def test_rust_debug_capture_and_evaluate_32_chats(tmp_path, monkeypatch, preflight):
    from io import BytesIO
    from urllib.response import addinfourl

    from tools import vllm_evalscope as suite, vllm_metric_window as metrics

    samples = SpeculativeWindowTests()
    make_run(tmp_path, model=samples.model, complete=True)
    startup, _, rows = _frontend_logs("rust", topology=False)
    log = tmp_path / "server.log"
    log.write_text(_debug_paths(_tp_ep_startup(samples.model, "tp-ep", tp=4) + startup))
    scrapes = iter(samples.positions(drafts=1 + 7 * i, accepted=(3 * i, 2 * i, i))
                   + _finished(samples.model, 0, 1 + 32 * i) for i in range(2))

    def fetch(url, timeout):
        path = url.removeprefix("http://127.0.0.1:8000")
        if path == "/metrics":
            data = next(scrapes).encode()
        else:
            trace, info = _rust_debug_request("GET", path)
            log.write_text(log.read_text() + trace + info + "later message\n")
            data = b"{}"
        return addinfourl(BytesIO(data), {}, url, 200)

    monkeypatch.setattr(metrics.urllib.request, "build_opener", lambda *_: Mock(open=fetch))
    flags = ["--server-log", str(log), "--out", str(tmp_path)]
    draft = ["--model", samples.model, "--draft-width", "3"] if preflight else []
    metrics.main(["before", *flags, *draft])
    log.write_text(log.read_text() + "".join(_rust_debug_request("POST", "/v1/chat/completions")) * 32 + rows)
    metrics.main(["after", *flags])
    before, after = tmp_path / "evalgraph.before", tmp_path / "evalgraph.after"
    assert before.read_text().endswith("latency=2.73210537s\n")
    assert after.read_text().endswith("latency=2.73210537s\n")
    args = suite.parse_args([
        str(tmp_path), "--model", samples.model, "--graph-logs", str(before), str(after),
        "--expected-graph-mode", "FULL_AND_PIECEWISE", "--verify-chat-window", "--expected-frontend", "rust",
        "--speculative-metrics", str(tmp_path / "eval.before"), str(tmp_path / "eval.after"),
        "--draft-width", "3", "--require-all-draft-positions",
    ])
    report = suite.validate(args)
    assert suite.passed(args, report)
    assert report["chat_window"]["requests"] == 32
    assert report["graphs"]["source"] == "worker_dispatch"


@pytest.mark.parametrize("module", ["runtime.rs", "src/server/src/runtime.rs"])
def test_first_rust_request_can_initialize_workers(module):
    from tools.vllm_evalscope import _chat_window

    notice = (f"(RustFrontend pid=832898) INFO 12-31 15:45:59 [{module}:48] "
              "request{method=POST uri=/v1/chat/completions version=HTTP/1.1}: "
              "capping request runtime worker threads, set VLLM_RS_REQUEST_WORKER_THREADS "
              "to override available_parallelism=176 capped_worker_threads=32\n")
    chats = _RUST_CHAT * 32
    assert _chat_window(notice + chats, 32)["verdict"] == "PASS"
    assert _chat_window(notice + _RUST_CHAT * 31, 32)["verdict"] == "FAIL"
    for invalid in (notice.replace("832898", "832899"), notice.replace(module, "other.rs"),
                    notice.rstrip() + " status=500\n", notice.rstrip() + " " + _RUST_CHAT):
        assert _chat_window(invalid + chats, 32)["verdict"] == "FAIL"


def test_debug_span_cannot_replace_access_or_hide_bad_source():
    from tools.vllm_evalscope import _chat_window
    from tools.vllm_metric_window import _begin

    traces, chat = _rust_debug_request("POST", "/v1/chat/completions")
    uri = f"/v1/models?hcu_metric=before.{'a' * 32}.{hashlib.sha256(b'').hexdigest()}"
    markers, info = _rust_debug_request("GET", uri)
    assert _chat_window(traces * 32, 32)["verdict"] == "FAIL"
    for invalid in (markers, info + markers):
        with pytest.raises(ValueError, match="missing before"):
            _begin(invalid, b"")
    for old, new in (("src/server/", "src/other/"), ("RustFrontend", "Worker"),
                     ("status=200", "status=bad")):
        assert _chat_window(chat * 32 + chat.replace(old, new), 32)["verdict"] == "FAIL"
        with pytest.raises(ValueError, match="malformed metric"):
            _begin(markers + info.replace(old, new), b"")


def test_python_debug_table_requires_core_source():
    from tools.vllm_evalscope import _chat_window, _check_frontend

    startup, chat, rows = _frontend_logs("python")
    delta = chat * 32 + _debug_paths(rows)
    window = _chat_window(delta, 32, check_source=True)
    _check_frontend("python", _debug_paths(startup), delta, window, {})
    with pytest.raises(ValueError, match="graph table"):
        _check_frontend("python", _debug_paths(startup), delta.replace("compilation/", "other/"), window, {})


def _tp_ep_startup(model, layout, tp=2, *, aliases=None, spec=None):
    options = dict(model=model, tensor_parallel_size=tp, enable_expert_parallel=True, cudagraph_metrics=True)
    options.update(spec or dict(speculative_config=dict(method="mtp", num_speculative_tokens=3)))
    if aliases is not None:
        options["served_model_name"] = aliases
    served = aliases[0] if isinstance(aliases, list) and aliases else aliases or model
    if layout == "pp":
        options["pipeline_parallel_size"] = 2
    elif layout == "dcp":
        options["decode_context_parallel_size"] = 2
    pp = options.get("pipeline_parallel_size", 1)
    dcp = options.get("decode_context_parallel_size", 1)
    log = (f"[startup.py:96] non-default args: {options!r}\n"
           "(EngineCore pid=60) INFO 12-27 18:11:19 [core.py:162] Initializing a V1 LLM engine "
           f"(v0.36.0) with config: model={model!r}, speculative_config=SpeculativeConfig(method='mtp', "
           f"model={model!r}, num_spec_tokens=3), tensor_parallel_size={tp}, pipeline_parallel_size={pp}, "
           f"data_parallel_size=1, decode_context_parallel_size={dcp}, dcp_comm_backend=ag_rs, "
           f"enforce_eager=False, served_model_name={served}, enable_prefix_caching=True\n"
           "(Worker pid=63) INFO 12-27 18:12:01 [parallel_state.py:2510] "
           f"rank 0 in world size {tp * pp} is assigned as DP rank 0, PP rank 0, PCP rank 0, "
           "TP rank 0, ETP rank 0, EP rank 0, EPLB rank N/A\n")
    if layout == "tp-ep":
        names = [f"TP{i}_EP{i}" for i in range(tp)]
    elif layout == "pp":
        names = ["PP0_TP0_EP0", "PP0_TP1_EP1", "PP1_TP0_EP0", "PP1_TP1_EP1"]
    else:
        names = ["TP0_DCP0_EP0", "TP1_DCP1_EP1", "TP2_DCP0_EP2", "TP3_DCP1_EP3"][:tp]
    return log + "".join(f"(Worker_{name} pid={i}) INFO Loading model\n" for i, name in enumerate(names, 63))


@pytest.mark.parametrize("layout,old,new", [
    ("tp-ep", "'enable_expert_parallel': True", "'enable_expert_parallel': False"),
    ("tp-ep", "'tensor_parallel_size': 2", "'tensor_parallel_size': 4"),
    ("tp-ep", "'model': 'm'", "'model': 'm', 'data_parallel_size': 2"),
    ("tp-ep", "'model': 'm'", "'model': 'm', 'pipeline_parallel_size': 2"),
    ("tp-ep", "'model': 'm'", "'model': 'm', 'prefill_context_parallel_size': 2"),
    ("tp-ep", "'model': 'm'", "'model': 'm', 'decode_context_parallel_size': 2"),
    ("tp-ep", "EP rank 0", "EP rank N/A"),
    ("tp-ep", "Worker_TP1_EP1", "Worker_TP1_EP0"),
    ("tp-ep", "Worker_TP1_EP1", "Worker"),
    ("tp-ep", "pid=64", "pid=63"),
    ("tp-ep", "world size 2", "world size 4"),
    ("tp-ep", "num_spec_tokens=3", "num_spec_tokens=1"),
    ("pp", "'pipeline_parallel_size': 2", "'pipeline_parallel_size': 3"),
    ("pp", "'tensor_parallel_size': 2", "'tensor_parallel_size': 4"),
    ("pp", "'enable_expert_parallel': True", "'enable_expert_parallel': False"),
    ("pp", "'cudagraph_metrics': True", "'cudagraph_metrics': True, 'kv_transfer_config': {'x': 1}"),
    ("pp", "num_spec_tokens=3", "num_spec_tokens=1"),
    ("pp", "world size 4", "world size 8"),
    ("pp", "Worker pid=63", "Worker pid=64"),
    ("pp", "PP1_TP1_EP1", "PP1_TP1_EP3"),
    ("pp", "pid=66", "pid=65"),
    ("pp", "Worker_PP1_TP0_EP0", "Worker"),
    ("pp", "pipeline_parallel_size=2", "pipeline_parallel_size=1"),
    ("pp", "enforce_eager=False", "enforce_eager=True"),
    ("pp", "enforce_eager=False, ", ""),
    ("pp", "enforce_eager=False", "enforce_eager=False, enforce_eager=True"),
    ("pp", "served_model_name=m", "served_model_name=another"),
    ("pp", "config: model='m'", "config: model='other'"),
    ("dcp", "'model': 'm'", "'model': 'm', 'model_tag': 'another'"),
    ("dcp", "'method': 'mtp'", "'method': 'mtp', 'num-speculative-tokens': 3"),
    ("dcp", "'speculative_config':", "'spec_method': 'mtp', 'speculative_config':"),
    ("pp", "'speculative_config':", "'spec_tokens': 4, 'speculative_config':"),
    ("pp", "'speculative_config':", "'spec_model': 'another', 'speculative_config':"),
    ("dcp", "'speculative_config': {", "'spec_model': 'm', 'speculative_config': {'model': 'm', "),
    ("dcp", "'decode_context_parallel_size': 2", "'decode_context_parallel_size': 1"),
    ("dcp", "decode_context_parallel_size=2", "decode_context_parallel_size=1"),
    ("dcp", "dcp_comm_backend=ag_rs", "dcp_comm_backend=unknown"),
    ("dcp", "TP1_DCP1_EP1", "TP1_DCP0_EP1"),
    ("dcp", "world size 2", "world size 4"),
    ("dcp", "'cudagraph_metrics': True", "'cudagraph_metrics': True, 'dcp_comm_backend': 'a2a'"),
])
def test_tp_ep_layout_binds_core_groups(layout, old, new):
    from tools.vllm_parallel_profile import check_tp_ep_layout

    log = _tp_ep_startup("m", layout)
    assert old in log
    bad = log.replace(old, new)
    with pytest.raises(ValueError):
        check_tp_ep_layout(bad, bad, "m", layout, 2, None if layout == "tp-ep" else 2, 3)


@pytest.mark.parametrize("layout", ["tp-ep", "pp", "dcp"])
@pytest.mark.parametrize("old,new", [
    ("num_spec_tokens=3", "num_spec_tokens=1, note=Other(num_spec_tokens=3)"),
    ("num_spec_tokens=3", "num_spec_tokens=1, num_spec_tokens=3"),
    ("method='mtp', model='m'", "method='mtp', model='m', method='ngram'"),
    ("method='mtp', model='m'", "method='mtp', model='m', model='other'"),
    ("method='mtp', model='m'", "method='mtp', model=None"),
    ("method='mtp', model='m'", "method='mtp', model=lookup()"),
    ("enforce_eager=False", "speculative_config=None, enforce_eager=False"),
    ("tensor_parallel_size=2", "tensor_parallel_size=4, tensor_parallel_size=2"),
    ("dcp_comm_backend=ag_rs", "dcp_comm_backend=ag_rs, dcp_comm_backend=a2a"),
    ("served_model_name=m", "note='x, served_model_name=m, y'"),
])
def test_mtp_layout_rejects_shadowed_engine_fields(layout, old, new):
    from tools.vllm_parallel_profile import check_tp_ep_layout

    log = _tp_ep_startup("m", layout)
    assert log.count(old) == 1
    bad = log.replace(old, new)
    with pytest.raises(ValueError):
        check_tp_ep_layout(bad, bad, "m", layout, 2, None if layout == "tp-ep" else 2, 3)


def test_mtp_layout_binds_explicit_draft_and_ignores_nested_controls():
    from tools.vllm_parallel_profile import check_tp_ep_layout

    log = _tp_ep_startup("m", "tp-ep", spec=dict(spec_method="mtp", spec_tokens=3, spec_model="draft"))
    log = log.replace("model='m', num_spec_tokens=3", "model='draft', num_spec_tokens=3")
    log = log.replace("enforce_eager=False", "extra=Other(num_spec_tokens=1), enforce_eager=False")
    assert check_tp_ep_layout(log, log, "m", "tp-ep", 2, None, 3)["world_size"] == 2
    bad = log.replace("model='draft'", "model='m'")
    with pytest.raises(ValueError):
        check_tp_ep_layout(bad, bad, "m", "tp-ep", 2, None, 3)


def test_tp_ep_layout_is_not_pure_tp_and_rejects_new_processes():
    from tools.vllm_parallel_profile import check_layout, check_tp_ep_layout

    log = _tp_ep_startup("m", "tp-ep", tp=4)
    evidence = check_tp_ep_layout(log, log, "m", "tp-ep", 4, None, 3)
    assert evidence["world_size"] == 4
    assert check_tp_ep_layout(_debug_paths(log), _debug_paths(log), "m", "tp-ep", 4, None, 3) == evidence
    with pytest.raises(ValueError, match="expert parallel"):
        check_layout(log, "m", "tp", 4, 3)
    for change in ("(Worker_TP3_EP3 pid=92) INFO decode\n", "(Worker_TP4_EP4 pid=67) INFO decode\n",
                   "Using AgRsAll2AllManager all2all manager.\n"):
        with pytest.raises(ValueError):
            check_tp_ep_layout(log, log + change, "m", "tp-ep", 4, None, 3)


@pytest.mark.parametrize("buffer,mirror,budget", [(None, True, 24.0), (4096, False, None)])
def test_tp_ep_hisparse_startup(buffer, mirror, budget):
    from tools.vllm_parallel_profile import _startup, check_tp_ep_layout

    options = (f"AttentionConfig(backend=None, backend_per_kind={{}}, hisparse_config=HiSparseConfig("
               f"device_buffer_size={buffer}, eager_host_mirror={mirror}, auto_total_host_mem_gib={budget}), "
               "use_non_causal=False)")
    log = _tp_ep_startup("m", "tp-ep").replace("'model': 'm'", f"'model': 'm', 'attention_config': {options}")
    assert _startup(log)["attention_config"]["hisparse_config"] == {
        "device_buffer_size": buffer, "eager_host_mirror": mirror, "auto_total_host_mem_gib": budget,
    }
    assert _startup(log, fields={"model"}) == {"model": "m"}
    assert check_tp_ep_layout(log, log, "m", "tp-ep", 2, None, 3)["world_size"] == 2
    wrong = log.replace("Worker_TP1_EP1", "Worker_TP1_EP0")
    with pytest.raises(ValueError, match="worker ranks"):
        check_tp_ep_layout(wrong, wrong, "m", "tp-ep", 2, None, 3)


@pytest.mark.parametrize("old,new", [
    ("HiSparseConfig(", "other.HiSparseConfig("), ("HiSparseConfig(", "OtherConfig("),
    ("HiSparseConfig(", "HiSparseConfig(1, "), ("HiSparseConfig(", "HiSparseConfig(**{}, "),
    ("device_buffer_size=None", "unknown=True"), ("device_buffer_size=None, ", ""),
    ("device_buffer_size=None", "device_buffer_size=1, device_buffer_size=None"),
    ("device_buffer_size=None", "device_buffer_size=0"), ("device_buffer_size=None", "device_buffer_size=True"),
    ("eager_host_mirror=True", "eager_host_mirror=1"), ("24.0", "lookup()"),
    ("24.0", "0.0"), ("24.0", "True"), ("24.0", "1e999"), ("24.0", "'24.0'"),
    ("hisparse_config=", "use_non_causal="),
])
def test_hisparse_startup_rejects_malformed_options(old, new):
    from tools.vllm_parallel_profile import _startup

    log = ("[startup.py:96] non-default args: {'model': 'm', 'attention_config': AttentionConfig("
           "hisparse_config=HiSparseConfig(device_buffer_size=None, eager_host_mirror=True, "
           "auto_total_host_mem_gib=24.0))}\n")
    for fields in (None, {"model"}):
        with pytest.raises(ValueError, match="invalid vLLM startup arguments"):
            _startup(log.replace(old, new), fields=fields)


@pytest.mark.parametrize("aliases", ["ci-m", ["ci-m", "secondary"], "", [], None])
@pytest.mark.parametrize("spec", [
    dict(spec_method="mtp", spec_tokens=3),
    dict(spec_method="mtp", spec_tokens=3, spec_model="/model/m"),
    dict(spec_method="mtp", speculative_config={"num-speculative-tokens": 3}),
    dict(spec_tokens=3, speculative_config={"method": "mtp"}),
])
def test_tp_ep_layout_accepts_official_shorthand_and_binds_first_name(aliases, spec):
    from tools.vllm_parallel_profile import check_tp_ep_layout

    log = _tp_ep_startup("/model/m", "pp", aliases=aliases, spec=spec)
    served = "ci-m" if aliases else "/model/m"
    result = check_tp_ep_layout(log, log, served, "pp", 2, 2, 3)
    assert result["served_model_name"] == served
    assert result["model_path"] == "/model/m"
    with pytest.raises(ValueError):
        check_tp_ep_layout(log, log, "secondary", "pp", 2, 2, 3)


def test_dcp_reuses_tp_ranks_and_rejects_changed_workers():
    from tools.vllm_parallel_profile import check_tp_ep_layout

    log = _tp_ep_startup("m", "dcp", tp=4).replace("dcp_comm_backend=ag_rs", "dcp_comm_backend=a2a")
    more = "(Worker_TP2_DCP0_EP2 pid=65) INFO decode\n"
    result = check_tp_ep_layout(log, log + more, "m", "dcp", 2, 4, 3)
    assert result["world_size"] == 4 and result["dcp_comm_backend"] == "a2a"
    for change in (more.replace("pid=65", "pid=92"), more.replace("DCP0", "DCP1"),
                   "(EngineCore pid=96) INFO restart\n", "Using DeepEPHTAll2AllManager all2all manager.\n"):
        with pytest.raises(ValueError):
            check_tp_ep_layout(log, log + change, "m", "dcp", 2, 4, 3)


@pytest.mark.parametrize("layout,fault", [
    ("tp-ep", None), ("tp-ep", "extra_engine"),
    ("tp", None), ("dp", None), ("pcp", None), ("pcp", "no_warning"),
    ("pcp", "late_warning"), ("pcp", "other_pid"), ("pcp", "no_manager"),
    ("dp", "missing_engine"), ("tp", "restart"), ("tp", "missing_chat"), ("tp", "unmarked"),
    ("ifb", None), ("ifb", "missing_engine"), ("ifb", "no_manager"),
    ("pp", None), ("dcp", None), ("pp", "missing_engine"), ("dcp", "extra_engine"),
    ("pp", "wrong_alias_metrics"),
])
def test_eval_mtp_layout(tmp_path, monkeypatch, layout, fault):
    from tools import vllm_evalscope as single

    monkeypatch.chdir(tmp_path)
    samples = SpeculativeWindowTests()
    if layout == "pp":
        samples.model = "ci-m"
    make_run(tmp_path, model=samples.model, complete=True)
    start, access, graph = _frontend_logs("python")
    options = dict(model=samples.model, cudagraph_metrics=True,
                   speculative_config=dict(method="mtp", num_speculative_tokens=3))
    if layout == "tp":
        options.update(tensor_parallel_size=8)
    elif layout == "ifb":
        options.update(data_parallel_size=8, enable_expert_parallel=True)
        if fault != "no_manager":
            start += "Using AgRsAll2AllManager all2all manager.\n"
    elif layout in ("pcp", "dp"):
        pcp = layout == "pcp"
        options.update(enable_expert_parallel=True, prefill_context_parallel_size=8 if pcp else 1,
                       data_parallel_size=1 if pcp else 8,
                       all2all_backend="deepep_high_throughput" if pcp else "deepep_low_latency")
        if fault != "no_manager":
            start += f"Using DeepEP{'HT' if pcp else 'LL'}All2AllManager all2all manager.\n"
    entry = f"[startup.py:96] non-default args: {options!r}\n"
    composite = layout in ("pp", "dcp")
    if layout == "tp-ep":
        entry = _tp_ep_startup(samples.model, layout, tp=8)
    if composite:
        name = "PP0_TP0_EP0" if layout == "pp" else "TP0_DCP0_EP0"
        start = start.replace("Worker_TP0_EP0", f"Worker_{name}")
        entry = (_tp_ep_startup("/model/m", layout, aliases=[samples.model, "secondary"],
                                spec=dict(spec_method="mtp", spec_tokens=3))
                 if layout == "pp" else _tp_ep_startup(samples.model, layout))
    start += entry
    if layout == "pcp":
        warning = ("(APIServer pid=42) WARNING 12-29 00:57:43 [rocm.py:1188] "
                   "Prefill context parallel (PCP) is enabled, which is incompatible with "
                   "full CUDA graphs. Overriding cudagraph_mode to PIECEWISE.\n")
        graph = "".join(line for line in graph.splitlines(keepends=True) if "| FULL |" not in line)
        graph = graph.replace("FULL_AND_PIECEWISE", "PIECEWISE")
        if fault == "late_warning":
            graph = warning + graph
        elif fault != "no_warning":
            start += warning.replace("pid=42", "pid=94") if fault == "other_pid" else warning
    delta = access * (31 if fault == "missing_chat" else 32) + graph + (entry if fault == "restart" else "")
    engines = 8 if layout in ("dp", "ifb") else 1
    ranks = range(engines - int(fault == "missing_engine") + int(fault == "extra_engine"))
    Path("before").write_text("".join(samples.positions(i, 1, (0, 0, 0)) + _finished(samples.model, i, 0)
                                      for i in ranks))
    Path("after").write_text("".join(samples.positions(i, 5) + _finished(samples.model, i, 32 // engines)
                                     for i in ranks))
    if fault == "wrong_alias_metrics":
        for path in (Path("before"), Path("after")):
            path.write_text(path.read_text().replace("ci-m", "/model/m"))
    if fault == "unmarked":
        end = start + delta
    else:
        start, end = _marked_window(start, delta, "before", "after")
    Path("start").write_text(start)
    Path("end").write_text(end)
    args = single.parse_args([".", "--model", samples.model, "--mtp-layout", layout,
                              "--parallel-size", "2" if composite else "8", "--draft-width", "3",
                              *(["--tensor-parallel-size", "2"] if composite else []),
                              "--graph-logs", "start", "end",
                              "--speculative-metrics", "before", "after"])
    if fault:
        with pytest.raises(ValueError):
            single.passed(args, single.validate(args))
        return
    result = single.validate(args)
    assert single.passed(args, result)
    assert result["metric_round"] == "a" * 32
    assert result["parallel"]["decode_engines"] == result["speculative"]["engines_checked"] == engines
    if layout == "tp-ep":
        group = result["parallel"]
        assert group["layout"] == "tp-ep" and group["tensor_parallel_size"] == group["world_size"] == 8
        assert group["worker_pids"] == {f"Worker_TP{i}_EP{i}": 63 + i for i in range(8)}
    if composite:
        assert result["parallel"]["tensor_parallel_size"] == 2
        world = 4 if layout == "pp" else 2
        assert result["parallel"]["world_size"] == len(result["parallel"]["worker_pids"]) == world
        assert result["parallel"]["engine_pid"] == 60
        if layout == "dcp":
            assert result["parallel"]["dcp_comm_backend"] == "ag_rs"
    assert result["parallel"]["expected_graph_mode"] == (
        "PIECEWISE" if layout == "pcp" else "FULL_AND_PIECEWISE")
    assert result["chat_window"]["frontend"] == "python"


@pytest.mark.parametrize("options", [
    ["--parallel-size", "8"], ["--mtp-layout", "tp"],
    ["--mtp-layout", "tp", "--parallel-size", "8", "--expected-graph-mode", "PIECEWISE"],
    ["--mtp-layout", "tp", "--parallel-size", "8", "--expected-frontend", "rust"],
    ["--mtp-layout", "pp", "--parallel-size", "2"],
    ["--mtp-layout", "pp", "--parallel-size", "2", "--tensor-parallel-size", "1"],
    ["--mtp-layout", "dcp", "--parallel-size", "2", "--tensor-parallel-size", "3"],
    ["--mtp-layout", "tp", "--parallel-size", "2", "--tensor-parallel-size", "2"],
    ["--mtp-layout", "tp-ep", "--parallel-size", "8", "--tensor-parallel-size", "8"],
    ["--mtp-layout", "tp-ep", "--parallel-size", "1"],
    ["--tensor-parallel-size", "2"],
])
def test_eval_rejects_invalid_mtp_profile(options):
    from tools.vllm_evalscope import parse_args

    with pytest.raises(SystemExit) as exc:
        parse_args(["run", "--model", "m", "--graph-logs", "a", "b",
                    "--speculative-metrics", "s", "t", "--draft-width", "3", *options])
    assert exc.value.code == 2


@pytest.mark.parametrize("frontend", ["python", "rust"])
@pytest.mark.parametrize("missing", [None, "FULL", "PIECEWISE", "last_acceptance"])
def test_dfly_skill_window(tmp_path, monkeypatch, capsys, frontend, missing):
    """Exercise the documented switches through argparse and both window checks."""
    from tools import vllm_evalscope

    skill = Path(__file__).resolve().parents[2] / "skills/hcu-adapter-dev/SKILL.md"
    blocks = [part.split("```", 1)[0] for part in skill.read_text(encoding="utf-8").split("```bash\n")[1:]]
    example, = [block for block in blocks if "--graph-logs" in block and "--draft-width 7" in block]
    flags = shlex.split(example.replace("\\\n", " ").replace("$WINDOW", "metric window"))
    if frontend == "rust":
        flags[flags.index("--expected-frontend") + 1] = frontend
    samples = SpeculativeWindowTests()
    monkeypatch.chdir(tmp_path)
    startup, access, rows = _frontend_logs(frontend)
    if missing in ("FULL", "PIECEWISE"):
        rows = "".join(line for line in rows.splitlines(keepends=True) if f"| {missing} |" not in line)
    window = Path("metric window")
    window.mkdir()
    before, after = window / "eval.before", window / "eval.after"
    before.write_text(samples.positions(drafts=1, accepted=(0,) * 7) + _finished(samples.model, 0, 1))
    accepted = (7, 6, 5, 4, 3, 2, 0 if missing == "last_acceptance" else 1)
    after.write_text(samples.positions(drafts=8, accepted=accepted) + _finished(samples.model, 0, 33))
    start, end = _marked_window(startup, access * 32 + rows, before, after, frontend=frontend)
    (window / "evalgraph.before").write_text(start)
    (window / "evalgraph.after").write_text(end)
    report = dict(total=32, passed=32, truncated=[], empty_answers=[], results=[dict(output_tokens=3)] * 32)
    monkeypatch.setattr(vllm_evalscope, "inspect_run", Mock(return_value=report))
    monkeypatch.setattr("sys.argv", ["check", ".", "--model", samples.model, *flags])
    if missing == "last_acceptance":
        with pytest.raises(ValueError, match="not all draft positions"):
            vllm_evalscope.main()
        return
    if missing:
        with pytest.raises(ValueError, match="Unexpected graph dispatches"):
            vllm_evalscope.main()
    else:
        vllm_evalscope.main()
    result = json.loads(capsys.readouterr().out)
    assert result["chat_window"]["frontend"] == frontend
    assert result["graphs"]["verdict"] == ("FAIL" if missing else "PASS")
    assert result["speculative"]["accepted_by_position"] == [7, 6, 5, 4, 3, 2, 1]


HY41_MANIFEST = Path(__file__).resolve().parents[1] / "manifests/vllm_hy41_dfly7_v036.json"


def test_hy41_dfly_profile():
    profile = json.loads(HY41_MANIFEST.read_bytes())
    assert profile["served_model_names"] == {"w4": "hy41-w4", "w8": "hy41-w8"}
    assert profile["draft_width"] == 7


@pytest.mark.parametrize("change", [
    None, {"schema_version": True}, {"schema_version": 1.0}, {"schema_version": 2},
    {"unexpected": True}, {"generation": {}},
    {"served_model_names": {}}, {"served_model_names": {"w4": "same", "w8": "same"}},
    {"draft_width": True}, {"draft_width": 0}, {"draft_width": -1},
])
def test_evalscope_matrix_rejects_invalid_profile(change):
    from tools.vllm_evalscope_matrix import _cases

    with pytest.raises(ValueError):
        _cases(None if change is None else json.loads(HY41_MANIFEST.read_bytes()) | change)


def test_evalscope_matrix_cli_duplicate_slot(tmp_path, monkeypatch, capsys):
    from tools import vllm_evalscope_matrix as matrix

    monkeypatch.setattr("sys.argv", [
        "check", "--manifest", str(HY41_MANIFEST), "--eval-root", str(tmp_path),
        "--log-root", str(tmp_path), "--run", "w4-rust=first", "--run", "w4-rust=second",
    ])
    with patch.object(matrix, "check_matrix") as check, pytest.raises(SystemExit) as exc:
        matrix.main()
    assert exc.value.code == 2
    assert "w4-rust" in capsys.readouterr().err
    check.assert_not_called()


@pytest.mark.parametrize("fault", [
    None, "missing", "duplicate", "reused_log", "reused_metrics", "frontend", "FULL", "PIECEWISE",
    "last_acceptance", "low_score", "thinking", "reasoning", "generation",
    "swapped_metrics", "previous_run", "wrong_startup_alias",
])
@pytest.mark.parametrize("task_count", [32, 64])
def test_hy41_dfly_matrix(tmp_path, fault, task_count):
    from tools.vllm_evalscope_matrix import check_matrix

    eval_root, log_root = tmp_path / "eval", tmp_path / "logs"
    runs = {"w4-python": "hy1325", "w4-rust": "hy1320", "w8-python": "hy1326", "w8-rust": "hy1323"}
    for index, (slot, run) in enumerate(runs.items(), 1):
        weight, frontend = slot.split("-")
        # A bad final window must fail even if the first three are valid.
        defect = fault if slot == "w8-rust" else None
        samples = SpeculativeWindowTests()
        samples.model = f"hy41-{weight}-{frontend}-{run}"
        root = eval_root / run
        make_run(root, defect if defect in ("low_score", "thinking", "reasoning") else None,
                 model=samples.model, complete=True, task_count=task_count)
        template = dict(reasoning_effort="high", enable_thinking=True)
        generation = dict(max_tokens=14336, temperature=0.9, top_p=1, seed=int(defect == "generation"),
                          batch_size=32, timeout=3600, retries=0, extra_body=dict(chat_template_kwargs=template))
        (root / "configs").mkdir()
        (root / "configs/task_config.yaml").write_text(json.dumps(dict(generation_config=generation)))
        startup, access, rows = _frontend_logs("python" if defect == "frontend" else frontend)
        if defect in ("FULL", "PIECEWISE"):
            rows = "".join(line for line in rows.splitlines(keepends=True) if f"| {defect} |" not in line)
        directory = log_root / run
        directory.mkdir(parents=True)
        # Reusing both snapshots keeps their prefix and frontend valid.
        alias = samples.model if defect != "wrong_startup_alias" else "another-run"
        if "non-default args:" in startup:
            startup = startup.replace("non-default args: {", f"non-default args: {{'served_model_name': ['{alias}'], ")
        else:
            startup = f"[startup.py:12] non-default args: {{'served_model_name': ['{alias}']}}\n" + startup
        (directory / "eval.before").write_text(samples.positions(drafts=index, accepted=(0,) * 7)
                                               + _finished(samples.model, 0, 0))
        accepted = (7, 6, 5, 4, 3, 2, 0 if defect == "last_acceptance" else 1)
        (directory / "eval.after").write_text(samples.positions(drafts=index + 7, accepted=accepted)
                                              + _finished(samples.model, 0, task_count))
        start, end = _marked_window(startup, access * task_count + rows, directory / "eval.before",
                                    directory / "eval.after", frontend=frontend, round_id=f"{index:032x}")
        for name, text in (("evalgraph.before", start), ("evalgraph.after", end)):
            if defect == "reused_log":
                text = (log_root / runs["w4-rust"] / name).read_text()
            (directory / name).write_text(text)
        if defect == "reused_metrics":
            for name in ("eval.before", "eval.after"):
                (directory / name).write_bytes((log_root / runs["w8-python"] / name).read_bytes())
        if defect == "swapped_metrics":
            for name in ("eval.before", "eval.after"):
                peer = log_root / runs["w8-python"] / name
                old = peer.read_bytes()
                peer.write_bytes((directory / name).read_bytes())
                (directory / name).write_bytes(old)
        if defect == "previous_run":
            for name in ("eval.before", "eval.after"):
                path = directory / name
                path.write_text(path.read_text().replace(run, "old-run"))
    if fault == "missing":
        del runs["w8-rust"]
    if fault == "duplicate":
        runs["w8-rust"] = runs["w8-python"]
    if fault:
        errors = {"duplicate": "independent run directory", "reused_log": "reused graph window",
                  "reused_metrics": "reused metric window"}
        with pytest.raises(ValueError, match=errors.get(fault)):
            check_matrix(HY41_MANIFEST, eval_root, log_root, runs, task_count=task_count)
        return
    windows = check_matrix(HY41_MANIFEST, eval_root, log_root, runs, task_count=task_count)["windows"]
    assert set(windows) == set(runs)
    for slot, report in windows.items():
        weight, frontend = slot.split("-")
        assert report["model"] == f"hy41-{weight}-{frontend}-{runs[slot]}" and report["passed"] == task_count
        assert report["generation"]["reasoning_effort"] == "high"
        assert all(row["reasoning_chars"] > 0 for row in report["results"])
        assert report["chat_window"]["frontend"] == frontend
        assert report["graphs"]["verdict"] == "PASS"
        assert report["speculative"]["accepted_by_position"] == [7, 6, 5, 4, 3, 2, 1]


@pytest.mark.parametrize("frontend", ["python", "rust"])
@pytest.mark.parametrize("fault", [
    None, "wrong_graph", "wrong_access", "other_frontend", "wrong_graph_pid", "wrong_launch_pid",
    "wrong_access_pid", "mixed_selection", "missing_selection", "restart", "partial", "tool_graph",
    "tool_row", "tool_access", "missing_launch",
])
def test_eval_frontend_binding(tmp_path, monkeypatch, capsys, frontend, fault):
    from tools.vllm_evalscope import main

    make_run(tmp_path)
    before, after = tmp_path / "before", tmp_path / "after"
    startup, access, graph = _frontend_logs(frontend)
    other = "python" if frontend == "rust" else "rust"
    other_startup, other_access, other_graph = _frontend_logs(other)
    if fault == "wrong_graph":
        graph = other_graph
    elif fault == "wrong_access":
        access = other_access
    elif fault == "wrong_graph_pid":
        graph = graph.replace("pid=42", "pid=99").replace("pid=63", "pid=99")
    elif fault == "wrong_launch_pid":
        startup = startup.replace("pid=42", "pid=99", 1)
    elif fault == "wrong_access_pid":
        access = (access.replace("832898", "500") if frontend == "rust"
                  else "(APIServer pid=500) " + access)
    elif fault == "mixed_selection":
        startup = next(line for line in other_startup.splitlines(keepends=True)
                       if "Frontend selection:" in line) + startup
    elif fault == "missing_selection":
        startup = "".join(line for line in startup.splitlines(keepends=True) if "Frontend selection:" not in line)
    elif fault == "tool_graph":
        graph = graph.replace("cuda_graph.py", "tool.py").replace("vllm_graph_worker.py", "tool.py")
    elif fault == "tool_row":
        prefix, row = graph.rstrip().rsplit("\n", 1)
        graph = prefix + "\n" + row.replace(".py:", "_tool.py:") + "\n"
    elif fault == "tool_access":
        access = "diagnostic copied: " + access
    elif fault == "missing_launch":
        startup = "".join(line for line in startup.splitlines(keepends=True)
                          if "Started server process" not in line and "Launching Rust" not in line)
    delta = access * 32 + graph
    if fault == "restart":
        delta += startup.splitlines(keepends=True)[0]
    elif fault == "partial":
        delta = delta.rstrip()
    before.write_text(startup)
    after.write_text(startup + delta)
    monkeypatch.setattr("sys.argv", [
        "check", str(tmp_path), "--model", "/models/model", "--verify-chat-window",
        "--graph-logs", str(before), str(after), "--expected-graph-mode", "FULL_AND_PIECEWISE",
        "--expected-frontend", other if fault == "other_frontend" else frontend,
    ])
    if fault:
        with pytest.raises(ValueError, match="Unverified chat window"):
            main()
    else:
        with pytest.raises(SystemExit) as exc:  # independent fixture truncation
            main()
        assert exc.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["chat_window"]["verdict"] == ("FAIL" if fault else "PASS")
    assert ("unverified_graphs" in report) == bool(fault)
    assert report["chat_window"].get("frontend") == (None if fault else frontend)


@pytest.mark.parametrize("foreign", [
    "diagnostic | 10 | 16 | 6 | PIECEWISE | 1 |\n",
    "| 10 | 16 | 6 | PIECEWISE | 1 |\n",
    "(unrelated) INFO | 10 | 16 | 6 | PIECEWISE | 1 |\n",
])
def test_frontend_binding_rejects_detached_worker_rows(foreign):
    from tools.vllm_evalscope import _chat_window, _check_frontend
    from tools.vllm_model_suite import graph_evidence

    before, access, graph = _frontend_logs("rust")
    # Rust's observer emits one atomic record per batch. Neither an
    # unlabelled table nor an extra row can prove a second dispatch mode.
    delta = access * 32 + graph.split("| 10 |", 1)[0] + "\n" + foreign
    window = _chat_window(delta, 32, check_source=True)
    with pytest.raises(ValueError, match="invalid worker dispatch"):
        graph_evidence(before + delta, previous_log=before)
    # Independently require the frontend gate to reject detached records
    # even if supplied with a valid summary from an intact window.
    stats = graph_evidence(before + graph, previous_log=before)
    with pytest.raises(ValueError, match="worker"):
        _check_frontend("rust", before, delta, window, stats)


@pytest.mark.parametrize("worker,rank,valid", [
    ("Worker_PP1_TP0_EP0 pid=65", 2, True),
    ("Worker_PP0_TP0_EP0 pid=63", 0, False),
    ("Worker_PP0_TP0_EP0 pid=63", 2, False),
    ("Worker_PP1_TP0_EP0 pid=65", 99, False),
    ("Worker_PP1_TP1_EP1 pid=66", 2, False),
    ("Worker_PP1_TP0_EP0 pid=63", 2, False),
])
def test_rust_eval_requires_pipeline_output_worker(tmp_path, monkeypatch, worker, rank, valid):
    from tools import vllm_evalscope as suite

    monkeypatch.chdir(tmp_path)
    samples = SpeculativeWindowTests()
    make_run(tmp_path, model=samples.model, complete=True)
    for i in (0, 1):
        Path(f"d{i}").write_text(samples.scrape(0, i * 4, i * 3) + _finished(samples.model, 0, i * 32))
    start, access, rows = _frontend_logs("rust", topology=False)
    start = _tp_ep_startup(samples.model, "pp") + start.replace("Worker_TP0_EP0", "Worker_PP0_TP0_EP0")
    rows = rows.replace("Worker_TP0_EP0 pid=63", worker).replace("rank=0", f"rank={rank}")
    start, end = _marked_window(start, access * 32 + rows, "d0", "d1", frontend="rust")
    Path("d.start").write_text(start)
    Path("d.end").write_text(end)
    args = suite.parse_args([".", "--model", samples.model, "--draft-width", "3",
                             "--speculative-metrics", "d0", "d1", "--expected-decode-engines", "1",
                             "--verify-chat-window", "--expected-frontend", "rust",
                             "--graph-logs", "d.start", "d.end", "--expected-graph-mode", "FULL_AND_PIECEWISE"])
    report = suite.validate(args)
    if valid:
        assert suite.passed(args, report)
    else:
        assert "graphs" not in report and "unverified_graphs" in report
        with pytest.raises(ValueError, match="graph worker"):
            suite.passed(args, report)


@pytest.mark.parametrize("check_chat", [False, True])
@pytest.mark.parametrize("rank", [0, 9])
def test_rust_worker_binding_without_frontend_hint(tmp_path, check_chat, rank):
    from tools import vllm_evalscope as suite

    make_run(tmp_path, complete=True)
    start, access, rows = _frontend_logs("rust")
    before, after = tmp_path / "start", tmp_path / "end"
    before.write_text(start)
    after.write_text(start + access * 32 + rows.replace("rank=0", f"rank={rank}"))
    args = suite.parse_args([str(tmp_path), "--model", "/models/model", "--graph-logs",
                             str(before), str(after), "--expected-graph-mode", "FULL_AND_PIECEWISE"]
                            + (["--verify-chat-window"] if check_chat else []))
    if rank:
        with pytest.raises(ValueError, match="graph worker"):
            suite.passed(args, suite.validate(args))
    else:
        assert suite.passed(args, suite.validate(args))


@pytest.mark.parametrize("hint", [False, True])
@pytest.mark.parametrize("source", ["worker", "capture_only", "python"])
def test_rust_chat_requires_worker_statistics(tmp_path, hint, source):
    from tools import vllm_evalscope as suite

    make_run(tmp_path, complete=True)
    start, access, rows = _frontend_logs("rust")
    if source == "capture_only":
        rows = ""
    elif source == "python":
        rows = _frontend_logs("python")[2]
    before, after = tmp_path / "before", tmp_path / "after"
    before.write_text(start)
    after.write_text(start + access * 32 + rows)
    args = suite.parse_args([str(tmp_path), "--model", "/models/model", "--verify-chat-window",
                             "--graph-logs", str(before), str(after),
                             "--expected-graph-mode", "FULL_AND_PIECEWISE"]
                            + (["--expected-frontend", "rust"] if hint else []))
    report = suite.validate(args)
    if source == "worker":
        assert suite.passed(args, report)
        assert report["chat_window"]["frontend"] == "rust"
        return
    assert "graphs" not in report and report["unverified_graphs"]["captured"]
    assert report["chat_window"]["successful_chat"] == 32
    error = "GraphDispatchWorker" if source == "capture_only" else "wrong graph source"
    with pytest.raises(ValueError, match=error):
        suite.passed(args, report)


@pytest.mark.parametrize("check_chat", [False, True])
def test_rust_selection_rejects_foreign_python_window(tmp_path, check_chat):
    from tools import vllm_evalscope as suite

    make_run(tmp_path, complete=True)
    start, _, _ = _frontend_logs("rust")
    _, access, rows = _frontend_logs("python")
    before, after = tmp_path / "before", tmp_path / "after"
    before.write_text(start)
    after.write_text(start + access * 32 + rows)
    args = suite.parse_args([str(tmp_path), "--model", "/models/model", "--graph-logs",
                             str(before), str(after), "--expected-graph-mode", "FULL_AND_PIECEWISE"]
                            + (["--verify-chat-window"] if check_chat else []))
    with pytest.raises(ValueError, match="wrong graph source|Unverified chat window"):
        suite.passed(args, suite.validate(args))


def test_rust_worker_topology_with_context_parallelism():
    from tools.vllm_parallel_profile import worker_dispatches

    start, _, rows = _frontend_logs("rust", dp=2)
    start = (start.replace("non-default args: {", "non-default args: {'prefill_context_parallel_size': 2, "
                           "'kernel_config': KernelConfig(moe_backend='auto'), ")
             .replace("pipeline_parallel_size=1", "pipeline_parallel_size=2")
             .replace("decode_context_parallel_size=1", "decode_context_parallel_size=2"))
    worker = "Worker_DP1_PP1_PCP0_TP0_DCP0_EP4 pid=98"
    start = start.replace("Worker_DP1_TP0_EP2 pid=98", worker)
    rows = (rows.replace("Worker_DP0_TP0_EP0 pid=63", worker)
            .replace("dp=0 rank=0", "dp=1 rank=4"))
    assert worker_dispatches(start, rows) == {"1"}
    for wrong in ("dp=0 rank=4", "dp=1 rank=2", "dp=01 rank=4"):
        with pytest.raises(ValueError, match="graph worker"):
            worker_dispatches(start, rows.replace("dp=1 rank=4", wrong))


@pytest.mark.parametrize("check_chat", [False, True])
@pytest.mark.parametrize("backend,source,valid", [
    ("mp", "worker", True), ("mp", "engine", False), ("mp", "unknown", False),
    ("mp", "multiple", False), ("mp", "warmup", False), ("uni", "engine", True),
    ("uni", "worker", False), (None, "engine", True), ("external_launcher", "engine", False),
])
def test_single_rank_rust_executor_binding(tmp_path, check_chat, backend, source, valid):
    from tools import vllm_evalscope as suite

    make_run(tmp_path, complete=True)
    start, access, rows = _frontend_logs("rust")
    options = {} if backend is None else {"distributed_executor_backend": backend}
    start = (f"[startup.py:96] non-default args: {options!r}\n" + start.split("\n", 1)[1]
             .replace("tensor_parallel_size=2", "tensor_parallel_size=1"))
    engine, worker = "EngineCore pid=60", "Worker pid=63"
    start = start.replace("Worker_TP0_EP0 pid=63", worker if backend == "mp" else engine)
    rows = rows.replace("Worker_TP0_EP0 pid=63", engine if source == "engine" else worker)
    if source == "unknown":
        rows = rows.replace(worker, "Worker pid=64")
    elif source == "multiple":
        start += "(Worker pid=64) INFO 12-28 01:32:02 [model_runner.py:432] Loading model from scratch...\n"
    elif source == "warmup":
        start = start.replace(f"({worker}) ", "") + rows
    before, after = tmp_path / "start", tmp_path / "end"
    before.write_text(start)
    after.write_text(start + access * 32 + rows)
    args = suite.parse_args([str(tmp_path), "--model", "/models/model", "--graph-logs",
                             str(before), str(after), "--expected-graph-mode", "FULL_AND_PIECEWISE"]
                            + (["--verify-chat-window", "--expected-frontend", "rust"] if check_chat else []))
    if valid:
        assert suite.passed(args, suite.validate(args))
    elif check_chat:
        report = suite.validate(args)
        assert "graphs" not in report and "unverified_graphs" in report
        with pytest.raises(ValueError, match="graph worker"):
            suite.passed(args, report)
    else:
        with pytest.raises(ValueError, match="graph worker"):
            suite.validate(args)


@pytest.mark.parametrize("kind", ["backed", "unbacked", "backed_size_oblivious"])
def test_rust_worker_topology_with_compilation_config(kind):
    from tools.vllm_parallel_profile import _startup, worker_dispatches

    start, _, rows = _frontend_logs("rust")
    enum = f"<DynamicShapesType.{kind.upper()}: '{kind}'>"
    config = ("'compilation_config': {'backend': 'eager', 'dynamic_shapes_config': "
              "{'type': " + enum + "}}, ")
    tp = "'tensor_parallel_size': 2"
    start = start.replace(tp, config + tp)
    assert worker_dispatches(start, rows) == {"0"}
    # An enum string is still a string. An unquoted enum cannot supply a rank.
    quoted = start.replace(enum, repr(enum))
    assert _startup(quoted)["compilation_config"]["dynamic_shapes_config"]["type"] == enum
    options = _startup(quoted, fields={"compilation_config"})
    assert options["compilation_config"]["dynamic_shapes_config"]["type"] == enum
    with pytest.raises(ValueError):
        _startup(start)
    for invalid in (start.replace(enum, enum.replace(kind.upper(), "UNKNOWN")),
                    start.replace(enum, enum.replace(f"'{kind}'", "'invalid'")),
                    start.replace(tp, f"{tp}, {tp}"),
                    start.replace(tp, "'tensor_parallel_size': " + enum),
                    start.replace(tp, "'tensor_parallel_size': 4")):
        with pytest.raises(ValueError):
            worker_dispatches(invalid, rows)


def test_single_rank_rust_engine_process():
    from tools.vllm_parallel_profile import worker_dispatches

    start, _, rows = _frontend_logs("rust")
    start = (start.replace("'tensor_parallel_size': 2", "'tensor_parallel_size': 1")
             .replace("tensor_parallel_size=2", "tensor_parallel_size=1")
             .replace("Worker_TP0_EP0 pid=63", "EngineCore pid=60"))
    rows = rows.replace("Worker_TP0_EP0 pid=63", "EngineCore pid=60")
    assert worker_dispatches(start, rows) == {"0"}


def test_dp_only_rust_dispatch_still_requires_worker_coordinates():
    from tools.vllm_parallel_profile import worker_dispatches

    start, _, rows = _frontend_logs("rust", dp=2)
    start = (start.replace("'tensor_parallel_size': 2", "'tensor_parallel_size': 1")
             .replace("tensor_parallel_size=2", "tensor_parallel_size=1")
             .replace("Worker_DP0_TP0_EP0", "Worker_DP0_EP0")
             .replace("Worker_DP1_TP0_EP2", "Worker_DP1_EP1"))
    rows = rows.replace("Worker_DP0_TP0_EP0", "Worker_DP0_EP0")
    assert worker_dispatches(start, rows) == {"0"}
    for source in ("Worker pid=63", "EngineCore_DP0 pid=60"):
        with pytest.raises(ValueError, match="graph worker"):
            worker_dispatches(start.replace("Worker_DP0_EP0 pid=63", source),
                              rows.replace("Worker_DP0_EP0 pid=63", source))


@pytest.mark.parametrize("fault", [
    "missing", "conflict", "duplicate", "new_pid", "swapped_role", "relaunch", "duplicate_axis",
])
def test_rust_worker_rejects_conflicting_topology(fault):
    from tools.vllm_parallel_profile import worker_dispatches

    start, _, rows = _frontend_logs("rust")
    if fault == "missing":
        start = start.replace("Initializing a V1 LLM engine", "Unknown")
    elif fault == "conflict":
        start = start.replace("'tensor_parallel_size': 2", "'tensor_parallel_size': 3")
    elif fault == "duplicate":
        start += "(Worker_TP0_EP0 pid=64) INFO loading model\n"
    elif fault == "new_pid":
        rows += "(Worker_TP0_EP0 pid=64) INFO loading model\n"
    elif fault == "swapped_role":
        rows += "(Worker_TP1_EP1 pid=63) INFO loading model\n"
    elif fault == "relaunch":
        rows += start
    elif fault == "duplicate_axis":
        start = start.replace("non-default args: {", "non-default args: {'tensor_parallel_size': 2, ")
    with pytest.raises(ValueError, match="graph worker|startup arguments"):
        worker_dispatches(start, rows)


def test_frontend_binding_checks_all_output_workers():
    from tools.vllm_evalscope import _chat_window, _check_frontend
    from tools.vllm_model_suite import graph_evidence

    before, access, graph = _frontend_logs("rust", dp=2)
    second = graph.replace("Worker_DP0_TP0_EP0 pid=63", "Worker_DP1_TP0_EP2 pid=98")
    window = _chat_window(access * 32, 32, check_source=True)
    for dp in (0, 1):
        delta = access * 32 + graph + second.replace("dp=0", f"dp={dp}")
        if dp:
            stats = graph_evidence(before + delta, previous_log=before)
            _check_frontend("rust", before, delta, window, stats)
        else:
            with pytest.raises(ValueError, match="invalid worker dispatch source"):
                graph_evidence(before + delta, previous_log=before)
            stats = graph_evidence(before + graph, previous_log=before)
            with pytest.raises(ValueError, match="ambiguous graph worker"):
                _check_frontend("rust", before, delta, window, stats)


@pytest.mark.parametrize("counts,dispatch,strict,valid", [
    ((32,), (0, 7), False, False),  # Another startup worker supplies PIECEWISE.
    ((32,), (7, 7), False, False),  # Original PID, both rows relabelled.
    ((16, 16), (0, 1), True, True),
    ((16, 16), (0, 0), True, False),
    ((16, 16), (0, 0), False, True),
    ((16, 0, 16), (0, 2), False, True),
    ((16, 0, 16), (0, 1), False, False),  # Engine 1 exists but handled no requests.
    (None, (0, 1), True, True),  # Mooncake, one P engine and two active D engines.
    (None, (0, 7), True, False),
])
def test_rust_dispatch_matches_active_decode_engines(tmp_path, monkeypatch, counts, dispatch, strict, valid):
    from tools import vllm_evalscope as suite

    monkeypatch.chdir(tmp_path)
    samples = SpeculativeWindowTests()
    if counts is None:
        _layerwise_case(tmp_path)
        options = ["--mooncake-metrics", "p0", "p1", "d0", "d1", "--prefill-logs", "p.start", "p.end",
                   "--expected-decode-engines", "2"]
    else:
        make_run(tmp_path, model=samples.model, complete=True)
        for step in (0, 1):
            Path(f"d{step}").write_text("".join(
                samples.scrape(i, step * 4 if count else 0, step * 3 if count else 0)
                + _finished(samples.model, i, step * count) for i, count in enumerate(counts)))
        options = ["--speculative-metrics", "d0", "d1", "--expected-decode-engines", str(len(counts))]
    if strict:
        options.append("--require-active-decode-engines")
    start, access, graph = _frontend_logs("rust", dp=len(counts) if counts else 2)
    full, piecewise = graph.splitlines(keepends=True)
    if dispatch[0] != dispatch[1]:
        idx = dispatch[1]
        other = f"Worker_DP{idx}_TP0_EP{idx*2} pid={97+idx}"
        if idx == 7:
            start += f"({other}) INFO loading model\n"
        piecewise = re.sub(r"Worker_(DP0_)?TP0_EP0 pid=63", other, piecewise)
    rows = full.replace("dp=0", f"dp={dispatch[0]}") + piecewise.replace("dp=0", f"dp={dispatch[1]}")
    start, end = _marked_window(start, access * 32 + rows, "d0", "d1", frontend="rust")
    Path("d.start").write_text(start)
    Path("d.end").write_text(end)
    args = suite.parse_args([".", "--model", samples.model, "--draft-width", "3", *options,
                             "--graph-logs", "d.start", "d.end", "--expected-graph-mode", "FULL_AND_PIECEWISE"])
    report = suite.validate(args)
    if valid:
        assert suite.passed(args, report)
    else:
        with pytest.raises(ValueError, match="decode engine"):
            suite.passed(args, report)


def _prefill_access(frontend="python", *, bootstrap=True):
    startup, access, _ = _frontend_logs(frontend)
    startup = "".join(line for line in startup.splitlines(keepends=True)
                      if "Graph capturing finished" not in line)
    startup += ("(Worker_PCP0_EP0 pid=30) INFO [mooncake_connector.py:2419] "
                "Initializing Mooncake Transfer Engine worker id\n")
    if bootstrap:
        startup += "INFO:     Started server process [30]\n"
    return startup, access


@pytest.mark.parametrize("fault", [
    None, "empty", "missing", "extra", "http_error", "wrong_path", "restart", "foreign_pid",
    "wrong_bootstrap", "wrong_rank", "mixed_pid", "no_selection", "worker_restart",
])
def test_plain_mooncake_prefill_access_window(tmp_path, monkeypatch, fault):
    from tools import vllm_evalscope as suite

    monkeypatch.chdir(tmp_path)
    _layerwise_case(tmp_path, full_only=False)
    args = suite.parse_args([".", "--model", SpeculativeWindowTests.model,
                             "--mooncake-metrics", "p0", "p1", "d0", "d1",
                             "--prefill-logs", "p.start", "p.end", "--graph-logs", "d.start", "d.end",
                             "--expected-graph-mode", "FULL_AND_PIECEWISE", "--expected-decode-engines", "2"])
    startup, access = _prefill_access()
    delta = access * 32
    if fault == "empty":
        delta = ""
    elif fault == "missing":
        delta = access * 31
    elif fault == "extra":
        delta += access
    elif fault == "http_error":
        delta = delta.replace("200 OK", "500 Internal Server Error", 1)
    elif fault == "wrong_path":
        delta = delta.replace("/v1/chat/completions", "/v1/completions", 1)
    elif fault == "restart":
        delta += "INFO:     Started server process [99]\n"
    elif fault == "worker_restart":
        delta += ("(Worker_PCP0_EP0 pid=91) INFO [mooncake_connector.py:2419] "
                  "Initializing Mooncake Transfer Engine worker 1\n")
    elif fault == "foreign_pid":
        startup = startup.replace("process [42]", "process [44]")
    elif fault == "wrong_bootstrap":
        startup = startup.replace("process [30]", "process [31]")
    elif fault == "wrong_rank":
        startup = startup.replace("PCP0_EP0", "PCP1_EP1")
    elif fault == "mixed_pid":
        delta = "(APIServer pid=99) " + delta
    elif fault == "no_selection":
        startup = startup.replace("Frontend selection:", "Unknown:")
    marked = _marked_window(startup, delta, *args.mooncake_metrics[:2])
    for path, text in zip(args.prefill_logs, marked):
        path.write_text(text)
    if fault:
        with pytest.raises(ValueError):
            suite.validate(args)
    else:
        report = suite.validate(args)
        assert suite.passed(args, report)
        assert report["mooncake"]["prefill_chat_window"]["verdict"] == "PASS"


@pytest.mark.parametrize("frontend,bootstrap", [("python", True), ("python", False), ("rust", True)])
def test_pd_checks_receipts_in_the_scored_chat_window(tmp_path, monkeypatch, capsys, frontend, bootstrap):
    from tools import vllm_evalscope, vllm_mooncake_probe

    before, after = tmp_path / "before", tmp_path / "after"
    start, access, rows = _frontend_logs("python")
    metrics = [tmp_path / name for name in ("p0", "p1", "d0", "d1")]
    for path in metrics:
        path.write_text(path.name)
    start, end = _marked_window(start, access * 32 + rows, *metrics[-2:])
    before.write_text(start)
    after.write_text(end)
    prefill = tmp_path / "p.start", tmp_path / "p.end"
    p_start, p_access = _prefill_access(frontend, bootstrap=bootstrap)
    marked = _marked_window(p_start, p_access * 32, *metrics[:2], frontend=frontend)
    for path, text in zip(prefill, marked):
        path.write_text(text)
    summary = dict(total=32, passed=32, truncated=[], empty_answers=[], results=[dict(output_tokens=3)] * 32)
    monkeypatch.setattr(vllm_evalscope, "inspect_run", Mock(return_value=summary))
    distribution = {str(i): 4 for i in range(8)}
    window = {"decode": {"requests_per_engine": distribution}}
    monkeypatch.setattr(vllm_evalscope, "inspect_mooncake", Mock(return_value={"request_window": window}))
    receipts = Mock(return_value={"requests": 32, "requests_per_engine": distribution})
    monkeypatch.setattr(vllm_mooncake_probe, "dspark_receipt_window", receipts, raising=False)
    flags = ["check", ".", "--model", "served", "--verify-dspark-receipts",
             "--graph-logs", str(before), str(after), "--expected-graph-mode", "FULL_AND_PIECEWISE",
             "--prefill-logs", *map(str, prefill),
             "--mooncake-metrics", *map(str, metrics), "--draft-width", "5",
             "--verify-chat-window", "--expected-decode-engines", "8"]
    monkeypatch.setattr("sys.argv", flags)
    vllm_evalscope.main()
    result = json.loads(capsys.readouterr().out)["mooncake"]
    assert result["prefill_chat_window"]["successful_chat"] == 32
    assert result["prefill_chat_window"]["frontend"] == frontend
    assert result["dspark_receipts"] == receipts.return_value
    receipts.assert_called_once_with(start, end, prefill_logs=tuple(marked),
                                     expected_requests=32, expected_decode_engines=8)
    reused = vllm_evalscope.parse_args(flags[1:])
    reused.prefill_logs = reused.graph_logs
    reused.mooncake_metrics = metrics[2:] * 2
    with pytest.raises(ValueError, match="distinct endpoint"):
        vllm_evalscope.validate(reused)
    metrics[1].write_bytes(b"another producer")
    with pytest.raises(ValueError, match="metric"):
        vllm_evalscope.main()
    metrics[1].write_text(metrics[1].name)
    receipts.return_value = {"requests": 32, "requests_per_engine": {**distribution, "0": 3, "1": 5}}
    with pytest.raises(ValueError, match="per-engine request"):
        vllm_evalscope.main()
    for trim in (2, 3, 5):
        monkeypatch.setattr("sys.argv", flags[:-trim])
        with pytest.raises(SystemExit):
            vllm_evalscope.main()
        assert "--verify-dspark-receipts requires" in capsys.readouterr().err


@pytest.mark.parametrize("fault", ["missing", "duplicate", "metrics_only", "graph_only"])
def test_prefill_log_requirements(tmp_path, capsys, fault):
    from tools.vllm_evalscope import parse_args

    if fault == "duplicate":
        args = _layerwise_case(tmp_path) + ["--prefill-logs", "p0", "p1"]
    else:
        args = ["run", "--model", "m"]
        if fault != "missing":
            args.extend(["--prefill-logs", "p0", "p1"])
        if fault != "metrics_only":
            args.extend(["--graph-logs", "d0", "d1", "--expected-graph-mode", "FULL"])
        if fault != "graph_only":
            args.extend(["--mooncake-metrics", "m0", "m1", "m2", "m3"])
    with pytest.raises(SystemExit) as exc:
        parse_args(args)
    assert exc.value.code == 2
    assert "--prefill-logs" in capsys.readouterr().err.split("error:")[-1]


@pytest.mark.parametrize("mode,missing", [
    ("FULL_AND_PIECEWISE", "PIECEWISE"),
    ("FULL_AND_PIECEWISE", "FULL"),
    ("FULL_DECODE_ONLY", "FULL"),
    ("PIECEWISE", "PIECEWISE"),
])
def test_only_boundary_dispatch_never_proves_coverage(mode, missing):
    from tools.vllm_model_suite import graph_evidence

    before = "Graph capturing finished in 24 secs\n"
    header = f"- Mode: {mode}\n**CUDAGraph Stats:**\n"
    boundary = f"| 208 | 208 | 0 | {missing} | 1 |\n"
    other = "FULL" if missing == "PIECEWISE" else "PIECEWISE"
    later = other if mode == "FULL_AND_PIECEWISE" else "NONE"
    log = before + header + boundary + "| 6409 | 6409 | 0 | NONE | 1 |\n"
    log += header + f"| 32 | 32 | 0 | {later} | 7 |\n"

    def check(end):
        return graph_evidence(end, previous_log=before, expected_mode=mode, exclude_buffered_table=True)

    report = check(log)
    assert report["verdict"] == "FAIL"
    assert report["dispatches"][missing] == 0
    assert report["excluded_boundary_dispatches"][missing] == 1
    assert report["coverage_issues"] == [f"{missing} dispatch only in excluded boundary table"]
    assert report["missing_dispatches_only"] == [missing]
    no_capture = graph_evidence(header + f"| 32 | 32 | 0 | {later} | 7 |\n", expected_mode=mode)
    assert "no capture completion recorded" in no_capture["coverage_issues"]
    assert "missing_dispatches_only" not in no_capture
    fresh = check(log + header + boundary)
    assert fresh["verdict"] == "PASS"
    assert "missing_dispatches_only" not in fresh
    assert fresh["dispatches"][missing] == 1
    assert "coverage_issues" not in fresh


def test_eval_graph_failure_preserves_isolated_shapes(tmp_path, monkeypatch, capsys):
    from tools.vllm_evalscope import main

    make_run(tmp_path)
    before, after = tmp_path / "before", tmp_path / "after"
    header = "- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n"
    old = "Graph capturing finished in 4 secs\n" + header + "| 28 | 32 | 4 | PIECEWISE | 1 |\n"
    before.write_text(old)
    after.write_text(old + header + "| 4 | 4 | 0 | FULL | 8 |\n" +
                     header + "| 6 | 6 | 0 | FULL | 100 |\n" +
                     header + "| 6 | 6 | 0 | FULL | 23 |\n| 12 | 12 | 0 | FULL | 7 |\n")
    monkeypatch.setattr("sys.argv", [
        "check", str(tmp_path), "--model", "/models/model", "--graph-logs", str(before), str(after),
        "--expected-graph-mode", "FULL_AND_PIECEWISE",
    ])
    with pytest.raises(ValueError, match="Unexpected graph dispatches.*no PIECEWISE dispatch observed"):
        main()
    result = json.loads(capsys.readouterr().out)
    assert result["graphs"]["verdict"] == "FAIL"
    assert result["graphs"]["coverage_issues"] == ["no PIECEWISE dispatch observed"]
    assert result["graphs"]["excluded_boundary_dispatches"] == {"FULL": 8}
    assert result["graphs"]["dispatches"] == {"PIECEWISE": 0, "FULL": 130, "NONE": 0}
    assert result["graphs"]["batches"] == [
        {"mode": "FULL", "tokens": 6, "padded": 6, "count": 123},
        {"mode": "FULL", "tokens": 12, "padded": 12, "count": 7},
    ]


@pytest.mark.parametrize("fault", [None, "missing", "same", "underflow", "reset", "negative"])
def test_mooncake_rdma_tx_independent_of_rx(tmp_path, monkeypatch, capsys, fault):
    from tools.vllm_evalscope import main

    make_run(tmp_path)
    paths = _dspark_window(tmp_path, model_name="/models/model")
    rx = [tmp_path / f"rx.{i}" for i in range(2)]
    tx = [tmp_path / f"tx.{i}" for i in range(2)]
    base = 2**57 + 1
    for path, value in zip(rx + tx, [1, 13001, base, base + 12501]):
        path.write_text(str(value))
    args = ["check", str(tmp_path), "--model", "/models/model",
            "--mooncake-metrics", *map(str, paths), "--transfers-per-task", "8",
            "--expected-decode-engines", "8"]
    if fault != "missing":
        args += ["--rdma-rx-counters", *map(str, rx)]
    if fault == "same":
        tx[0] = rx[0]
    if fault in ("underflow", "reset", "negative"):
        tx[1].write_text(str({"underflow": base + 12499, "reset": base - 1, "negative": -1}[fault]))
    monkeypatch.setattr("sys.argv", args + ["--rdma-tx-counters", *map(str, tx)])
    if fault == "missing":
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2
        assert "requires --rdma-rx-counters" in capsys.readouterr().err
    elif fault:
        with pytest.raises(ValueError, match="distinct|no matching|reset|integer"):
            main()
    else:
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 1  # independent truncation
        data = json.loads(capsys.readouterr().out)["mooncake"]
        assert data["rdma"]["counter_bytes"] == 52000
        assert data["rdma_tx"] == dict(side="prefill", counter="port_xmit_data",
                                       scope="port-wide", counter_bytes=50004)


def test_mooncake_rdma_cli_checks_raw_port_delta(tmp_path, monkeypatch, capsys):
    from tools import vllm_evalscope as suite

    make_run(tmp_path)
    paths = _dspark_window(tmp_path, model_name="/models/model")
    start, end = tmp_path / "rx.before", tmp_path / "rx.after"
    # The exact boundary must survive counter values above float precision.
    baseline = 2**57 + 1
    start.write_text(f"{baseline}\n")
    end.write_text(f"{baseline + 12500}\n")
    monkeypatch.setattr("sys.argv", [
        "check", str(tmp_path), "--model", "/models/model", "--mooncake-metrics", *map(str, paths),
        "--transfers-per-task", "8", "--expected-decode-engines", "8",
        "--rdma-rx-counters", str(start), str(end),
    ])
    # Correct transport evidence must not override a truncated answer.
    with pytest.raises(SystemExit) as exc:
        suite.main()
    assert exc.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["truncated"] == ["HumanEval/0"]
    assert result["mooncake"]["rdma"] == {
        "counter": "port_rcv_data", "side": "decode", "scope": "port-wide", "counter_bytes": 50000,
    }


@pytest.mark.parametrize("start, end, error", [
    ("10", "12509", "no matching"), ("10", "10", "no matching"), ("10", "9", "counter reset"),
    ("-1", "12511", "integer"), ("0", "-1", "integer"), ("0", "12500.0", "integer"),
    ("0", "12_500", "integer"), ("0", "12500\n1", "integer"), ("", "12500", "integer"),
])
def test_mooncake_rdma_rejects_bad_counters(tmp_path, start, end, error):
    from tools.vllm_evalscope import inspect_mooncake

    rx = [Mock(read_text=Mock(return_value=value)) for value in (start, end)]
    with pytest.raises(ValueError, match=error):
        inspect_mooncake(_dspark_window(tmp_path), transfers_per_task=8,
                         expected_decode_engines=8, rdma_rx_counters=rx)


@pytest.mark.parametrize("options", [
    [], ["--mooncake-metrics", "p0", "p1", "d0", "d1"],
    ["--speculative-metrics", "d0", "d1", "--draft-width", "3", "--expected-decode-engines", "8"],
])
def test_mooncake_rdma_requires_strict_pd_window(monkeypatch, capsys, options):
    from tools.vllm_evalscope import main

    monkeypatch.setattr("sys.argv", [
        "check", "run", "--model", "model", *options, "--rdma-rx-counters", "r0", "r1",
    ])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "--rdma-rx-counters" in capsys.readouterr().err


def test_mooncake_expected_decode_engines_cli_requires_labels(tmp_path, monkeypatch):
    from tools.vllm_evalscope import main

    make_run(tmp_path)
    paths = _mooncake_window(tmp_path, 256)
    monkeypatch.setattr("sys.argv", [
        "check", str(tmp_path), "--model", "/models/model",
        "--mooncake-metrics", *map(str, paths), "--transfers-per-task", "8",
        "--expected-decode-engines", "8",
    ])
    with pytest.raises(ValueError, match="engine labels"):
        main()


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "8"])
def test_mooncake_expected_decode_engines_requires_positive_integer(value):
    from tools.vllm_evalscope import inspect_mooncake

    with pytest.raises(ValueError, match="positive integer"):
        inspect_mooncake([], expected_decode_engines=value)


@pytest.mark.parametrize("fault", [None, "unlabeled", "other", "epoch", "missing"])
def test_eval_mooncake_requires_metric_source_even_without_engine_count(tmp_path, fault):
    from tools import vllm_evalscope as single

    model = "/models/model"
    make_run(tmp_path, complete=True)
    paths = _dspark_window(tmp_path, model_name="other" if fault == "other" else model)
    if fault == "unlabeled":
        paths = _mooncake_window(tmp_path, 256)
    elif fault == "epoch":
        for i, path in enumerate(paths):
            path.write_text(f"process_start_time_seconds {100 + int(i == 3)}\n" + path.read_text())
    elif fault == "missing":
        paths[-1].write_text("".join(line for line in paths[-1].read_text().splitlines(True)
                                     if not line.startswith("vllm:request_generation_tokens_")))
    args = single.parse_args([str(tmp_path), "--model", model,
                              "--mooncake-metrics", *map(str, paths), "--transfers-per-task", "8"])
    if fault in ("other", "epoch", "missing"):
        with pytest.raises(ValueError, match="model_name|origin changed|missing metric"):
            single.validate(args)
        return
    result = single.validate(args)
    assert single.passed(args, result) is (fault is None)
    if not fault:
        counts = result["mooncake"]["request_window"]["decode"]
        assert counts["requests"] == 32 and counts["output_tokens"] == 96
        assert counts["requests_per_engine"]["0"] == 16
    else:
        assert "unverified_metrics" in result


def test_mooncake_explicit_two_transfers_preserves_accuracy_gate(tmp_path, monkeypatch, capsys):
    from tools import vllm_mooncake_probe as probe
    from tools.vllm_evalscope import inspect_mooncake, main

    paths = _mooncake_window(tmp_path, 64)
    with pytest.raises(ValueError, match="Expected 32 producer transfers"):
        inspect_mooncake(paths)
    make_run(tmp_path)
    monkeypatch.setattr("sys.argv", [
        "check", str(tmp_path), "--model", "/models/model", "--draft-width", "3",
        "--mooncake-metrics", *map(str, paths), "--transfers-per-task", "2",
    ])
    # The window is valid, but the original generation still has a truncated answer.
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["truncated"] == ["HumanEval/0"]
    assert result["mooncake"]["prefill"][probe.TRANSFERS] == 64
    assert result["mooncake"]["decode"][probe.EXTERNAL] == 4299
    assert result["mooncake"]["speculative"][probe.ACCEPTED] == 42


@pytest.mark.parametrize("observed", [32, 63, 65, 96])
def test_mooncake_rejects_wrong_transfer_total(tmp_path, observed):
    from tools.vllm_evalscope import inspect_mooncake

    with pytest.raises(ValueError, match="Expected 64 producer transfers"):
        inspect_mooncake(_mooncake_window(tmp_path, observed), transfers_per_task=2)


@pytest.mark.parametrize("value", [0, -1, 1.5, True, None])
def test_mooncake_requires_positive_integer_transfers(value):
    from tools.vllm_evalscope import inspect_mooncake

    with pytest.raises(ValueError, match="positive integer"):
        inspect_mooncake([], transfers_per_task=value)


@pytest.mark.parametrize("option", ["--transfers-per-task", "--expected-decode-engines"])
@pytest.mark.parametrize("value,metrics", [("0", True), ("-1", True), ("2.5", True), ("2", False)])
def test_mooncake_invalid_transfer_cli(monkeypatch, capsys, option, value, metrics):
    from tools.vllm_evalscope import main

    options = ["--mooncake-metrics", "p0", "p1", "d0", "d1"] if metrics else []
    monkeypatch.setattr("sys.argv", [
        "check", ".", "--model", "model", *options, option, value,
    ])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert option in capsys.readouterr().err


@pytest.mark.parametrize("args,count", [
    ([], 32), (["--limit", "32"], 32), (["--limit=64"], 64), (["--limit", "64"], 64),
])
def test_isolated_cohort_uses_evalscope_limit_and_preserves_options(args, count):
    from tools.vllm_evalscope import task_ids
    from tools.vllm_evalscope_isolated import cohort

    rest = ["--eval-batch-size", "8", "--generation-config", '{"max_tokens":32768}']
    tasks, command = cohort([*rest, *args])
    assert tasks == task_ids(count)
    assert command == ["--limit", str(count), *rest]


@pytest.mark.parametrize("args", [
    ["--limit", "16"], ["--limit", "64", "--limit=32"], ["--limit=0.5"], ["--limit"], ["--", "--limit=64"],
])
def test_isolated_grader_rejects_ambiguous_count_before_docker(monkeypatch, args):
    from tools import vllm_evalscope_isolated as isolated

    monkeypatch.setattr(isolated.sp, "check_output", lambda *a, **kw: pytest.fail("unexpected docker call"))
    with pytest.raises(SystemExit):
        isolated.main("model", "/tmp/he/env", *args)


@pytest.mark.parametrize("fault", ["none", "missing", "duplicate", "outside", "wrong-result"])
def test_isolated_64_requires_all_tasks_in_one_run(monkeypatch, capsys, fault):
    import io
    from contextlib import nullcontext
    from types import SimpleNamespace
    from tools import vllm_evalscope_isolated as isolated

    tasks = list(reversed(range(64)))
    if fault == "missing":
        tasks.pop()
    if fault == "duplicate":
        tasks[-1] = tasks[0]
    if fault == "outside":
        tasks[-1] = 64
    lines = ["HE_ISOLATE=" + json.dumps({"problem": {"task_id": f"HumanEval/{i}"}}) for i in tasks]
    graded = []

    def judge(image, source, payload):
        task = json.loads(payload)["problem"]["task_id"]
        graded.append(task)
        return {"task_id": "HumanEval/0" if fault == "wrong-result" else task, "passed": task != "HumanEval/2"}

    def process(cmd, **kwargs):
        assert cmd[cmd.index("--limit") + 1] == "64"
        return nullcontext(SimpleNamespace(stdin=io.StringIO(), stdout=lines, returncode=0))

    monkeypatch.setattr(isolated.sp, "Popen", process)
    monkeypatch.setattr(isolated, "judge", judge)
    expected, cmd = isolated.cohort(["--limit", "64"])
    if fault == "none":
        isolated.grade(cmd, "image", "source", expected)
        assert "Verified 63 / 64" in capsys.readouterr().out
        assert len(graded) == 64
    else:
        with pytest.raises(SystemExit if fault == "missing" else RuntimeError):
            isolated.grade(cmd, "image", "source", expected)
        assert "Verified" not in capsys.readouterr().out
        assert len(graded) < 64


def test_isolated_grader_counts_one_boolean_per_matching_task():
    from tools.vllm_evalscope_isolated import record

    seen = {}
    first = {"task_id": "HumanEval/0", "passed": False}
    record(seen, first["task_id"], first)
    for task, result in (
        (first["task_id"], first), ("HumanEval/1", first),
        ("HumanEval/1", {"task_id": "HumanEval/1", "passed": 1}),
        ("HumanEval/32", {"task_id": "HumanEval/32", "passed": True}),
    ):
        with pytest.raises(RuntimeError):
            record(seen, task, result)
    assert seen == {"HumanEval/0": False}


def test_humaneval_judge_uses_a_fresh_offline_container(monkeypatch):
    from types import SimpleNamespace
    from tools import vllm_evalscope_isolated as isolated

    names = set()

    def execute(args, **kwargs):
        assert args[:3] == ["docker", "run", "--rm"]
        assert "--pull=never" in args
        assert args[args.index("--memory") + 1] == args[args.index("--memory-swap") + 1] == "256m"
        assert "--read-only" in args and "--privileged" not in args
        assert not set(args).intersection({"-v", "--volume", "--mount", "--device"})
        for flag, value in (("--network", "none"), ("--user", "65534:65534"),
                            ("--cap-drop", "ALL"), ("--security-opt", "no-new-privileges")):
            assert args[args.index(flag) + 1] == value
        assert kwargs["timeout"] == 30 and kwargs["check"]
        assert json.loads(kwargs["input"]) == ["source", "payload"]
        names.add(args[args.index("--name") + 1])
        return SimpleNamespace(stdout='{"passed": true}')

    monkeypatch.setattr(isolated.sp, "run", execute)
    for _ in range(2):
        assert isolated.judge("image", "source", "payload") == {"passed": True}
    assert len(names) == 2


def test_changed_grader_stops_before_inference(monkeypatch):
    from tools import vllm_evalscope_isolated as isolated

    def read(args, **kwargs):
        return "image" if args[1] == "inspect" else b"different"

    monkeypatch.setattr(isolated.sp, "check_output", read)
    with pytest.raises(SystemExit, match="EvalScope 1.16.0"):
        isolated.main("model", "/tmp/eval/env")
