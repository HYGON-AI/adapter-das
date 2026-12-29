# SPDX-License-Identifier: Apache-2.0
import json
import shlex
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from tools.vllm_evalscope import inspect_run


@pytest.mark.parametrize("fault", [
    None, "old_only", "rotated", "recapture", "wrong_mode", "full", "padding", "no_capture",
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
    after.write_text(("rotated\n" if fault == "rotated" else prefix) + window)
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


def make_run(root, fault=None, *, model="/models/model", complete=False):
    folder = Path(model).name
    for name in ("reports", "predictions", "reviews"):
        (root / name / folder).mkdir(parents=True)
    perfect = complete and fault != "low_score"
    metric = dict(identity=dict(name="accuracy", aggregation="pass_at_k", dimensions={"k": 1}),
                  num=32, score=1.0 if perfect or fault == "metric" else 0.9688)
    (root / "reports" / folder / "humaneval.json").write_text(json.dumps(dict(
        dataset_name="humaneval", num=32, model_name=folder, metrics=[metric])))
    preds, reviews = [], []
    for i in range(32):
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
        score = dict(status="success", metadata=meta, value=dict(acc=perfect or i > 0))
        reviews.append(dict(index=i, sample_score=dict(score=score)))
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


def test_unordered_reviews_and_truncation(tmp_path):
    make_run(tmp_path)
    report = inspect_run(tmp_path, "/models/model", require_thinking=True)
    assert report["truncated"] == ["HumanEval/0"]
    assert report["passed"] == 31
    assert "messages" not in report["results"][0]


def test_stop_without_final_text_fails_even_above_minimum(tmp_path, monkeypatch, capsys):
    from tools.vllm_evalscope import main

    make_run(tmp_path)
    path = next(tmp_path.glob("predictions/*/*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        choice = row["model_output"]["choices"][0]
        choice.update(stop_reason="stop", message={"content": "answer"})
    rows[1]["model_output"]["choices"][0]["message"]["content"] = [
        {"type": "reasoning", "reasoning": "private"},
        {"type": "text", "text": "answer"},
    ]
    monkeypatch.setattr("sys.argv", ["check", str(tmp_path), "--model", "/models/model",
                                    "--minimum-passed", "31"])
    for content in (None, "", "  ", [{"type": "reasoning", "reasoning": "private"}],
                    [{"type": "text", "text": "  "}], [{"type": "reasoning", "text": "x"}]):
        rows[0]["model_output"]["choices"][0]["message"] = {"content": content}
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
@pytest.mark.parametrize("period", [1, 2, 32])
def test_truncated_exact_cycle(tmp_path, field, period):
    make_run(tmp_path)
    path = next(tmp_path.glob("predictions/*/*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    sample = ("q" * (period - 1) + "z") * 2048
    for row in rows[:2]:
        row["model_output"]["choices"][0]["message"] = {"content": [{field: sample}]}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = inspect_run(tmp_path, "/models/model")
    assert report["repeated_tail"] == ["HumanEval/0"]
    assert sample not in json.dumps(report)


def test_structured_evidence_is_independent_of_token_accounting(tmp_path):
    make_run(tmp_path, "thinking")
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


def test_generation_settings(tmp_path):
    make_run(tmp_path)
    directory = tmp_path / "configs"
    directory.mkdir()
    config = {"seed": 0, "timeout": 1800, "retries": 0,
              "temperature": 0.6, "max_tokens": 7168, "extra_body": {
        "chat_template_kwargs": {"reasoning_effort": "high", "enable_thinking": True},
        "private": "omit-this-value",
    }}
    (directory / "task_config.yaml").write_text(json.dumps({
        "generation_config": config, "api_key": "omit-this-value", "seed": 42,
    }))
    report = inspect_run(tmp_path, "/models/model", expected_generation={
        "seed": 0, "reasoning_effort": "high", "enable_thinking": True,
        "timeout": 1800, "retries": 0,
    })
    assert report["generation"]["max_tokens"] == 7168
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
    assert result["tool_call_count"] == 2
    assert result["matching_call_count"] == (2 if duplicate else 1)
    for private in ("lookup_order", "private", "hidden", "call-b", "4731"):
        assert private not in output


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
    assert not check_call(reply, require_thinking=False)["structured_ok"]
    call["type"] = "function"
    assert check_call(reply, require_thinking=False)["tool_ok"]
    function["name"] = "other_tool"
    assert not check_call(reply, require_thinking=False)["tool_ok"]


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
    assert result.get("parallel_tool_calls") is (False if single else None)
    for bad in {"stop", "tool_calls", "length"} - {finish}:
        choice["finish_reason"] = bad
        with pytest.raises(SystemExit):
            probe.main()
        assert not json.loads(capsys.readouterr().out)["tool_ok"]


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
        report = dict(passed=31, truncated=[], empty_answers=["HumanEval/14"])
        with patch("sys.argv", args), patch.object(suite, "inspect_run", return_value=report), \
                patch.object(suite.Path, "read_text", side_effect=[self.scrape(), self.scrape(0, 8, 13)]), \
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
    before.write_text(old)
    if request_line == _RUST_CHAT:
        header = "HCU worker dispatch dp=0 rank=0 - Mode: FULL_AND_PIECEWISE **CUDAGraph Stats:** "
        graphs = header + "| 4 | 4 | 0 | FULL | 1 |\n" + header + "| 212 | 256 | 44 | PIECEWISE | 1 |\n"
    else:
        graphs = ("- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n"
                  "| 4 | 4 | 0 | FULL | 20 |\n| 212 | 256 | 44 | PIECEWISE | 2 |\n")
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


def _frontend_logs(frontend):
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
        return startup, _RUST_CHAT, graph
    startup = selection + capture + "INFO:     Started server process [42]\n"
    access = 'INFO:     127.0.0.1:59204 - "POST /v1/chat/completions HTTP/1.1" 200 OK\n'
    prefix = "(APIServer pid=42) INFO 12-27 23:48:52 [cuda_graph.py:122] "
    graph = "".join(prefix + line + "\n" for line in (
        "- Mode: FULL_AND_PIECEWISE", "**CUDAGraph Stats:**",
        "| 8 | 8 | 0 | FULL | 20 |", "| 10 | 16 | 6 | PIECEWISE | 2 |"))
    return startup, access, graph


@pytest.mark.parametrize("frontend", ["python", "rust"])
@pytest.mark.parametrize("missing", [None, "FULL", "PIECEWISE", "last_acceptance"])
def test_dfly_skill_window(tmp_path, monkeypatch, capsys, frontend, missing):
    """Exercise the documented switches through argparse and both window checks."""
    from tools import vllm_evalscope

    skill = Path(__file__).resolve().parents[2] / "skills/hcu-adapter-dev/SKILL.md"
    blocks = [part.split("```", 1)[0] for part in skill.read_text(encoding="utf-8").split("```bash\n")[1:]]
    example, = [block for block in blocks if "--graph-logs graph.before graph.after" in block]
    flags = shlex.split(example.replace("\\\n", " "))
    if frontend == "rust":
        flags[flags.index("--expected-frontend") + 1] = frontend
    samples = SpeculativeWindowTests()
    monkeypatch.chdir(tmp_path)
    startup, access, rows = _frontend_logs(frontend)
    if missing in ("FULL", "PIECEWISE"):
        rows = "".join(line for line in rows.splitlines(keepends=True) if f"| {missing} |" not in line)
    Path("graph.before").write_text(startup)
    Path("graph.after").write_text(startup + access * 32 + rows)
    Path("metrics.before").write_text(samples.positions(drafts=1, accepted=(0,) * 7))
    accepted = (7, 6, 5, 4, 3, 2, 0 if missing == "last_acceptance" else 1)
    Path("metrics.after").write_text(samples.positions(drafts=8, accepted=accepted))
    report = dict(total=32, passed=32, truncated=[], empty_answers=[])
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
    None, "missing", "duplicate", "reused_log", "frontend", "FULL", "PIECEWISE",
    "last_acceptance", "low_score", "thinking", "reasoning", "generation",
])
def test_hy41_dfly_matrix(tmp_path, fault):
    from tools.vllm_evalscope_matrix import check_matrix

    eval_root, log_root = tmp_path / "eval", tmp_path / "logs"
    runs = {"w4-python": "hy1325", "w4-rust": "hy1320", "w8-python": "hy1326", "w8-rust": "hy1323"}
    for index, (slot, run) in enumerate(runs.items(), 1):
        weight, frontend = slot.split("-")
        # A bad final window must fail even if the first three are valid.
        defect = fault if slot == "w8-rust" else None
        samples = SpeculativeWindowTests()
        samples.model = "hy41-" + weight
        root = eval_root / run
        make_run(root, defect if defect in ("low_score", "thinking", "reasoning") else None,
                 model=samples.model, complete=True)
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
        log_id = runs["w4-rust"] if defect == "reused_log" else run
        startup = f"run={log_id}\n" + startup
        (directory / "evalgraph.before").write_text(startup)
        (directory / "evalgraph.after").write_text(startup + access * 32 + rows)
        (directory / "eval.before").write_text(samples.positions(drafts=index, accepted=(0,) * 7))
        accepted = (7, 6, 5, 4, 3, 2, 0 if defect == "last_acceptance" else 1)
        (directory / "eval.after").write_text(samples.positions(drafts=index + 7, accepted=accepted))
    if fault == "missing":
        del runs["w8-rust"]
    if fault == "duplicate":
        runs["w8-rust"] = runs["w8-python"]
    if fault:
        errors = {"duplicate": "independent run directory", "reused_log": "reused graph window"}
        with pytest.raises(ValueError, match=errors.get(fault)):
            check_matrix(HY41_MANIFEST, eval_root, log_root, runs)
        return
    windows = check_matrix(HY41_MANIFEST, eval_root, log_root, runs)["windows"]
    assert set(windows) == set(runs)
    for slot, report in windows.items():
        weight, frontend = slot.split("-")
        assert report["model"] == "hy41-" + weight and report["passed"] == 32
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
        startup = other_startup.splitlines(keepends=True)[0] + startup
    elif fault == "missing_selection":
        startup = startup.split("\n", 1)[1]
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
    stats = graph_evidence(before + delta, previous_log=before)
    assert stats["verdict"] == "PASS"
    with pytest.raises(ValueError, match="worker"):
        _check_frontend("rust", before, delta, window, stats)


def test_frontend_binding_checks_all_output_workers():
    from tools.vllm_evalscope import _chat_window, _check_frontend
    from tools.vllm_model_suite import graph_evidence

    before, access, graph = _frontend_logs("rust")
    before += "(Worker_TP0_EP0 pid=98) INFO 12-28 01:31:50 [model_runner.py:472] Model loading took 5s\n"
    second = graph.replace("pid=63", "pid=98")
    window = _chat_window(access * 32, 32, check_source=True)
    for dp in (0, 1):
        delta = access * 32 + graph + second.replace("dp=0", f"dp={dp}")
        stats = graph_evidence(before + delta, previous_log=before)
        if dp:
            _check_frontend("rust", before, delta, window, stats)
        else:
            with pytest.raises(ValueError, match="ambiguous graph worker"):
                _check_frontend("rust", before, delta, window, stats)


def test_pd_checks_receipts_in_the_scored_chat_window(tmp_path, monkeypatch, capsys):
    from tools import vllm_evalscope, vllm_mooncake_probe

    before, after = tmp_path / "before", tmp_path / "after"
    start, access, rows = _frontend_logs("python")
    before.write_text(start)
    after.write_text(start + access * 32 + rows)
    summary = dict(total=32, passed=32, truncated=[], empty_answers=[])
    monkeypatch.setattr(vllm_evalscope, "inspect_run", Mock(return_value=summary))
    monkeypatch.setattr(vllm_evalscope, "inspect_mooncake", Mock(return_value={}))
    receipts = Mock(return_value={"requests": 32})
    monkeypatch.setattr(vllm_mooncake_probe, "dspark_receipt_window", receipts, raising=False)
    flags = ["check", ".", "--model", "served", "--verify-dspark-receipts",
             "--graph-logs", str(before), str(after), "--expected-graph-mode", "FULL_AND_PIECEWISE",
             "--mooncake-metrics", "p0", "p1", "d0", "d1", "--draft-width", "5",
             "--verify-chat-window", "--expected-decode-engines", "8"]
    monkeypatch.setattr("sys.argv", flags)
    vllm_evalscope.main()
    assert json.loads(capsys.readouterr().out)["mooncake"]["dspark_receipts"] == {"requests": 32}
    receipts.assert_called_once_with(start, start + access * 32 + rows,
                                     expected_requests=32, expected_decode_engines=8)
    for trim in (2, 3, 5):
        monkeypatch.setattr("sys.argv", flags[:-trim])
        with pytest.raises(SystemExit):
            vllm_evalscope.main()
        assert "--verify-dspark-receipts requires" in capsys.readouterr().err


def test_eval_graph_failure_preserves_isolated_shapes(tmp_path, monkeypatch, capsys):
    from tools.vllm_evalscope import main

    make_run(tmp_path)
    before, after = tmp_path / "before", tmp_path / "after"
    header = "- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n"
    old = "Graph capturing finished in 4 secs\n" + header + "| 28 | 32 | 4 | PIECEWISE | 1 |\n"
    before.write_text(old)
    after.write_text(old + header + "| 6 | 6 | 0 | FULL | 100 |\n" +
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
