# SPDX-License-Identifier: Apache-2.0
import json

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
])
def test_eval_graph_window_requires_explicit_mode(monkeypatch, options):
    from tools.vllm_evalscope import main

    monkeypatch.setattr("sys.argv", ["check", "run", "--model", "model", *options])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def make_run(root, fault=None):
    for name in ("reports", "predictions", "reviews"):
        (root / name / "model").mkdir(parents=True)
    metric = dict(identity=dict(name="accuracy", aggregation="pass_at_k", dimensions={"k": 1}),
                  num=32, score=1.0 if fault == "metric" else 0.9688)
    (root / "reports/model/humaneval.json").write_text(json.dumps(dict(
        dataset_name="humaneval", num=32, model_name="model", metrics=[metric])))
    preds, reviews = [], []
    for i in range(32):
        meta = {"task_id": f"HumanEval/{i}"}
        usage = dict(reasoning_tokens=0 if fault == "thinking" else 2, output_tokens=3)
        output = dict(usage=usage, choices=[dict(stop_reason="stop" if i else "max_tokens")])
        preds.append(dict(index=i, model="/models/model", metadata=meta, model_output=output))
        score = dict(status="success", metadata=meta, value=dict(acc=i > 0))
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
        (root / name / "model/humaneval_openai_humaneval.jsonl").write_text(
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
    ("gauge_only", "missing metric"),
    ("missing_error", "missing metric"),
    ("missing_spec", "missing metric"),
    ("width", "draft width"),
    ("accepted", "acceptance counters"),
])
def test_mooncake_dspark_per_engine_window(tmp_path, fault, error):
    from tools import vllm_mooncake_probe as probe
    from tools.vllm_evalscope import inspect_mooncake

    # One P engine with eight workers and eight D engines, six of them idle.
    def snapshot(side, after):
        rows = []
        for engine in range(8 if side == "d" else 1):
            if engine == 7 and (fault == "unexposed" or (after and fault == "engine_gone")):
                continue
            model = "other" if engine == 7 and after and fault == "model_changed" else "ds,flash"
            labels = [f'model_name="{model}"', f'engine="{engine}"']
            tags = ",".join(reversed(labels) if after else labels)
            rows.append(f"vllm:num_requests_running{{{tags}}} 0")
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
            for key, value in counts.items():
                source = ',source="external_kv_transfer"' if key == probe.EXTERNAL else ""
                rows.append(f"vllm:{key}{{{tags}{source}}} {value}")
        dest = tmp_path / f"{side}{after}"
        dest.write_text("\n".join(rows))
        return dest

    paths = [snapshot(side, after) for side in ("p", "d") for after in (False, True)]
    options = dict(draft_width=5, transfers_per_task=8)
    if fault == "unexposed":
        # Both windows omit the same D engine while P still reports 256 transfers.
        assert inspect_mooncake(paths, **options)["engines_checked"]["decode"] == 7
        inspect_mooncake(paths, expected_decode_engines=7, **options)
    if error:
        with pytest.raises(ValueError, match=error):
            inspect_mooncake(paths, expected_decode_engines=8, **options)
    else:
        delta = inspect_mooncake(paths, expected_decode_engines=8, **options)
        with pytest.raises(ValueError, match="Expected 7 decode engines, observed 8"):
            inspect_mooncake(paths, expected_decode_engines=7, **options)
        assert delta["engines_checked"] == {"prefill": 1, "decode": 8}
        assert delta["prefill"][probe.TRANSFERS] == 256
        assert delta["decode"][probe.EXTERNAL] == 100
        assert delta["speculative"][probe.ACCEPTED] == 6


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
