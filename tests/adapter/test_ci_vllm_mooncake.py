# SPDX-License-Identifier: Apache-2.0
"""A successful HTTP request alone cannot qualify Mooncake."""

from copy import deepcopy
import json
import sys

import pytest

from tools import vllm_mooncake_probe as probe
from tools import vllm_mooncake_store_probe as store

PROBE = ["probe", "--model", "fixture", "--prefill", "8000", "--decode", "8001",
         "--proxy", "8002"]


def _worker(dp, line):
    return (f"(Worker_DP{dp}_EP{dp} pid={100 + dp}) INFO 12-28 03:27:32 "
            f"[mooncake_layer_split.py:{line}] DSpark Mooncake ")


def _startup(engines=2):
    return "".join(_worker(dp, 562) + "groups producer=False rank=0 draft=(5, 7, 9) "
                   "main=(0, 1, 2, 3, 4, 6, 8, 10, 11, 12, 13)\n" for dp in range(engines))


def _receipt(dp, index):
    key = f"656bc562-d0f4-4880-995f-{index:012x}"
    return (_worker(dp, 639) + f"received req=chatcmpl-{key}-b71de859 transfer=xfer-{key} "
            "draft_pages={5: 5, 7: 5, 9: 5} bytes=280320\n")


def test_dspark_receipts_use_only_appended_logs_without_publishing_ids():
    before = _startup(8) + _receipt(0, 99) + "warmup done\n"
    delta = "".join(_receipt(i % 8, i) for i in range(32))
    delta = delta.replace("5: 5, 7: 5, 9: 5", "9: 4, 5: 4, 7: 4", 1).replace("280320", "224256", 1)
    delta = delta.replace("INFO", "\x1b[32mINFO\x1b[0m")
    result = probe.dspark_receipt_window(before, before + delta, expected_requests=32, expected_decode_engines=8)
    assert result["verdict"] == "PASS" and result["requests"] == result["unique_transfers"] == 32
    assert result["decode_engines"] == 8 and result["draft_groups"] == [5, 7, 9]
    assert result["draft_pages"] == {"5": 159, "7": 159, "9": 159}
    assert result["requests_per_engine"] == {str(i): 4 for i in range(8)}
    assert result["draft_bytes"] == 31 * 280320 + 224256
    assert result["draft_bytes_per_engine"]["0"] == 3 * 280320 + 224256
    assert "656bc562" not in json.dumps(result)


def test_dspark_allows_different_page_counts_and_nonempty_block_sizes():
    before = _startup(1)
    row = _receipt(0, 0).replace("5: 5, 7: 5, 9: 5", "5: 1, 7: 2, 9: 3").replace("280320", "14")
    result = probe.dspark_receipt_window(before, before + row, expected_requests=1, expected_decode_engines=1)
    assert result["draft_pages"] == {"5": 1, "7": 2, "9": 3} and result["draft_bytes"] == 14


@pytest.mark.parametrize("old,new", [
    ("DP1_EP1", "DP1_EP0"), ("DP1_EP1", "DP2_EP2"), ("pid=101", "pid=300"),
    ("transfer=xfer-65", "transfer=xfer-75"), ("chatcmpl-", "cmpl-"),
    ("b71de859", "truncated"), ("9: 5", "8: 5"), ("9: 5", "7: 5"), (", 9: 5", ""),
    ("7: 5", "7: 0"), ("7: 5", "7: -1"), ("7: 5", "7: 1.5"), ("7: 5", "7: True"),
    ("bytes=280320", "bytes=0"), ("bytes=280320", "bytes=-1"), ("bytes=280320", "bytes=1.5"),
    ("bytes=280320", "bytes=1"), ("bytes=280320", "bytes=14"),
    ("mooncake_layer_split.py", "unrelated.py"), ("bytes=280320", "bytes=280320 extra"),
])
def test_dspark_rejects_misbound_or_malformed_receipts(old, new):
    before = _startup()
    after = before + _receipt(0, 0) + _receipt(1, 1).replace(old, new)
    with pytest.raises(ValueError) as error:
        probe.dspark_receipt_window(before, after, expected_requests=2, expected_decode_engines=2)
    assert "656bc562" not in str(error.value)


@pytest.mark.parametrize("fault", [
    "rotated", "partial-before", "partial-after", "absent-layout", "worker-restart", "duplicate-layout",
    "repeated-pid", "different-groups", "missing-main-group", "producer", "old-receipt", "duplicate-transfer",
    "duplicate-request", "extra", "missing", "inactive", "boolean-count", "no-engines",
])
def test_dspark_requires_isolated_window_and_all_decode_engines(fault):
    before = _startup()
    delta = _receipt(0, 0) + _receipt(1, 1)
    if fault == "partial-before":
        before = before.rstrip()
    elif fault == "absent-layout":
        before = _startup(1)
    elif fault == "worker-restart":
        delta += _startup()
    elif fault == "duplicate-layout":
        before += _startup(1)
    elif fault == "repeated-pid":
        before = before.replace("pid=101", "pid=100")
    elif fault == "different-groups":
        before = before.replace("5, 7, 9", "5, 7, 10", 1).replace("8, 10,", "8, 9,", 1)
    elif fault == "missing-main-group":
        before = before.replace("6, 8,", "6,")
    elif fault == "producer":
        before = before.replace("producer=False", "producer=True")
    elif fault == "old-receipt":
        before += _receipt(1, 0)
    elif fault.startswith("duplicate-"):
        delta = _receipt(0, 1) + _receipt(1, 1)
        if fault == "duplicate-transfer":
            delta = delta.replace("b71de859", "a71de859", 1)
    elif fault == "extra":
        delta += _receipt(1, 2)
    elif fault == "missing":
        delta = _receipt(0, 0)
    elif fault == "inactive":
        delta = _receipt(0, 0) + _receipt(0, 1)
    elif fault == "partial-after":
        delta = delta.rstrip()
    after = ("rotated\n" if fault == "rotated" else "") + before + delta
    with pytest.raises(ValueError):
        probe.dspark_receipt_window(before, after, expected_requests=True if fault == "boolean-count" else 2,
                                    expected_decode_engines=0 if fault == "no-engines" else 2)


@pytest.fixture
def counters():
    fields = (probe.BYTES, probe.TRANSFERS, probe.EXTERNAL, *probe.ERRORS)
    before = {side: dict.fromkeys(fields, 0) for side in ("prefill", "decode")}
    after = deepcopy(before)
    after["prefill"][probe.BYTES] = 1024
    after["prefill"][probe.TRANSFERS] = 1
    after["decode"][probe.EXTERNAL] = 128
    return before, after


def test_external_only():
    samples = """
vllm:prompt_tokens_by_source_total{source="local_cache_hit"} 500
vllm:prompt_tokens_by_source_total{source="external_kv_transfer",engine="0"} 123
vllm:prompt_tokens_by_source_total{source="external_kv_transfer",engine="1"} 1
"""
    assert probe.metrics(samples) == {probe.EXTERNAL: 124}


def test_success(counters):
    assert probe.validate(*counters, "42", "42", "42")["decode"][probe.EXTERNAL] == 128


def _scrape(counters, engine=0, model="fixture", running=0, waiting=0):
    tags = f'model_name="{model}",engine="{engine}"'
    lines = [f'vllm:num_requests_running{{{tags}}} {running}',
             f'vllm:num_requests_waiting{{{tags}}} {waiting}']
    for key, value in counters.items():
        source = ',source="external_kv_transfer"' if key == probe.EXTERNAL else ""
        lines.append(f'vllm:{key}{{{tags}{source}}} {value}')
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("fault, error", [
    (None, None), ("split", "model_name"), ("other", "model_name"),
    ("gap", "engine IDs"), ("no_model", "model_name"),
    ("running", "no idle prefill before"), ("waiting", "no idle decode after"),
    ("missing", "missing metric decode"), ("wrong_alias", "model_name"),
])
def test_pd_checks_the_full_engine_set_and_idle_window(counters, fault, error):
    windows = []
    for after, pair in enumerate(counters):
        p = _scrape(pair["prefill"], running=int(fault == "running" and not after))
        rows = []
        for idx in range(8):
            model = "other" if fault == "other" else "fixture"
            engine = idx
            if idx >= 4 and fault == "split":
                model, engine = "other", idx - 4
            if idx == 7 and fault == "gap":
                engine = 9
            values = pair["decode"] if idx == 0 else counters[0]["decode"]
            row = _scrape(values, engine, model, waiting=int(idx == 7 and fault == "waiting" and after))
            if fault == "missing" and idx == 7:
                row = "\n".join(row.splitlines()[1:]) + "\n"
            if fault == "no_model":
                row = row.replace('model_name="fixture",', '')
            rows.append(row)
        windows.append(dict(prefill=probe.metrics(p), decode=probe.metrics("".join(rows))))
    options = dict(expected_decode_engines=8, require_idle=True,
                   expected_model="other" if fault == "wrong_alias" else None)
    if error:
        with pytest.raises(ValueError, match=error):
            probe.transfer_deltas(*windows, **options)
    else:
        result = probe.transfer_deltas(*windows, **options)
        assert result["engines_checked"] == {"prefill": 1, "decode": 8}
        assert result["model_name"] == "fixture"


def test_pd_refuses_to_start_on_busy_endpoint(monkeypatch, counters):
    monkeypatch.setattr(sys, "argv", PROBE + ["--direct-decode-reference"])

    def request(url, data=None):
        assert data is None and url.endswith("/metrics")
        return _scrape(counters[0]["decode"], waiting=1)

    monkeypatch.setattr(probe, "request", request)
    with pytest.raises(ValueError, match="no idle prefill before"):
        probe.main()


@pytest.mark.parametrize("start, end, error, posts", [
    (7, 7, "Expected 8 decode engines, observed 7", 0),
    (8, 7, "engine set changed", 1),
    (8, 8, None, 2),
])
def test_pd_cli_checks_decode_ranks_before_and_after(monkeypatch, counters, start, end, error, posts):
    monkeypatch.setattr(sys, "argv", PROBE + ["--direct-decode-reference",
                        "--expected-decode-engines", "8", "--rdma-device", "shca_0"])
    monkeypatch.setattr(probe.secrets, "randbelow", lambda _: 0)
    raw = iter(["10\n", "266\n"])  # 256 units cover exactly 1024 bytes.
    monkeypatch.setattr(probe.Path, "read_text", lambda _: next(raw))
    snapshots = []
    for pair, size in zip(counters, (start, end)):
        snapshots.append(_scrape(pair["prefill"]))
        snapshots.append("".join(_scrape(pair["decode"] if idx == 0 else counters[0]["decode"], idx)
                                 for idx in range(size)))
    calls = []

    def request(url, data=None):
        if data is None:
            return snapshots.pop(0)
        calls.append(url)
        return json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "10000"}}]})

    monkeypatch.setattr(probe, "request", request)
    if error:
        with pytest.raises(ValueError, match=error):
            probe.main()
    else:
        probe.main()
    assert len(calls) == posts


def test_receipt_is_on_first_line_and_reply_must_be_plain_digits(counters):
    prompt = probe.receipt_prompt("41844")
    assert prompt.splitlines()[0] == "The receipt number is 41844."
    assert prompt.count("41844") == 1
    assert "five ASCII digits" in prompt and "No Markdown" in prompt
    before, after = counters
    with pytest.raises(ValueError, match="unexpected answer"):
        probe.validate(before, after, "41844", "**41844**", "41844")


@pytest.mark.parametrize("options, ports, limit", [
    (["--reference", "8003"], [8003, 8002], 32),
    (["--direct-decode-reference", "--max-tokens", "512"], [8002, 8001], 512),
])
def test_probe_generation_limit_on_both_requests(monkeypatch, counters, options, ports, limit):
    monkeypatch.setattr(sys, "argv", PROBE + options)
    monkeypatch.setattr(probe.secrets, "randbelow", lambda _: 0)
    before, after = counters
    snapshots = iter([_scrape(before["prefill"]), _scrape(before["decode"]),
                      _scrape(after["prefill"]), _scrape(after["decode"], running=1),
                      _scrape(after["prefill"]), _scrape(after["decode"])])
    calls = []

    def request(url, data=None):
        if url.endswith("/metrics"):
            return next(snapshots)
        assert data["messages"] == [{"role": "user", "content": probe.receipt_prompt("10000")}]
        calls.append((url, data["max_tokens"]))
        parts = [{"type": "reasoning", "text": "ignored"},
                 {"type": "text", "text": "10"}, {"type": "text", "text": "000"}]
        message = {"content": " 10000 " if len(calls) == 1 else parts}
        return json.dumps({"choices": [{"finish_reason": "stop", "message": message}]})

    monkeypatch.setattr(probe, "request", request)
    monkeypatch.setattr(probe.time, "sleep", lambda _: None)
    probe.main()
    assert calls == [(f"http://127.0.0.1:{port}/v1/chat/completions", limit) for port in ports]


@pytest.mark.parametrize("option", ["--max-tokens", "--expected-decode-engines"])
@pytest.mark.parametrize("limit", ["0", "-1", "1.5"])
def test_probe_invalid_limit(monkeypatch, capsys, option, limit):
    monkeypatch.setattr(sys, "argv", PROBE + ["--reference", "8003", option, limit])
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2
    assert option in capsys.readouterr().err


@pytest.mark.parametrize("content", [None, "", "  ", [], [{"type": "text", "text": " "}],
                                     [{"type": "reasoning", "text": "10000"}]])
def test_probe_rejects_reasoning_without_final_text(monkeypatch, content):
    monkeypatch.setattr(sys, "argv", PROBE + ["--reference", "8003"])
    message = {"content": content, "reasoning": "10000", "reasoning_content": "10000"}
    response = {"choices": [{"finish_reason": "stop", "message": message}]}
    monkeypatch.setattr(probe, "request", lambda *_: json.dumps(response))
    with pytest.raises(ValueError, match=r"reference returned no final text in message\.content"):
        probe.main()


@pytest.mark.parametrize("field", (probe.EXTERNAL, probe.BYTES, probe.TRANSFERS,
                                   *probe.ERRORS, "missing", "reset", "answer", "both"))
def test_fail_closed(counters, field):
    before, after = counters
    if field in probe.ERRORS:
        after["decode"][field] = 1
    elif field == "missing":
        del before["prefill"][probe.BYTES]
    elif field == "reset":
        before["decode"][probe.EXTERNAL] = 512
    elif field == probe.EXTERNAL:
        after["decode"][field] = 0
    elif field in (probe.BYTES, probe.TRANSFERS):
        after["prefill"][field] = 0
    with pytest.raises(ValueError):
        probe.validate(before, after, "41" if field == "both" else "42",
                       "41" if field in ("answer", "both") else "42", "42")


def test_cross_node_endpoints():
    from types import SimpleNamespace

    args = SimpleNamespace(prefill=8000, decode=8000, proxy=8001, reference=8002,
                           prefill_host="192.0.2.10", decode_host="192.0.2.31",
                           proxy_host="127.0.0.1", reference_host="::1")
    assert probe.endpoints(args)["reference"] == "http://[::1]:8002"
    args.prefill_host = args.decode_host
    with pytest.raises(ValueError, match="distinct"):
        probe.endpoints(args)


def test_hca_direction_and_units(monkeypatch):
    counters = {"port_xmit_data": "13", "port_rcv_data": "21"}
    monkeypatch.setattr(probe.Path, "read_text", lambda path: counters[path.name])
    assert probe.rdma_bytes("mlx5_1", "decode", 1) == 84
    assert probe.rdma_bytes("mlx5_6", "prefill", 1) == 52
    with pytest.raises(ValueError):
        probe.rdma_bytes("../other", "decode", 1)


def test_hca_must_cover_the_larger_transfer_counter(counters):
    _, delta = counters
    delta["decode"][probe.BYTES] = 1028
    with pytest.raises(ValueError, match="no matching local RDMA traffic"):
        probe.rdma_delta_bytes(20, 1044, delta)
    assert probe.rdma_delta_bytes(20, 1048, delta) == 1028


def test_direct_reference_never_reuses_proxy_or_prefill():
    from types import SimpleNamespace
    args = SimpleNamespace(prefill=8000, decode=8001, proxy=8002,
                           prefill_host="127.0.0.1", decode_host="127.0.0.1",
                           proxy_host="127.0.0.1", direct_decode_reference=True)
    urls = probe.endpoints(args)
    assert urls["reference"] == urls["decode"]
    args.proxy = args.decode
    with pytest.raises(ValueError, match="distinct"):
        probe.endpoints(args)


def test_speculative_metrics_aggregate_dp_engines():
    def snapshot(values):
        return probe.metrics("\n".join(
            f'vllm:{key}{{engine="{engine}"}} {value}'
            for engine, row in enumerate(values)
            for key, value in zip(probe.SPEC_COUNTERS, row)
        ))

    before = snapshot([(6, 6, 6), (6, 6, 6)])
    after = snapshot([(8, 12, 9), (6, 6, 6)])
    assert probe.speculative_deltas(before, after, 3)[probe.ACCEPTED] == 3
    with pytest.raises(ValueError, match="engine set changed"):
        probe.speculative_deltas(dict(before), after, 3)


@pytest.mark.parametrize("extra, error", [
    ('{engine="0"} 3', "duplicate metric"),
    (' 3', "mixed aggregate"),
    ('{engine="0",engine="1"} 3', "invalid Prometheus labels"),
    ('{engine=""} 3', "empty engine"),
])
def test_mooncake_rejects_ambiguous_series(extra, error):
    name = f"vllm:{probe.TRANSFERS}"
    with pytest.raises(ValueError, match=error):
        probe.metrics(f'{name}{{engine="0"}} 5\n{name}{extra}\n')


def test_mooncake_count_and_bytes_must_match_on_each_engine():
    def snapshot(rows):
        return probe.metrics("\n".join(
            f'vllm:{key}{{engine="{engine}",source="external_kv_transfer"}} {value}'
            for engine, row in enumerate(rows)
            for key, value in zip(probe.TRANSFER_COUNTERS, (*row, 0, 0, 0))
        ))

    before = dict(prefill=snapshot([(0, 0, 0), (0, 0, 0)]), decode=snapshot([(0, 0, 0)]))
    after = dict(prefill=snapshot([(1024, 0, 0), (0, 1, 0)]), decode=snapshot([(0, 0, 1)]))
    with pytest.raises(ValueError, match="count and bytes"):
        probe.transfer_deltas(before, after)
    with pytest.raises(ValueError, match="mixed aggregate"):
        probe.transfer_deltas(dict(before, decode=dict(before["decode"])), after)


@pytest.mark.parametrize("values", [(0, 0, 0), (1, 2, 2), (1, 3, 4), (1, 3, -1), ()])
def test_speculative_reject_missing_reset_or_inconsistent_evidence(values):
    with pytest.raises(ValueError):
        probe.speculative_deltas(dict.fromkeys(probe.SPEC_COUNTERS, 0),
                                 dict(zip(probe.SPEC_COUNTERS, values)), 3)


def _operation(op, status="ok", *, engine=0, model="fixture", calls=1, keys=2,
               size=1024, failures=0):
    tags = f'operation="{op}",status="{status}",engine="{engine}",model_name="{model}"'
    return "".join(f"vllm:mooncake_store_operation_{field}{{{tags}}} {value}\n"
                   for field, value in (("total", calls), ("bytes_total", size),
                                        ("keys_total", keys), ("failed_keys_total", failures)))


def _external(value=0, engine=0):
    return _scrape({probe.EXTERNAL: value}, engine=engine)


def test_mooncake_store_metrics_do_not_count_cached_queries():
    from tools.vllm_mooncake_store_probe import snapshot, changes, verify

    zero = snapshot(_external())
    write = changes(zero, snapshot(_external() + _operation("save_put")))
    read = changes(zero, snapshot(_external(64) + _operation("load_get")))
    assert write["save_put_calls"] == 1
    assert read["load_get_keys"] == 2
    assert verify(write, read, "42", "42", "42")["verdict"] == "PASS"
    for invalid in (dict(read, external=0), dict(read, load_get=0), dict(read, errors=1),
                    dict(read, model_name="other")):
        with pytest.raises(ValueError):
            verify(write, invalid, "42", "42", "42")
    with pytest.raises(ValueError):
        verify(read, read, "42", "42", "42")
    with pytest.raises(ValueError):
        verify(write, read, "42", "42", "24")
    with pytest.raises(ValueError):
        changes(snapshot(_external() + _operation("save_put")), zero)
    with pytest.raises(ValueError):
        changes(zero, snapshot(_external() + _operation("save_put", "partial_failure")))


@pytest.mark.parametrize("fault", ["missing_calls", "missing_keys", "missing_failed_keys",
                                  "duplicate", "mismatched_owner", "wrong_model", "wrong_engine",
                                  "zero_calls", "zero_keys", "failed_key", "hidden_reset"])
def test_mooncake_store_rejects_incomplete_or_unrelated_evidence(fault):
    before = _external() + _external(0, 1)
    after = _external(64) + _external(0, 1)
    op = _operation("load_get", engine=int(fault == "wrong_engine"),
                    model="other" if fault == "mismatched_owner" else "fixture",
                    calls=int(fault != "zero_calls"), keys=int(fault != "zero_keys"),
                    failures=int(fault == "failed_key"))
    if fault.startswith("missing_"):
        field = {"missing_calls": "total", "missing_keys": "keys_total",
                 "missing_failed_keys": "failed_keys_total"}[fault]
        op = "\n".join(line for line in op.splitlines()
                       if not line.startswith(store.PREFIX + field + "{")) + "\n"
    elif fault == "duplicate":
        op += op
    elif fault == "hidden_reset":
        # Total errors stay constant while an engine loses a series and
        # another records a new failure on an unrelated operation.
        before += _operation("save_put", "error")
        after += _operation("save_put", "error", calls=0, keys=0, size=0)
        after += _operation("save_put", "error", engine=1)
    with pytest.raises(ValueError):
        start = store.snapshot(before, expected_model="other" if fault == "wrong_model" else "fixture")
        store.changes(start, store.snapshot(after + op))


@pytest.mark.parametrize("which", ["before", "after"])
@pytest.mark.parametrize("gauge", ["running", "waiting"])
def test_store_rejects_busy_snapshots(which, gauge):
    idle = store.snapshot(_external())
    busy = store.snapshot(_scrape({probe.EXTERNAL: 0}, **{gauge: 1}))
    pair = (busy, idle) if which == "before" else (idle, busy)
    with pytest.raises(ValueError, match=f"no idle store {which}"):
        store.changes(*pair)


@pytest.mark.parametrize("fault", [
    "initial", "recover", "timeout", "missing_gauge", "reset", "wrong_owner",
    "calls_reset", "keys_reset", "bytes_reset", "lost_series", "external_reset",
    "external_first", "load_first",
])
def test_store_only_waits_for_idle_after_its_own_request(monkeypatch, fault):
    baseline = _external() + _operation("save_put")
    saved = _external() + _operation("save_put", calls=2, keys=4, size=2048)
    busy = _scrape({probe.EXTERNAL: 0}, running=1)
    writing = busy + _operation("save_put", calls=2, keys=4, size=2048)
    if fault == "initial":
        baseline = busy
    elif fault == "missing_gauge":
        writing = "".join(line for line in writing.splitlines(keepends=True)
                          if not line.startswith("vllm:num_requests_waiting"))
    elif fault == "reset":
        writing = busy + _operation("save_put", calls=0, keys=0, size=0)
    elif fault == "wrong_owner":
        writing = writing.replace('model_name="fixture"', 'model_name="other"')
    elif fault in ("calls_reset", "keys_reset", "bytes_reset"):
        # The final counters are still above the baseline, but below a busy poll.
        writing = busy + _operation("save_put", calls=5 if fault == "calls_reset" else 2,
                                    keys=10 if fault == "keys_reset" else 4,
                                    size=5120 if fault == "bytes_reset" else 2048)
    elif fault == "lost_series":
        writing += _operation("lookup")
    reading = _scrape({probe.EXTERNAL: 64}, waiting=1) + _operation("load_get")
    if fault == "external_reset":
        reading = _external(128)
    elif fault == "external_first":
        reading = _external(64)
    elif fault == "load_first":
        reading = _external() + _operation("load_get")
    samples = iter([baseline, writing, saved, _external(), reading, _external(64) + _operation("load_get")])
    chats, sleeps = [], []

    def request(url, body=None):
        if url.endswith("/metrics"):
            return next(samples)
        assert body["messages"] == [{"role": "user", "content": probe.receipt_prompt("12345")}]
        chats.append(url)
        return json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "12345"}}]})

    monkeypatch.setattr(store, "request", request)
    monkeypatch.setattr(store.secrets, "randbelow", lambda _: 2345)
    monkeypatch.setattr(store.time, "sleep", sleeps.append)
    if fault in ("recover", "external_first", "load_first"):
        result = store.run("fixture", 8000, 8001)
        assert result["verdict"] == "PASS"
        assert result["reader"]["external"] == 64 and result["reader"]["load_get"] == 1024
        assert len(sleeps) == len(chats) == 2
    elif fault in ("calls_reset", "keys_reset", "bytes_reset", "lost_series", "external_reset"):
        with pytest.raises(ValueError, match="counter reset|missing Mooncake Store"):
            store.run("fixture", 8000, 8001)
        assert len(sleeps) == len(chats) == (2 if fault == "external_reset" else 1)
    else:
        with pytest.raises(ValueError):
            store.run("fixture", 8000, 8001, timeout=0 if fault == "timeout" else 5)
        assert len(chats) == (0 if fault == "initial" else 1)
        assert not sleeps


def test_mooncake_ci_keeps_store_result_if_pd_fails(tmp_path, monkeypatch):
    from tools import vllm_mooncake_ci as lane

    monkeypatch.setattr(sys, "argv", ["lane", "--devices", "0,1", "--model", "fixture",
        "--upstream", str(tmp_path), "--out", str(tmp_path)])

    def run(args, mode):
        if mode == "pd":
            raise RuntimeError("prefill unavailable")
        return dict(verdict="PASS")

    monkeypatch.setattr(lane, "phase", run)
    assert lane.main() == 1
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["items"] == {"pd": "FAIL", "store": "PASS"}
    assert report["verdict"] == "FAIL"
