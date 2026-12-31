# SPDX-License-Identifier: Apache-2.0
"""A successful HTTP request alone cannot qualify Mooncake."""

from contextlib import nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tools import vllm_mooncake_probe as probe
from tools import vllm_mooncake_store_probe as store

PROBE = ["probe", "--model", "fixture", "--prefill", "8000", "--decode", "8001",
         "--proxy", "8002"]


@pytest.mark.parametrize("name", probe.TRANSFER_COUNTERS)
def test_transfer_counts_require_whole_units(name):
    key = f'vllm:{name}{{source="external_kv_transfer"}}'
    assert probe.metrics(f"{key} 1.2e2")[name] == 120
    with pytest.raises(ValueError, match="non-integral"):
        probe.metrics(f"{key} 0.1")


def test_rdma_counter_width(tmp_path):
    port = tmp_path / "port_rcv_data"
    port.write_text(str(2**64 - 1))
    assert probe.read_rdma_bytes(port) == (2**64 - 1) * 4
    port.write_text(str(2**64))
    with pytest.raises(ValueError, match="RDMA"):
        probe.read_rdma_bytes(port)


@pytest.mark.parametrize("fault", [None, "legacy", "split", "start", "delta", "end", "missing_inf"])
def test_request_histogram_is_cumulative_per_engine_and_window(fault):
    def scrape(after):
        rows = []
        for rank in (0, 1):
            tags = f'model_name="m",engine="{rank}"'
            prefix = "vllm:request_generation_tokens_"
            count = 26 if after else 10
            rows += [f"{prefix}count{{{tags}}} {count}", f"{prefix}sum{{{tags}}} {113 if after else 65}"]
            if fault == "legacy":
                continue
            bins = [1, 20, 25, 26] if after else [1, 4, 9, 10]
            if fault == "split" and after:
                # Each engine finished 16 requests, but bucket deltas claim 0 and 32.
                bins = [1, 4, 9, 10] if rank == 0 else [1, 36, 41, 42]
            if fault == "start" and rank == 0:
                bins[0] = 5  # Invalid initial histogram but a valid delta.
            if fault == "delta" and after:
                bins[2] += 1 if rank else -1  # Both snapshots and global deltas look valid.
            if fault == "end" and after:
                bins[-1] += 1 if rank else -1
            for bound, value in reversed(list(zip(("2", "5", "10", "+Inf"), bins))):
                if fault != "missing_inf" or bound != "+Inf":
                    rows.append(f'{prefix}bucket{{{tags},le="{bound}"}} {value}')
        return probe.metrics("\n".join(rows), request_window=True)

    before, after = scrape(False), scrape(True)
    opts = dict(side="decode", requests=32, output_lengths=[3] * 32, require_active=True)
    if fault in (None, "legacy"):
        result = probe.request_window(before, after, **opts)
        assert result["requests_per_engine"] == {"0": 16, "1": 16}
    else:
        with pytest.raises(ValueError, match="bucket"):
            probe.request_window(before, after, **opts)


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


def _scheduler(dp=None):
    name = "EngineCore pid=900" if dp is None else f"EngineCore_DP{dp} pid={700 + dp}"
    return f"({name}) INFO 12-30 02:01:04 "


def _windows(index, dp=None):
    groups, start = ((1,), 0) if dp is None else ((5, 7, 9), 1)
    return "".join(
        _scheduler(dp) + f"[mooncake_layer_split.py:1894] DSpark Mooncake window producer={dp is None} "
        f"transfer=xfer-656bc562-d0f4-4880-995f-{index:012x} group={group} "
        f"context_tokens=171 logical_pages=[{start},6) block_size=32\n" for group in groups)


@pytest.mark.parametrize("fault", [
    None, "foreign-p", "foreign-d", "wrong-dp", "wrong-pid", "ambiguous", "restarted", "rotated",
    "reused-p", "reused-d", "partial", "wrong-role", "wrong-context", "wrong-tail", "wrong-end",
    "missing-group", "duplicate-group", "invalid-layout", "wrong-layout", "missing-owner", "missing-p",
    "short-p", "wrong-block",
])
def test_dspark_matches_both_schedulers_to_each_worker_receipt(fault):
    ready = "[kv_cache_utils.py:1200] GPU KV cache size: 100 tokens\n"
    p = (_scheduler() + ready + "(Worker_PCP0_EP0 pid=1010) INFO 12-30 01:41:21 "
         "[mooncake_layer_split.py:562] DSpark Mooncake groups producer=True rank=0 draft=(1,) main=(0, 2, 3)\n")
    d = _startup() + "".join(_scheduler(i) + ready for i in range(2))
    sends = _windows(1) + _windows(0)
    pulls = _windows(0, 0) + _windows(1, 1)
    if fault == "foreign-p":
        sends = _windows(2) + _windows(0)
    elif fault == "foreign-d":
        pulls = _windows(2, 0) + _windows(1, 1)
    elif fault == "wrong-dp":
        pulls = _windows(1, 0) + _windows(0, 1)
    elif fault == "wrong-pid":
        pulls = pulls.replace("pid=700", "pid=701")
    elif fault == "ambiguous":
        p += _scheduler().replace("pid=900", "pid=888") + ready
    elif fault == "restarted":
        pulls += _scheduler(0) + ready
    elif fault == "reused-p":
        p += _windows(1)
    elif fault == "reused-d":
        d += _windows(0, 0)
    elif fault == "partial":
        sends = sends.rstrip()
    elif fault == "wrong-role":
        sends = sends.replace("producer=True", "producer=False")
    elif fault == "wrong-context":
        sends = sends.replace("171", "172", 1)
    elif fault == "wrong-tail":
        pulls = pulls.replace("[1,6)", "[0,6)", 1)
    elif fault == "wrong-end":
        pulls = pulls.replace("[1,6)", "[2,7)", 1)
    elif fault == "missing-group":
        pulls = pulls.split("\n", 1)[1]
    elif fault == "duplicate-group":
        pulls += _windows(1, 1)
    elif fault == "invalid-layout":
        p = p.replace("(1,)", "(1, 1)")
    elif fault == "wrong-layout":
        sends = sends.replace("group=1", "group=2")
    elif fault == "missing-owner":
        d = d.replace(_scheduler(0) + ready, "")
    elif fault == "missing-p":
        sends = ""
    elif fault == "short-p":
        sends = sends.replace("[0,6)", "[2,6)", 1)
    elif fault == "wrong-block":
        sends = sends.replace("[0,6) block_size=32", "[0,11) block_size=16", 1)
    p_end = ("" if fault == "rotated" else p) + sends.replace("INFO", "\x1b[32mINFO\x1b[0m")
    d_end = d + pulls + _receipt(1, 1) + _receipt(0, 0)
    opts = dict(expected_requests=2, expected_decode_engines=2, prefill_logs=(p, p_end))
    if fault:
        with pytest.raises(ValueError) as error:
            probe.dspark_receipt_window(d, d_end, **opts)
        assert "656bc562" not in str(error.value)
    else:
        result = probe.dspark_receipt_window(d, d_end, **opts)
        assert result["paired_transfers"] == 2 and result["draft_pages"] == {"5": 10, "7": 10, "9": 10}
        assert "656bc562" not in json.dumps(result)


def test_dspark_receipts_use_only_appended_logs_without_publishing_ids():
    before = _startup(8) + _receipt(0, 99) + "warmup done\n"
    delta = "".join(_receipt(i % 8, i) for i in range(32))
    delta = delta.replace("5: 5, 7: 5, 9: 5", "9: 4, 5: 4, 7: 4", 1).replace("280320", "224256", 1)
    delta = delta.replace("INFO", "\x1b[32mINFO\x1b[0m")
    result = probe.dspark_receipt_window(before, before + delta, expected_requests=32, expected_decode_engines=8)
    assert result["verdict"] == "PASS" and result["requests"] == result["unique_transfers"] == 32
    assert "paired_transfers" not in result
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


@pytest.mark.parametrize("fault", [None, "short", "other_rank", "other_request",
                                   "bad_prompt", "too_many", "wrong_output", "fractional"])
def test_receipt_external_tokens_belong_to_one_request(monkeypatch, capsys, counters, fault):
    monkeypatch.setattr(sys, "argv", PROBE + ["--direct-decode-reference", "--receipt-repeats", "4096",
                                             "--min-external-tokens", "128"])
    monkeypatch.setattr(probe.secrets, "randbelow", lambda _: 0)
    snapshots = []
    for i, sample in enumerate(counters):
        count = i * (2 if fault == "other_request" else 1)
        snapshots.append(_scrape(dict(sample["prefill"], request_generation_tokens_count=count,
                                      request_generation_tokens_sum=count)))
        rows = []
        for rank in (0, 1):
            values = dict(sample["decode"], request_generation_tokens_count=i * (rank == 1),
                          request_generation_tokens_sum=i * (rank == 1) * 4)
            if rank != (0 if fault == "other_rank" else 1):
                values[probe.EXTERNAL] = 0
            elif fault == "short":
                values[probe.EXTERNAL] = 127 * i
            elif fault == "fractional":
                values[probe.EXTERNAL] = 128.5 * i
            rows.append(_scrape(values, rank))
        snapshots.append("".join(rows))
    posts = []

    def request(url, data=None):
        if data is None:
            return snapshots.pop(0)
        posts.append(data)
        usage = dict(prompt_tokens=129, completion_tokens=4)
        if fault == "bad_prompt":
            usage["prompt_tokens"] = True
        if fault == "too_many":
            usage["prompt_tokens"] = 127
        if fault == "wrong_output":
            usage["completion_tokens"] = 5
        return json.dumps({"usage": usage, "choices": [
            {"finish_reason": "stop", "message": {"content": "10000"}}]})

    monkeypatch.setattr(probe, "request", request)
    monkeypatch.setattr(probe.time, "sleep", lambda _: None)
    if fault:
        with pytest.raises(ValueError, match="external|prompt_tokens|request count|output tokens"):
            probe.main()
        assert len(posts) == 1
    else:
        probe.main()
        assert len(posts) == 2 and posts[0]["messages"] == posts[1]["messages"]
        assert posts[0]["messages"][0]["content"].count("This line contains no numbers.") == 4096
        assert "cache_salt" not in posts[0] and posts[1]["cache_salt"]
        evidence = json.loads(capsys.readouterr().out)["deltas"]["receipt"]
        assert evidence == {"decode_engine": "1", "prompt_tokens": 129, "external_tokens": 128}


@pytest.mark.parametrize("option", ["--max-tokens", "--expected-decode-engines",
                                     "--receipt-repeats", "--min-external-tokens"])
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


@pytest.mark.skipif(not shutil.which("bash"), reason="requires Bash")
@pytest.mark.parametrize("custom", ["", "/override/Qwen custom"])
def test_extended_mooncake_selects_exactly_one_model_source(tmp_path, custom):
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, HCU_GPU_IDS="5,2", OUTPUT_DIR=(tmp_path / "run").as_posix(),
               UPSTREAM_TREE="upstream", HCU_VLLM_MODEL_ROOT="/shared root", HCU_MOONCAKE_MODEL=custom)
    script = r"""
    python3() {
        if [[ $2 == tools.vllm_mooncake_ci ]]; then printf '%s\n' "$@"; fi
    }
    source "$0" vllm-mooncake
    """
    args = subprocess.check_output(["bash", "-ec", script, "ci/vllm_extended.sh"], cwd=root,
                                   env=env, text=True, timeout=10).splitlines()
    flag = "--model" if custom else "--model-root"
    assert args.count("--model") + args.count("--model-root") == 1
    assert args[args.index(flag) + 1] == (custom or "/shared root")


@pytest.mark.skipif(not shutil.which("bash"), reason="requires Bash")
def test_extended_mooncake_does_not_prepend_checkout(tmp_path):
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH="vendor-sdk", HCU_GPU_IDS="5,2",
               OUTPUT_DIR=(tmp_path / "run").as_posix(), UPSTREAM_TREE="upstream")
    script = """
    python3() {
        if [[ $2 == tools.vllm_mooncake_ci ]]; then printf '%s' "$PYTHONPATH"; fi
    }
    source "$0" vllm-mooncake
    """
    assert subprocess.check_output(["bash", "-ec", script, "ci/vllm_extended.sh"], cwd=root, env=env,
                                   text=True, timeout=10) == "vendor-sdk"


@pytest.mark.parametrize("outcome", ["normal", "timeout", "nonzero", "leak"])
def test_mooncake_engine_requires_graceful_exit(tmp_path, monkeypatch, outcome):
    from unittest.mock import MagicMock
    from tools import vllm_mooncake_ci as lane

    proc = MagicMock(pid=8123, returncode=1 if outcome == "nonzero" else 0)
    proc.poll.return_value = None
    if outcome == "timeout":
        proc.wait.side_effect = [subprocess.TimeoutExpired("serve", 150), -9]
    popen = MagicMock(return_value=proc)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(os, "killpg", MagicMock(side_effect=ProcessLookupError), raising=False)
    monkeypatch.setattr(lane.suite, "terminate_owned_group", MagicMock())
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", "parent-only")
    log = tmp_path / "engine.log"
    command = [sys.executable, "-P", "-m", "vllm.entrypoints.cli.main", "serve", "model"]
    expected = (nullcontext() if outcome == "normal" else
                pytest.raises(subprocess.TimeoutExpired if outcome == "timeout" else lane.suite.SuiteError))
    with expected, lane.service(log, command, {}) as engine:
        assert engine is proc
        if outcome == "leak":
            log.write_text("nanobind: leaked 4 instances!\n")
    proc.terminate.assert_called_once_with()
    assert "MOONCAKE_CONFIG_PATH" not in popen.call_args.kwargs["env"]


@pytest.mark.parametrize("mode,vendor", [("pd", "vendor-sdk"), ("store", "")])
def test_mooncake_servers_do_not_import_the_checkout(tmp_path, monkeypatch, mode, vendor):
    from types import SimpleNamespace
    from tools import vllm_mooncake_ci as lane

    root = Path(lane.__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    original = os.pathsep.join([str(root), ".", vendor, ""])
    monkeypatch.setenv("PYTHONPATH", original)
    args = SimpleNamespace(model="relative/model", out=tmp_path, devices=["5", "2"],
                           upstream=tmp_path, device="")
    engines = []

    def start(log, command, env):
        if log.stem.startswith("engine-"):
            engines.append((command, env))
        return nullcontext(object())

    monkeypatch.setattr(lane, "service", start)
    monkeypatch.setattr(lane, "free_ports", lambda n: range(8000, 8000 + n))
    monkeypatch.setattr(lane, "ready", lambda *a, **kw: None)
    monkeypatch.setattr(lane, "store_probe", lambda *a: {})
    monkeypatch.setattr(lane.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="{}"))
    lane.phase(args, mode)
    assert len(engines) == 2
    for command, env in engines:
        assert command[:6] == [sys.executable, "-P", "-m", "vllm.entrypoints.cli.main", "serve", args.model]
        assert env.get("PYTHONPATH") == (vendor or None)
    assert os.environ["PYTHONPATH"] == original


@pytest.fixture
def mooncake_lane(tmp_path, monkeypatch):
    from tools import vllm_model_suite as suite
    from tools import vllm_mooncake_ci as lane

    for key in ("HCU_GPU_IDS", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(key, "5,2")
    for key in ("ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["lane", "--devices", "5,2", "--model", str(tmp_path),
        "--upstream", str(tmp_path), "--out", str(tmp_path)])
    monkeypatch.setattr(suite, "_device_arches", lambda env: ["gfx936", "gfx938"])
    monkeypatch.setattr(suite, "_tensor_dtypes", lambda path: [("q.weight", "BF16")])
    return lane


@pytest.mark.parametrize("arches,dtype,declared,allowed", [
    (["gfx936", "gfx938"], "BF16", True, False),
    (["gfx938", "gfx936"], "F8_E4M3", False, False),
    (["gfx938"], "F8_E4M3", False, False),
    (["gfx938", "gfx938"], "F8_E4M3", False, True),
    (["gfx936", "gfx938"], "I8", False, True),
    (["gfx936", "gfx936"], "I32", False, True),
])
def test_mooncake_ci_checks_both_devices_once(
        tmp_path, monkeypatch, mooncake_lane, arches, dtype, declared, allowed):
    from tools import vllm_model_suite as suite

    if declared:
        (tmp_path / "config.json").write_text(json.dumps({
            "text_config": {"quantization_config": {"quant_method": "fp8"}}}))
    probes, reads, phases = [], [], []

    def probe_arches(env):
        probes.append((env["HIP_VISIBLE_DEVICES"], env["CUDA_VISIBLE_DEVICES"]))
        return arches

    def tensors(path):
        reads.append(path)
        return [("q.weight", dtype)]

    def run(args, mode):
        phases.append((mode, args.devices))
        return dict(verdict="PASS")

    monkeypatch.setattr(suite, "_device_arches", probe_arches)
    monkeypatch.setattr(suite, "_tensor_dtypes", tensors)
    monkeypatch.setattr(mooncake_lane, "phase", run)
    assert mooncake_lane.main() == int(not allowed)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert probes == [("5,2", "5,2")]
    assert report["devices"] == [5, 2] and report["architectures"] == arches
    assert len(reads) <= 1
    if allowed:
        assert phases == [("pd", ["5", "2"]), ("store", ["5", "2"])]
        assert reads == [tmp_path]
        assert report["fp8_weights"] is dtype.startswith("F8")
    else:
        assert not phases and report["items"] == {"pd": "FAIL", "store": "FAIL"}
        for mode in report["items"]:
            receipt = json.loads((tmp_path / f"{mode}.json").read_text())
            assert receipt["verdict"] == "FAIL" and receipt["reason"] == report["placement_error"]
        if len(arches) == 2:
            assert "FP8 weights require gfx938" in report["placement_error"]


@pytest.mark.parametrize("key,value", [
    ("HIP_VISIBLE_DEVICES", "2,5"), ("CUDA_VISIBLE_DEVICES", "5,1"),
    ("HCU_GPU_IDS", "0,2"), ("ROCR_VISIBLE_DEVICES", "0,1"), ("GPU_DEVICE_ORDINAL", "0"),
])
def test_mooncake_ci_rejects_ambiguous_devices(tmp_path, monkeypatch, mooncake_lane, key, value):
    monkeypatch.setenv(key, value)
    monkeypatch.setattr(mooncake_lane, "phase", lambda *_: pytest.fail("unexpected launch"))
    assert mooncake_lane.main() == 1
    assert key in json.loads((tmp_path / "summary.json").read_text())["placement_error"]


def test_mooncake_ci_keeps_store_result_if_pd_fails(tmp_path, monkeypatch, mooncake_lane):
    lane = mooncake_lane

    def run(args, mode):
        if mode == "pd":
            raise RuntimeError("prefill unavailable")
        return dict(verdict="PASS")

    monkeypatch.setattr(lane, "phase", run)
    assert lane.main() == 1
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["items"] == {"pd": "FAIL", "store": "PASS"}
    assert report["verdict"] == "FAIL"
