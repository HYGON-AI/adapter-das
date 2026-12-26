# SPDX-License-Identifier: Apache-2.0
"""A successful HTTP request alone cannot qualify Mooncake."""

from copy import deepcopy
import json
import sys

import pytest

from tools import vllm_mooncake_probe as probe

PROBE = ["probe", "--model", "fixture", "--prefill", "8000", "--decode", "8001",
         "--proxy", "8002"]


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


@pytest.mark.parametrize("options, ports, limit", [
    (["--reference", "8003"], [8003, 8002], 32),
    (["--direct-decode-reference", "--max-tokens", "512"], [8002, 8001], 512),
])
def test_probe_generation_limit_on_both_requests(monkeypatch, counters, options, ports, limit):
    monkeypatch.setattr(sys, "argv", PROBE + options)
    monkeypatch.setattr(probe.secrets, "randbelow", lambda _: 0)
    snapshots = iter(side for pair in counters for side in pair.values())
    calls = []

    def request(url, data=None):
        if url.endswith("/metrics"):
            return json.dumps(next(snapshots))
        calls.append((url, data["max_tokens"]))
        parts = [{"type": "reasoning", "text": "ignored"},
                 {"type": "text", "text": "10"}, {"type": "text", "text": "000"}]
        message = {"content": " 10000 " if len(calls) == 1 else parts}
        return json.dumps({"choices": [{"finish_reason": "stop", "message": message}]})

    monkeypatch.setattr(probe, "request", request)
    monkeypatch.setattr(probe, "metrics", json.loads)
    probe.main()
    assert calls == [(f"http://127.0.0.1:{port}/v1/chat/completions", limit) for port in ports]


@pytest.mark.parametrize("limit", ["0", "-1", "1.5"])
def test_probe_invalid_max_tokens(monkeypatch, capsys, limit):
    monkeypatch.setattr(sys, "argv", PROBE + ["--reference", "8003", "--max-tokens", limit])
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2
    assert "--max-tokens" in capsys.readouterr().err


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
    before = dict.fromkeys(probe.SPEC_COUNTERS, 12)
    after = probe.metrics("""
vllm:spec_decode_num_drafts_total{engine="0"} 8
vllm:spec_decode_num_drafts_total{engine="1"} 6
vllm:spec_decode_num_draft_tokens_total{engine="0"} 18
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 15
""")
    assert probe.speculative_deltas(before, after, 3)[probe.ACCEPTED] == 3


@pytest.mark.parametrize("values", [(0, 0, 0), (1, 2, 2), (1, 3, 4), (1, 3, -1), ()])
def test_speculative_reject_missing_reset_or_inconsistent_evidence(values):
    with pytest.raises(ValueError):
        probe.speculative_deltas(dict.fromkeys(probe.SPEC_COUNTERS, 0),
                                 dict(zip(probe.SPEC_COUNTERS, values)), 3)


def test_mooncake_store_metrics_do_not_count_cached_queries():
    from tools.vllm_mooncake_store_probe import snapshot, changes, verify

    def report(op, status="ok"):
        labels = f'{{engine="0",operation="{op}",status="{status}"}}'
        return (f"vllm:mooncake_store_operation_bytes_total{labels} 1024\n"
                f"vllm:mooncake_store_operation_total{labels} 1\n")

    zero = snapshot("")
    write = changes(zero, snapshot(report("save_put")))
    read = changes(zero, snapshot(report("load_get") +
        'vllm:prompt_tokens_by_source_total{source="external_kv_transfer"} 64\n'))
    assert verify(write, read, "42", "42", "42")["verdict"] == "PASS"
    for invalid in (dict(read, external=0), dict(read, load_get=0), dict(read, errors=1)):
        with pytest.raises(ValueError):
            verify(write, invalid, "42", "42", "42")
    with pytest.raises(ValueError):
        verify(read, read, "42", "42", "42")
    with pytest.raises(ValueError):
        verify(write, read, "42", "42", "24")
    with pytest.raises(ValueError):
        changes(write, zero)
    with pytest.raises(ValueError):
        changes(zero, snapshot(report("save_put", "partial_failure")))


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
