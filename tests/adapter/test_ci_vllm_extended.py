# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for optional HCU jobs. No GPU or framework import."""

from copy import deepcopy
from itertools import count
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import vllm_observation as obs
from tools.vllm_extended_report import summarize
from tools.vllm_readiness import FAMILIES, config


def test_readiness_requires_both_modes_and_identical_outputs(tmp_path):
    for family in FAMILIES:
        for mode in ("eager", "graph"):
            result = dict(family=family, mode=mode, verdict="PASS", config=config(family),
                          vllm="0.33.0", captures=int(mode == "graph"),
                          replays=[3 if mode == "graph" else 0] * 5,
                          token_ids=[[t] * 4 for t in (1, 2, 3, 4, 3, 2, 1)])
            (tmp_path / f"{family}-{mode}.json").write_text(json.dumps(result))
    assert summarize("vllm-readiness", tmp_path)["verdict"] == "PASS"
    path = tmp_path / "hybrid-graph.json"
    for change in (dict(replays=[3, 3, 0, 3, 3]), dict(captures=0), dict(token_ids=[[2]]), dict(mode="eager"),
                   dict(verdict="FAIL"), dict(config={}), dict(vllm="0.34")):
        path.write_text(json.dumps({**result, **change}))
        assert summarize("vllm-readiness", tmp_path)["items"]["hybrid"] == "FAIL"
    path.unlink()
    assert summarize("vllm-readiness", tmp_path)["verdict"] == "FAIL"


def test_no_missing_rank_or_precision_can_pass(tmp_path):
    for master in ("0", "1"):
        directory = tmp_path / f"comm-{master}"
        directory.mkdir()
        for rank in (0, 1):
            path = directory / f"rank-{rank}.json"
            result = dict(master=master, rank=rank, verdict="PASS", collectives="PASS",
                          max_abs_error=dict.fromkeys(("bf16-8", "bf16-3", "fp8-8", "fp8-3"), 0.))
            if master == "1":
                result["dcp_mtp_max_abs_error"] = {
                    f"{s}-{r}": 0.002 for s in (0, 16) for r in range(4)
                }
            path.write_text(json.dumps(result))
    assert summarize("vllm-comm", tmp_path)["verdict"] == "PASS"
    for bad in ("", "[]", json.dumps({**result, "max_abs_error": {}}),
                json.dumps({**result, "rank": 0}), json.dumps({**result, "master": "0"})):
        path.write_text(bad)
        assert summarize("vllm-comm", tmp_path)["verdict"] == "FAIL"
    dcp = result.pop("dcp_mtp_max_abs_error")
    path.write_text(json.dumps(result))
    assert summarize("vllm-comm", tmp_path)["verdict"] == "FAIL"
    for bad in ({}, {**dcp, "16-1": 0.1}, {**dcp, "0-3": False}):
        path.write_text(json.dumps({**result, "dcp_mtp_max_abs_error": bad}))
        assert summarize("vllm-comm", tmp_path)["verdict"] == "FAIL"


def test_observation_uses_lengths_and_fixed_question_set():
    def ask(prompt):
        if prompt.startswith("Compute"):
            answer = next(value for expr, value in obs.QUESTIONS if expr in prompt)
        else:
            answer = prompt.split()[-1].rstrip(".")
        return answer, {"prompt_tokens": len(prompt), "completion_tokens": 3}

    observation = obs.observe(ask)
    assert observation["correct"] == observation["total"] == 8
    for rows in observation["samples"].values():
        assert len(rows) == 6 and all(row["correct"] for row in rows)
    observation["median_ms"] = dict(short=20, long=30)
    for key, rows in observation["samples"].items():
        for row in rows:
            row["ms"] = observation["median_ms"][key]
    base = dict(id="q25", model_config_sha256="abc", model_path="/model",
                devices=[0], observation=observation, verdict="PASS")
    new = deepcopy(base)
    new["observation"]["median_ms"]["short"] = 10
    for row in new["observation"]["samples"]["short"]:
        row["ms"] = 10
    new["observation"]["samples"]["long"][0]["completion_tokens"] += 1
    new["observation"]["answers"][1] = "wrong"
    new["observation"]["correct"] -= 1
    result = obs.compare(base, new)
    assert result["correct_delta"] == -1 and result["changed_answers"] == [1]
    assert result["latency_ratio"] == {"short": 0.5, "long": "incomparable-token-counts"}
    with pytest.raises(ValueError):
        obs.compare(dict(base, model_config_sha256="other"), new)
    with pytest.raises(ValueError):
        obs.compare(dict(base, verdict="FAIL"), new)
    with pytest.raises(ValueError):
        obs.observe(lambda _: ("0", dict(prompt_tokens=1, completion_tokens=1)))


def test_manual_jobs_keep_reserved_device_policy():
    root = Path(__file__).resolve().parents[2]
    workflow = (root / ".github/workflows/pr-hcu-test.yml").read_text(encoding="utf-8")
    reusable = (root / ".github/workflows/vllm-validation.yml").read_text(encoding="utf-8")
    assert "ref: ${{ needs.build.outputs.source_commit }}" in workflow.split("  vllm-lane:")[1].split("  vllm-l15:")[0]
    assert "BUILT_TREE" in workflow and "BUILT_COMMIT" in workflow
    assert 'bash ci/vllm_validation_install.sh "$WHEEL_DIR" "$BUILT_TREE"' in workflow
    assert "SUITE" in reusable and '[[ -n "$WHEEL_DIR" && -n "$SOURCE_TREE"' in reusable
    assert "!startsWith(inputs.lane, 'vllm')" in workflow
    assert "inputs.suite == 'vllm-comm') && '0,1'" in reusable
    assert reusable.index("vllm_validation_install.sh") < reusable.index("bash ci/vllm_extended.sh")
    script = (root / "ci/vllm_extended.sh").read_text(encoding="utf-8")
    for name in ("vllm-comm", "vllm-readiness", "vllm-observe", "vllm-numerics"):
        assert name in workflow and name + ")" in script
    assert 'tools.hcu_ci_preflight --devices "$HCU_GPU_IDS"' in script
    assert "for family in " + " ".join(FAMILIES) in script


def test_gsm8k_100_preserves_misses_and_truncations(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text("".join(json.dumps({"question": str(i), "answer": "#### 1,000"}) + "\n"
                            for i in range(101)))

    def complete(prompt):
        index = int(prompt.splitlines()[0])
        assert 0 <= index < 100
        return {"text": {0: "#### 1", 1: "unknown", 2: "#### 1,000"}.get(
            index, "#### 9</think> 1,000 is 1000"),
            "finish_reason": "length" if index == 3 else "stop"}

    result = obs.gsm8k(path, complete)
    assert result["total"] == 100 and result["correct"] == 97
    assert result["truncated"] == result["unparsed"] == 1
    assert result["misses"] == [0, 1, 3]
    path.write_text("{}\n")
    with pytest.raises(ValueError):
        obs.gsm8k(path, complete)


def test_observation_failure_is_visible_even_when_l2_passes(tmp_path, monkeypatch):
    from tools import vllm_model_suite as models

    monkeypatch.setattr(models.importlib.metadata, "version", lambda name: "stub")
    monkeypatch.setattr(models, "run_case", lambda *args, **kwargs: dict(
        verdict="PASS", gates=dict.fromkeys(models.GATES, "PASS"),
        observation={}, observation_error="baseline mismatch"))
    assert models.main(["--observe", "--out", str(tmp_path), "q25-05b"]) == 1
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["verdict"] == "FAIL"
    assert summary["observations"] == {"q25-05b": "FAIL"}
    assert summary["items"] == {"q25-05b": "PASS"}


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("rows", [3, 8])
@pytest.mark.parametrize("fp8", [False, True])
def test_deepep_roundtrip_rejects_permutations_and_wrong_weights(rank, rows, fp8):
    import torch
    from tools import vllm_comm as comm

    class Buffer:
        fault = None

        def low_latency_dispatch(self, x, ids, capacity, experts, **kwargs):
            assert kwargs["use_fp8"] == fp8
            assert ids.tolist() == [[i, i + 8] for i in range(rows)]
            counts = torch.tensor([2] * rows + [0] * (8 - rows))
            payload = (x.clone(), torch.ones(rows, 32)) if fp8 else x.clone()
            return payload, counts, None, None, lambda: None

        def low_latency_combine(self, rx, ids, weights, handle, *, out, **kwargs):
            # Simulate both destinations from the local expert's signed result.
            first = rx if rank == 0 else -rx
            if self.fault == "weights":
                weights = weights.flip(1)
            out.copy_(first * weights[:, :1] - first * weights[:, 1:])
            if self.fault == "rows":
                out.copy_(out.flip(0))
            if self.fault == "channels":
                out.copy_(out.flip(1))
            if self.fault == "rank":
                out.copy_(comm._probe_tokens(1 - rank, rows, 4096, "cpu", fp8=fp8) * 0.5)
            return out, None, lambda: None

    buf = Buffer()
    x = comm._probe_tokens(rank, rows, 4096, "cpu", fp8=fp8)
    assert comm._roundtrip_case(buf, x, rank, 64, 16, fp8) == 0
    for fault in ("rows", "channels", "rank", "weights"):
        buf.fault = fault
        with pytest.raises(AssertionError):
            comm._roundtrip_case(buf, x, rank, 64, 16, fp8)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("master", ["0", "1"])
def test_deepep_reused_buffer_rejects_stale_batches_and_shifted_scales(monkeypatch, rank, master):
    import sys
    import torch
    from tools import vllm_comm as comm

    class Buffer:
        def __init__(self, *args, **kwargs):
            self.outputs = {}

        get_low_latency_rdma_size_hint = staticmethod(lambda *args, **kwargs: 1)

        def clean_low_latency_buffer(self, *args, **kwargs):
            pass

        def destroy(self):
            pass

        def low_latency_dispatch(self, x, ids, topk_weight, capacity, experts, quant_type=0, **kwargs):
            rows = len(x)
            assert topk_weight.tolist() == [[0.75, 0.25]] * rows
            assert quant_type in (0, 2)
            payload = x.clone()
            if quant_type:
                grouped = x.float().view(rows, -1, 128)
                dtype = torch.float8_e4m3fnuz
                scales = grouped.abs().amax(dim=-1) / torch.finfo(dtype).max
                q = (grouped / scales.unsqueeze(-1)).to(dtype).view_as(x)
                if fault == "scale":
                    scales = scales.roll(1, -1)
                elif fault == "scale4" and rows == 3:
                    scales = scales.roll(4, -1)
                payload = (q, scales)
            counts = torch.tensor([2] * rows + [0] * (8 - rows))
            return payload, counts, bool(quant_type), None, lambda: None

        def low_latency_combine(self, rx, ids, weights, fp8, *, out, **kwargs):
            rows = len(rx)
            first = rx if rank == 0 else -rx
            out.copy_(first * weights[:, :1] - first * weights[:, 1:])
            if fault == ("fp8-batch" if fp8 else "bf16-batch") and rows == 3:
                out.copy_(self.outputs[fp8, 8][:3])
            if fault == "precision" and fp8:
                out.copy_(self.outputs[False, rows])
            self.outputs[fp8, rows] = out.clone()
            return out, None, lambda: None

    # Keep the real signature bridge, four-case loop and per-run buffer lifetime.
    probe = comm._probe_tokens

    def cpu_tokens(rank, rows, hidden, device, **kwargs):
        return probe(rank, rows, hidden, "cpu", **kwargs)

    monkeypatch.setenv("HCU_DEEPEP_BRIDGE", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setitem(sys.modules, "deep_ep", SimpleNamespace(Buffer=Buffer))
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(comm, "_probe_tokens", cpu_tokens)
    fault = None
    assert comm.deep_ep_roundtrip(rank) == dict.fromkeys(("bf16-8", "bf16-3", "fp8-8", "fp8-3"), 0.)
    for fault in ("bf16-batch", "fp8-batch", "precision", "scale", "scale4"):
        with pytest.raises(AssertionError, match="Mismatched elements"):
            comm.deep_ep_roundtrip(rank)


@pytest.fixture
def observation_record(monkeypatch):
    # A no-op mock can complete within one clock tick on Windows.
    ticks = count(step=0.025)
    monkeypatch.setattr(obs, "time", SimpleNamespace(monotonic=ticks.__next__))
    return dict(id="q25", model_config_sha256="abc", model_path="/model",
                devices=[0], verdict="PASS", observation=obs.observe(
                    lambda _: ("42", {"prompt_tokens": 3000, "completion_tokens": 1})))


def test_observation_rejects_partial_records_on_either_side(observation_record):
    record = observation_record
    assert obs.compare(record, record)["latency_ratio"] == {"short": 1, "long": 1}
    for mutate in (
        lambda r: r.update(observation_error="missing dataset"),
        lambda r: r["observation"]["answers"].clear(),
        lambda r: r["observation"]["samples"]["short"].pop(),
        lambda r: r["observation"]["samples"]["long"].pop(),
        lambda r: r["observation"]["samples"]["long"][0].pop("ms"),
        lambda r: r["observation"]["median_ms"].update(short=float("nan")),
    ):
        bad = deepcopy(record)
        mutate(bad)
        for args in ((bad, record), (record, bad)):
            with pytest.raises(ValueError):
                obs.compare(*args)


def test_gsm8k_comparison_requires_complete_paired_results(tmp_path, observation_record):
    path = tmp_path / "gsm8k.jsonl"
    path.write_text((json.dumps({"question": "cost?", "answer": "#### -1,234.50"}) + "\n") * 100)
    gsm = obs.gsm8k(path, lambda _: {"text": "total = -1,234.50.", "finish_reason": "stop"})
    assert gsm["correct"] == 100
    base = observation_record
    full = deepcopy(base)
    full["observation"]["gsm8k"] = gsm
    assert obs.compare(full, full)["gsm8k_delta"] == 0
    for args in ((base, full), (full, base)):
        with pytest.raises(ValueError, match="GSM8K"):
            obs.compare(*args)
    for change in (dict(total=99), dict(statuses=gsm["statuses"][:-1]),
                   dict(misses=[1]), dict(correct=99), dict(unparsed=1)):
        bad = deepcopy(full)
        bad["observation"]["gsm8k"].update(change)
        for args in ((bad, full), (full, bad)):
            with pytest.raises(ValueError, match="GSM8K"):
                obs.compare(*args)
