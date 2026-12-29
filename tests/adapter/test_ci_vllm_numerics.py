# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only negative controls for the three fresh vLLM Engine trials."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ci import feishu_notify as notify
from ci.vllm_numerics_report import MODES, POLICY_NAME, STEPS, complete
from tools import checkpoint_accuracy as accuracy
from tools import vllm_numerics as suite
from tools.vllm_numerics_worker import (
    SWITCH,
    _check_quantization,
    _probe_input,
    effective_config,
    engine_options,
    extract,
)
from tools.vllm_readiness import check_replay


class Tokenizer:
    chat_template = None

    def encode(self, text, **kwargs):
        return [ord(x) % 32 for x in text]


def evidence():
    import torch

    # The same model has a fixed, non-uniform distribution at every step.
    lp = torch.arange(32, dtype=torch.float32).log_softmax(0)
    scores = {i: SimpleNamespace(logprob=lp[i].item()) for i in range(12, 32)}
    cases = accuracy.cases(Tokenizer())
    rows = []
    for batch in cases:
        for case in batch:
            output = SimpleNamespace(
                token_ids=[31] * STEPS, logprobs=[scores] * STEPS, finish_reason="length"
            )
            request = SimpleNamespace(finished=True, prompt_token_ids=case["input_ids"], outputs=[output])
            rows.append(extract(request, case))
    runs = {}
    for mode in MODES:
        on = mode != "0"
        runs[mode] = {
            "mode": mode,
            "enabled": on,
            "vllm": "0.33",
            "arch": "gfx938",
            "rows": deepcopy(rows),
            "dispatch": {"aten::mm": 4},
            "quant_probe": {
                "lightop_hits": int(on),
                "bound": on,
                "fallbacks": {},
                "method_module": "input_quant_fp8.py",
            },
        }
    return cases, runs, lp.expand(STEPS, -1)


def test_teacher_forcing_matches_independent_prefix_steps(tmp_path):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    # A local random checkpoint tests the causal offset and all four positions.
    config = Qwen2Config(
        vocab_size=64, hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
        num_hidden_layers=1, intermediate_size=48, max_position_embeddings=128,
    )
    model = Qwen2ForCausalLM(config).float().eval()
    model.save_pretrained(tmp_path, safe_serialization=True)
    reference = suite.cpu_reference(tmp_path)
    prompt, tokens = [1, 2, 3], [7, 13, 9, 4]
    with torch.inference_mode():
        expected = torch.stack([
            model(input_ids=torch.tensor([prompt + tokens[:i]]), use_cache=False)
            .logits[0, -1].log_softmax(-1)
            for i in range(STEPS)
        ])
    torch.testing.assert_close(reference(prompt, tokens), expected)


def test_extract_rejects_incomplete_and_unrelated_responses():
    case = {"label": "fixed", "input_ids": [1]}
    output = SimpleNamespace(token_ids=[31] * STEPS, logprobs=[], finish_reason="length")
    request = SimpleNamespace(finished=True, prompt_token_ids=[2], outputs=[output])
    with pytest.raises(ValueError, match="mismatched"):
        extract(request, case)
    request.prompt_token_ids = [1]
    with pytest.raises(ValueError, match="missing generated"):
        extract(request, case)
    output.logprobs = [{i: SimpleNamespace(logprob=-4.) for i in range(20)}] * STEPS
    with pytest.raises(ValueError, match="missing top20"):
        extract(request, case)


def test_three_modes_are_isolated(monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    monkeypatch.setenv("HCU_LIGHTOP_PER_TOKEN_FP8", "0")
    for mode in MODES:
        env = suite.worker_env(mode, "5")
        assert env["HIP_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == "5"
        assert env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
        assert env["VLLM_PLUGINS"] == "hcu_adapter"
        if mode == "default":
            assert SWITCH not in env and "HCU_LIGHTOP_PER_TOKEN_FP8" not in env
        else:
            assert env[SWITCH] == mode and env["HCU_LIGHTOP_PER_TOKEN_FP8"] == "1"


def test_diagnostic_options_are_opt_in_and_restricted():
    base = ["--device", "5", "--out", "result"]
    assert engine_options(suite.parse_args(base).requested) == {}
    assert (suite.parse_args(base).model_root / suite.MODEL).as_posix() == (
        "/public/opendas/DL_DATA/llm-models/qwen2.5/Qwen2.5-0.5B-Instruct"
    )
    custom = suite.parse_args(base + ["--model-root", "/model"])
    assert (custom.model_root / suite.MODEL).as_posix() == "/model/qwen2.5/Qwen2.5-0.5B-Instruct"
    for backend, dtype in (("FLASH_ATTN", None), (None, "model"), ("TRITON_ATTN", "float32")):
        args, expected = base.copy(), {}
        if backend:
            args += ["--attention-backend", backend]
            expected["attention_config"] = {"backend": backend}
        if dtype:
            expected["hf_overrides"] = {"head_dtype": dtype}
            args += ["--hf-overrides", json.dumps(expected["hf_overrides"])]
        assert engine_options(suite.parse_args(args).requested) == expected
    with pytest.raises(SystemExit):
        suite.parse_args(base + ["--attention-backend", "FLASHMLA"])
    for text in ("{", "null", "[]", "{}", '{"head_dtype":"float16"}', '{"head_dtype":"model","x":1}'):
        with pytest.raises(SystemExit):
            suite.parse_args(base + ["--hf-overrides", text])


def test_diagnostic_settings_are_observed_and_equal_in_all_engines():
    def layer(name):
        return SimpleNamespace(get_attn_backend=lambda: SimpleNamespace(get_name=lambda: name))

    layers = {"first": layer("FLASH_ATTN"), "last": layer("FLASH_ATTN"), "other": object()}
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype="torch.bfloat16", head_dtype="torch.float32"),
        attention_config=SimpleNamespace(backend=None),
        compilation_config=SimpleNamespace(static_forward_context=layers),
    )
    requested = {"attention_backend": "FLASH_ATTN", "hf_overrides": {"head_dtype": "float32"}}
    with pytest.raises(ValueError, match="measured logits"):
        effective_config(config, ["bfloat16"])
    runs = {
        m: {"requested": dict(requested), "effective": effective_config(config, ["float32"])}
        for m in MODES
    }
    assert suite.checked_config(runs, requested) == {
        "attention_backend": "FLASH_ATTN", "dtype": "bfloat16", "head_dtype": "float32",
    }
    runs["default"]["effective"]["head_dtype"] = "bfloat16"
    with pytest.raises(ValueError, match="inconsistent"):
        suite.checked_config(runs, requested)
    for run in runs.values():
        run["effective"]["head_dtype"] = "bfloat16"
    with pytest.raises(ValueError, match="head_dtype"):
        suite.checked_config(runs, requested)
    requested["hf_overrides"] = {"head_dtype": "model"}
    for run in runs.values():
        run["requested"] = dict(requested)
    assert suite.checked_config(runs, requested)["head_dtype"] == "bfloat16"
    for run in runs.values():
        run["effective"]["attention_backend"] = "TRITON_ATTN"
    with pytest.raises(ValueError, match="attention backend"):
        suite.checked_config(runs, requested)
    for run in runs.values():
        run["effective"]["dtype"] = "float32"
    with pytest.raises(ValueError, match="BF16"):
        suite.checked_config(runs, requested)
    layers["last"] = layer("TRITON_ATTN")
    with pytest.raises(ValueError, match="single active"):
        effective_config(config, ["float32"])


def test_accuracy_and_provider_can_fail_independently():
    cases, runs, ref = evidence()
    items, metrics, _ = suite.evaluate(cases, runs, lambda p, t: ref)
    assert set(items.values()) == {"PASS"}
    assert metrics["0"]["matches"] == 24
    # Shift the sampled token's logprob but keep the same greedy answer.
    runs["1"]["rows"][2]["top20"][1][0] = (-0.8, 31)
    runs["default"]["quant_probe"]["lightop_hits"] = 0
    items, metrics, detail = suite.evaluate(cases, runs, lambda p, t: ref)
    assert metrics["1"]["worst_tv"] == {"label": "context-512", "step": 2}
    assert metrics["0"]["worst_tv"] == {"label": "short-en", "step": 1}
    old = accuracy.compare_top20(ref, runs["1"]["rows"][2]["top20"], include_tv=True)
    assert {key: detail["1"]["rows"][2][key] for key in old} == pytest.approx(old)
    assert {k for k, v in items.items() if v == "FAIL"} == {"fp32-1", "provider-default"}
    assert detail["1"]["decision"]["maxima"]["max_logprob_error"] > 0.15
    assert detail["1"]["first_difference_vs_off"]["context-512"] is None


def test_common_tail_drift_keeps_v1_failure_and_warns_without_hiding_switch_regression():
    cases, runs, ref = evidence()
    for run in runs.values():
        last = run["rows"][0]["top20"][0]
        lp, token = last[-1]
        last[-1] = (lp - 0.7, token)
    items, metrics, details = suite.evaluate(cases, runs, lambda p, t: ref)
    assert set(items.values()) == {"PASS"}
    assert not details["0"]["v1"]["passed"]
    assert metrics["1"]["maxima"]["max_top20_tail_tv"] < 1e-6
    report = {"policy": POLICY_NAME, "items": items, "metrics": metrics, "verdict": "PASS"}
    needs = {"vllm-numerics": {"result": "success", "outputs": {"summary": json.dumps(report)}}}
    states = notify.job_results(needs)
    assert notify.overall(states, needs)[1] == "orange"
    assert notify.overall({**states, "l2": "failure"}, needs)[1] == "red"
    assert complete(report)
    metrics["1"]["v1"] = "PASS"
    assert not complete(report)
    runs["1"]["rows"][0]["top20"][0][-1] = (lp - 1, token)
    items, _, details = suite.evaluate(cases, runs, lambda p, t: ref)
    assert items["fp32-1"] == "FAIL"
    assert details["1"]["decision"]["maxima"]["max_switch_logprob_error"] == pytest.approx(0.3)


def test_probability_drift_cannot_pass_on_top1_and_jsd_alone():
    import math

    cases, runs, ref = evidence()
    # Transfer 2.1 percentage points without changing the winner or the tail.
    for run in runs.values():
        top = run["rows"][0]["top20"][0]
        for i, delta in enumerate((-0.021, 0.021)):
            lp, token = top[i]
            top[i] = (math.log(math.exp(lp) + delta), token)
    items, metrics, details = suite.evaluate(cases, runs, lambda p, t: ref)
    assert metrics["1"]["matches"] == 24
    assert metrics["1"]["jsd"] < accuracy.POLICY["max_top20_tail_jsd"]
    assert metrics["1"]["maxima"]["max_top20_tail_tv"] == pytest.approx(0.021, abs=1e-6)
    assert details["1"]["v1"]["passed"]
    assert all(items[f"fp32-{mode}"] == "FAIL" for mode in MODES)


def test_total_variation_includes_unreported_mass_and_preserves_default_api():
    import math

    import torch

    ref = torch.full((1, 25), 0.04, dtype=torch.float64).log()
    top = [[(math.log(0.039), i) for i in range(20)]]
    assert "max_top20_tail_tv" not in accuracy.compare_top20(ref, top)
    result = accuracy.compare_top20(ref, top, include_tv=True)
    # Head loses 0.02, tail gains 0.02. Omitting the tail would report 0.01.
    assert result["max_top20_tail_tv"] == pytest.approx(0.02)
    limits = suite.LIMITS
    maxima = dict.fromkeys(limits, 0.0)
    maxima["max_top20_tail_tv"] = 0.02
    assert suite.passes(maxima, limits)
    maxima["max_top20_tail_tv"] = math.nextafter(0.02, 1)
    assert not suite.passes(maxima, limits)


def test_switch_error_aligns_ids_and_stops_after_first_divergence():
    off = {"token_ids": [1, 1], "top20": [[(-0.7, 1), (-0.7, 2)], [(-0.1, 1), (-5., 3)]]}
    on = {"token_ids": [2, 1], "top20": [[(-0.7, 2), (-0.7, 1)], [(-0.1, 1), (-8., 3)]]}
    assert suite.switch_error(off, on) == 0
    on = deepcopy(off)
    off["top20"][0] = [(-0.1, 1), (-4., 2)]
    on["top20"][0] = [(-0.1, 1), (-4., 3)]
    assert suite.switch_error(off, on) == 0
    on["top20"][0] = [(-0.1, 1), (-4.5, 3)]
    assert suite.switch_error(off, on) == suite.switch_error(on, off) == 0.5


def test_actual_prefix_and_first_divergence():
    cases, runs, ref = evidence()
    changed = runs["1"]["rows"][0]
    changed["token_ids"][1] = 30
    row = changed["top20"][1]
    row[0], row[1] = (row[0][0], 30), (row[1][0], 31)
    seen = []

    def reference(prompt, tokens):
        seen.append((prompt, tokens))
        return ref

    items, _, details = suite.evaluate(cases, runs, reference)
    assert seen[6] == (cases[0][0]["input_ids"], [31, 30, 31, 31])
    assert details["1"]["first_difference_vs_off"]["short-en"] == 1
    assert details["1"]["rows"][0]["first_top1_difference"] == 1
    assert items["fp32-1"] == "FAIL"


def test_no_credit_for_missing_stale_or_malformed_evidence():
    cases, runs, ref = evidence()
    for change in ("missing-mode", "wrong-mode", "short", "stale", "top19", "nan"):
        bad = deepcopy(runs)
        row = bad["1"]["rows"][0]
        if change == "missing-mode":
            del bad["default"]
        elif change == "wrong-mode":
            bad["1"]["mode"] = "0"
        elif change == "short":
            bad["1"]["rows"].pop()
        elif change == "stale":
            row["label"] = "changed-2048"
        elif change == "top19":
            row["top20"][0].pop()
        else:
            row["top20"][0][0] = (float("nan"), 31)
        with pytest.raises(ValueError):
            suite.evaluate(cases, bad, lambda p, t: ref)


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e4m3fnuz"])
def test_quant_probe_requires_platform_dtype_and_per_row_scales(dtype):
    import torch

    dtype = getattr(torch, dtype)
    limit = torch.finfo(dtype).max
    floor = 1 / (limit * 512)
    fp8 = SimpleNamespace(_FP8_DTYPE=dtype, _FP8_MAX=limit, _FP8_MIN_SCALING_FACTOR=floor)
    x = _probe_input("cpu")
    scales = torch.tensor([[0.5], [1.0], [2.0]]) / limit
    q = (x.float() / scales).to(dtype)
    _check_quantization(x, q, scales, fp8)

    broadcast = scales.max().expand_as(scales).clone()
    global_q = (x.float() / broadcast).to(dtype)
    # The original reconstruction-only test accepts this per-tensor result.
    torch.testing.assert_close(global_q.float() * broadcast, x.float(), atol=0.002, rtol=0.07)
    with pytest.raises(AssertionError):
        _check_quantization(x, global_q, broadcast, fp8)
    with pytest.raises(AssertionError):
        _check_quantization(x, (-q.float()).to(dtype), -scales, fp8)
    with pytest.raises(AssertionError):
        _check_quantization(x, q.float()[[1, 0, 2]].to(dtype), scales, fp8)
    with pytest.raises(ValueError, match="expected"):
        _check_quantization(x, q.float().to(torch.float8_e5m2), scales, fp8)

    zeros = torch.zeros_like(x)
    _check_quantization(zeros, zeros.to(dtype), torch.full_like(scales, floor), fp8)


def test_switch_off_leak_and_silent_fallback_are_rejected():
    _, runs, _ = evidence()
    runs["0"]["quant_probe"]["lightop_hits"] = 1
    runs["1"]["quant_probe"]["fallbacks"] = {"exception": 1}
    runs["default"]["dispatch"] = {}
    for record in runs.values():
        assert not suite.check_provider(record)


def test_card_does_not_accept_partial_evidence():
    cases, runs, ref = evidence()
    items, metrics, _ = suite.evaluate(cases, runs, lambda p, t: ref)
    good = {"policy": POLICY_NAME, "items": items, "metrics": metrics, "verdict": "PASS"}
    for change in ("none", "missing", "bad-count", "no-op", "leak", "nan", "over-limit",
                   "policy", "missing-tv", "tv", "switch"):
        report = deepcopy(good)
        if change == "policy":
            del report["policy"]
        if change == "missing-tv":
            del report["metrics"]["1"]["maxima"]["max_top20_tail_tv"]
        if change == "tv":
            report["metrics"]["1"]["maxima"]["max_top20_tail_tv"] = 0.020001
        if change == "switch":
            report["metrics"]["1"]["maxima"]["max_switch_logprob_error"] = 0.151
        if change == "missing":
            del report["items"]["provider-0"]
        if change == "bad-count":
            report["metrics"]["default"]["positions"] = 23
        if change == "no-op":
            report["metrics"]["1"]["operators"] = 0
        if change == "leak":
            report["metrics"]["0"]["hits"] = 1
        if change == "over-limit":
            report["metrics"]["default"]["jsd"] = 0.1
        if change == "nan":
            report["metrics"]["1"]["jsd"] = float("nan")
        needs = {"vllm-numerics": {"result": "success", "outputs": {"summary": json.dumps(report)}}}
        states = notify.job_results(needs)
        status = notify.overall(states, needs)
        assert complete(report) == (change == "none")
        assert status[1] == ("green" if change == "none" else "red")
        card = json.dumps(notify.build_card(needs, states, *status), ensure_ascii=False)
        if change == "none":
            assert card.count("FP32 Top1 24/24") == 3
            assert "最大 JSD" in card


def test_capture_alone_or_identical_stale_modes_cannot_pass():
    outputs = [[t] * 4 for t in (1, 2, 3, 4, 3, 2, 1)]
    assert check_replay(outputs, [3] * 5, True, 32)
    assert check_replay(outputs, [0] * 5, False, 32)
    assert not check_replay(outputs, [3, 0, 3, 3, 3], True, 32)
    for index in (3, 4, 5, 6):
        bad = deepcopy(outputs)
        bad[index] = outputs[0] if index == 3 else outputs[3]
        for graph in (False, True):
            assert not check_replay(bad, [int(graph)] * 5, graph, 32)
