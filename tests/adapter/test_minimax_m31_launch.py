# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import pytest

from hcu_adapter.infra import hcu_config
from hcu_adapter.infra import minimax_m31_launch as launch


@pytest.fixture
def model(tmp_path, monkeypatch):
    root = tmp_path / "MiniMax-M3.1-Flash-Channel-W4A8"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({
        "model_type": "minimax_m3_vl",
        "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
        "text_config": {"num_hidden_layers": 60, "num_local_experts": 128, "hidden_size": 6144},
    }), encoding="utf-8")
    monkeypatch.setattr(launch, "active_role", None)
    monkeypatch.setattr(os, "environ", {"SGLANG_PLUGINS": "hcu_minimax_m31"})
    monkeypatch.setattr(hcu_config, "lookup", lambda k: None)
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda p: p == Path("/dev/kfd") or exists(p))
    return root


def args(model, role):
    common = [
        "sglang", "serve", f"--model-path={model}", "--quantization", "slimquant_w4a8_marlin",
        "--disaggregation-mode", role, "--disaggregation-transfer-backend=mooncake",
        "--moe-a2a-backend", "deepep", "--moe-runner-backend", "deep_gemm",
        "--tp-size", "8", "--ep-size=8", "--kv-cache-dtype", "fp8_e4m3",
        "--speculative-algorithm", "DSPARK", "--speculative-dspark-block-size=7",
    ]
    if role == "prefill":
        return common + ["--enable-prefill-cp", "--attn-cp-size", "8", "--deepep-mode=normal"]
    return common + ["--attn-dp-size=8", "--deepep-mode", "auto"]


def apply(argv):
    launch.apply_launch_defaults(argv, ["python", *argv])


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_defaults_and_overrides(model, role, monkeypatch):
    monkeypatch.setenv("HCU_AITER_AR", "0")
    monkeypatch.setenv("W8A8_SUPPORT_METHODS", "")
    monkeypatch.setattr(hcu_config, "lookup", lambda k: {"HCU_SLIMQUANT": "1"}.get(k))
    apply(args(model, role))
    assert launch.active_role == role
    assert os.environ["HCU_AITER_AR"] == "0"
    assert os.environ["W8A8_SUPPORT_METHODS"] == ""
    assert os.environ["HCU_SLIMQUANT"] == "1"
    assert os.environ["HCU_DEEPEP_BRIDGE"] == "0"
    assert os.environ["HCU_PREFILL_CP"] == ("1" if role == "prefill" else "0")
    assert os.environ["LIGHTOP_PER_TOKEN_INT8_METHOD"] == ("native" if role == "prefill" else "triton")
    assert ("GPU_MAX_HW_QUEUES" in os.environ) == (role == "decode")
    assert ("HCU_MINIMAX_CP_PACK_FP8" in os.environ) == (role == "prefill")
    assert "HIP_VISIBLE_DEVICES" not in os.environ
    assert "ROCSHMEM_ALLOWED_IBV_DEVICES" not in os.environ
    assert "SGLANG_OPT_USE_BF16_ROUTER_GEMM" not in os.environ


@pytest.mark.parametrize("change", [
    ["--disaggregation-mode=none"], ["--disaggregation-transfer-backend=fake"],
    ["--moe-a2a-backend=none"], ["--quantization=fp8"], ["--ep=4"], ["--tp=4"],
    ["--attn-dp-size=1"], ["--deepep-mode=normal"], ["--speculative-algorithm=EAGLE"],
    ["--speculative-dspark-block-size=3"], ["--help"], ["--attn-dp-size=bad"],
])
def test_other_launches_untouched(model, change):
    before = dict(os.environ)
    apply(args(model, "decode") + change)
    assert launch.active_role is None
    assert os.environ == before


@pytest.mark.parametrize("plugins", ["", "hcu", "hcu_minimax_m31, hcu", "other"])
def test_other_plugins_untouched(model, monkeypatch, plugins):
    monkeypatch.setenv("SGLANG_PLUGINS", plugins)
    apply(args(model, "prefill"))
    assert launch.active_role is None
    assert "HCU_PREFILL_CP" not in os.environ


def test_model_identity_and_opt_out(model, monkeypatch):
    monkeypatch.setenv("HCU_MODEL_ENV", "0")
    apply(args(model, "prefill"))
    assert launch.active_role is None
    monkeypatch.delenv("HCU_MODEL_ENV")
    other = model.rename(model.parent / "MiniMax-M3.10-Flash")
    apply(args(other, "prefill"))
    assert launch.active_role is None
    other.rename(model)
    for content in ('{"model_type":"minimax_m3_vl"}', "{}", "[]", "bad"):
        (model / "config.json").write_text(content, encoding="utf-8")
        apply(args(model, "prefill"))
        assert launch.active_role is None
    assert "HCU_PREFILL_CP" not in os.environ
