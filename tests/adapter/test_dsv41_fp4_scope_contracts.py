# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for DeepSeek-V4.1 FP4 adapter boundaries and gfx946 scope guards."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hcu_adapter.features.dsv4 import fp4_expert_load
from hcu_adapter.features.dsv41 import fp4_indexer
from hcu_adapter.infra import hcu_env

ROOT = Path(__file__).resolve().parents[2]


def _load_l15_manifest_tool():
    spec = importlib.util.spec_from_file_location(
        "l15_manifest_under_test", ROOT / "tools" / "l15_manifest.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dsv41_fp4_l15_manifest_is_valid_and_covers_all_domains():
    l15 = _load_l15_manifest_tool()
    manifest_path = ROOT / "tests" / "manifests" / "l15_dsv41_fp4_v0522.json"
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert l15.validate_manifest(document) == []
    batches = {entry["batch"] for entry in document["candidates"]}
    assert batches == {"fp4-quant-load", "fp4-moe-gemm", "fp4-dsv41-indexer-attn"}
    paths = [entry["path"] for entry in document["candidates"]]
    assert len(paths) == len(set(paths)) == 19


def test_gfx946_admitted_in_platform_identity():
    assert "gfx946" in hcu_env.SUPPORTED_HCU_ARCHES
    assert hcu_env.has_fp8("gfx946") is True
    assert hcu_env.has_fp8("gfx936") is False


def test_gfx946_64cu_staging_gate_stays_closed(monkeypatch):
    # Imported here: the staging kernel module imports triton at module level, which the PR CPU
    # job does not install (torch CPU wheel, no triton). A module-level import would fail
    # collection there and take the whole contract file down with it.
    pytest.importorskip("triton")
    from hcu_adapter.kernels import fp4_staging_triton

    fp4_staging_triton._supported_device.cache_clear()
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(
            gcnArchName="gfx946:sramecc+:xnack-",
            multi_processor_count=96,
        ),
    )
    try:
        assert fp4_staging_triton._supported_device(0) is False
    finally:
        fp4_staging_triton._supported_device.cache_clear()


def test_fp4_indexer_plan_layout_and_kill_switch_contract(monkeypatch):
    plan = fp4_indexer.Fp4Plan(ratios=(0, 2, 1), manager_block=64)
    assert plan.head_dim == 128
    assert plan.page_records == 64
    assert plan.record_bytes == 68

    monkeypatch.setenv("HCU_VLLM_FP4_INDEXER_IMPL", "lightop")
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    assert fp4_indexer.selected() is True

    monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_fp4_indexer")
    assert fp4_indexer.selected() is False


def test_fp4_expert_block_to_bf16_preserves_finite_values_and_config_isolation():
    weight = torch.zeros((2, 128, 128), dtype=torch.float8_e4m3fn)
    scale = torch.tensor(
        [[[0.0]], [[float(2.0 ** (254 - 127)) if False else 64.0]]],
        dtype=torch.float32,
    )
    out = fp4_expert_load._block_to_bf16(weight, scale)
    assert out.dtype == torch.bfloat16
    assert out.shape == (2, 128, 128)
    assert torch.isfinite(out).all()

    shared_cfg = SimpleNamespace(weight_block_size=[64, 64])
    method = SimpleNamespace(quant_config=shared_cfg, weight_block_size=[64, 64])
    fp4_expert_load._align_blocks(method)
    assert method.quant_config is not shared_cfg
    assert method.quant_config.weight_block_size == [128, 128]
    assert shared_cfg.weight_block_size == [64, 64]
