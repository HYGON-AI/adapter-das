# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Offline contracts for the unified vLLM 0.36 HCU Humming bridge."""
from __future__ import annotations

import importlib.machinery
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hcu_adapter.bridges import vllm as vllm_bridge
from hcu_adapter.bridges import vllm_humming as bridge
from hcu_adapter.infra import registry
from hcu_adapter.kernels import humming_dtk as provider


def _make_fake_env(monkeypatch, tmp_path: Path, arch: str):
    pkg = tmp_path / "humming"
    (pkg / "ops").mkdir(parents=True, exist_ok=True)
    (pkg / "forward.py").write_text("", encoding="utf-8")
    (pkg / "transform.py").write_text("", encoding="utf-8")
    spec = importlib.machinery.ModuleSpec("humming", loader=None, is_package=True)
    spec.submodule_search_locations = [str(pkg)]
    monkeypatch.setattr(provider.importlib.util, "find_spec", lambda n: spec if n == "humming" else None)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)

    calls = []

    def register_linear_kernel(kernel_class, platform, kernel_type="mp"):
        calls.append((kernel_class, platform, kernel_type))

    class _BaseLinear:
        @classmethod
        def is_supported(cls, compute_capability=None):
            return False, "CUDA only"

        def process_weights_after_loading(self, layer):
            return "orig"

        @classmethod
        def executed_activation_key(cls, activation_quant_key):
            return None

    class HummingInt8LinearKernel(_BaseLinear):
        pass

    class HummingFp8LinearKernel(_BaseLinear):
        pass

    class HummingMxfp8LinearKernel(_BaseLinear):
        pass

    class HummingMxFp4LinearKernel(_BaseLinear):
        pass

    class HummingLinearKernel:
        @classmethod
        def can_implement(cls, c):
            return False, "CUDA only"

    class HummingExpertsBase:
        @staticmethod
        def _supports_current_device():
            return False

        @staticmethod
        def _supports_quant_scheme(weight_key, activation_key):
            return True

    def get_humming_moe_gemm_type(moe_config=None):
        return "indexed"

    linear_pkg = SimpleNamespace(register_linear_kernel=register_linear_kernel)
    platform_obj = SimpleNamespace(is_rocm=lambda: True, is_cuda=lambda: False)
    platforms_mod = SimpleNamespace(
        PlatformEnum=SimpleNamespace(ROCM="rocm"),
        current_platform=platform_obj,
    )
    linear_utils_mod = SimpleNamespace(
        apply_humming_linear=lambda *a, **kw: "orig-apply",
        get_live_param=lambda layer, name: getattr(layer, name, None),
    )
    schema_mod = SimpleNamespace(
        check_and_fallback_input_schema=lambda *a, **kw: "orig-schema",
    )
    humming_utils_pkg = SimpleNamespace(
        apply_humming_linear=linear_utils_mod.apply_humming_linear,
        check_and_fallback_input_schema=schema_mod.check_and_fallback_input_schema,
    )
    moe_mod = SimpleNamespace(
        HummingExpertsBase=HummingExpertsBase,
        get_humming_moe_gemm_type=get_humming_moe_gemm_type,
        moe_permute_unpermute_supported=lambda: False,
    )
    ptx_expr = '[](float x) { asm("ex2.approx.ftz.f32"); }'
    act_mod = SimpleNamespace(
        _EXP_FTZ=ptx_expr,
        get_humming_activation=lambda act, cfg=None: {
            "activation_type": "binary_split",
            "activation_impl": f"(__fdividef(a, 1.f + {ptx_expr}(-a))) * b",
        },
    )
    modules = {
        "vllm.model_executor.kernels.linear": linear_pkg,
        "vllm.platforms": platforms_mod,
        "vllm.model_executor.kernels.linear.int8.humming": SimpleNamespace(
            HummingInt8LinearKernel=HummingInt8LinearKernel
        ),
        "vllm.model_executor.kernels.linear.fp8.humming": SimpleNamespace(
            HummingFp8LinearKernel=HummingFp8LinearKernel
        ),
        "vllm.model_executor.kernels.linear.mixed_precision.humming": SimpleNamespace(
            HummingLinearKernel=HummingLinearKernel
        ),
        "vllm.model_executor.kernels.linear.mxfp8.humming": SimpleNamespace(
            HummingMxfp8LinearKernel=HummingMxfp8LinearKernel
        ),
        "vllm.model_executor.kernels.linear.mxfp4.humming": SimpleNamespace(
            HummingMxFp4LinearKernel=HummingMxFp4LinearKernel
        ),
        "vllm.model_executor.layers.quantization.utils.humming": humming_utils_pkg,
        "vllm.model_executor.layers.quantization.utils.humming.linear": linear_utils_mod,
        "vllm.model_executor.layers.quantization.utils.humming.schema": schema_mod,
        "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe": moe_mod,
        "vllm.model_executor.layers.quantization.utils.humming.activation": act_mod,
    }
    monkeypatch.setattr(bridge, "import_module", modules.__getitem__)
    monkeypatch.setattr(bridge, "_native_moe_permute_available", lambda: False)
    monkeypatch.setattr(vllm_bridge, "detect_hcu", lambda: vllm_bridge.HcuDetection(True, arch, ""))
    import sys
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms_mod)
    vllm_utils_humming = SimpleNamespace(HummingInputSchema=SimpleNamespace)
    vllm_utils = SimpleNamespace(humming=vllm_utils_humming)
    monkeypatch.setitem(sys.modules, "vllm.utils", vllm_utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.humming", vllm_utils_humming)
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(envs=SimpleNamespace(VLLM_HUMMING_MOE_GEMM_TYPE=None), utils=vllm_utils),
    )
    records = []
    monkeypatch.setattr(registry, "register", lambda **kw: records.append(kw))
    return modules, calls, records


def test_install_gfx938_registers_all_linear_and_moe_seams_once(monkeypatch, tmp_path):
    modules, calls, records = _make_fake_env(monkeypatch, tmp_path, "gfx938")
    assert bridge.install() is True
    assert bridge.install() is False  # idempotent

    registered_types = [t for _, p, t in calls if p == "rocm"]
    assert registered_types == ["int8", "mp", "mxfp8", "mxfp4", "fp8", "fp8_block"]
    assert len(records) == 1 and records[0]["op"] == "vllm_humming"

    int8_cls = modules["vllm.model_executor.kernels.linear.int8.humming"].HummingInt8LinearKernel
    fp8_cls = modules["vllm.model_executor.kernels.linear.fp8.humming"].HummingFp8LinearKernel
    mp_cls = modules["vllm.model_executor.kernels.linear.mixed_precision.humming"].HummingLinearKernel
    moe_mod = modules["vllm.model_executor.layers.fused_moe.experts.fused_humming_moe"]

    assert int8_cls.is_supported() == (True, None)
    assert fp8_cls.is_supported() == (True, None)
    assert mp_cls.can_implement(SimpleNamespace(act_type=torch.int8)) == (True, None)
    assert mp_cls.can_implement(SimpleNamespace(act_type=torch.float8_e4m3fn)) == (True, None)
    assert moe_mod.HummingExpertsBase._supports_current_device() is True
    assert moe_mod.moe_permute_unpermute_supported() is True

    batched_cfg = SimpleNamespace(
        activation_format=SimpleNamespace(is_batched=True),
        moe_parallel_config=SimpleNamespace(use_ep=True),
    )
    ep_cfg = SimpleNamespace(
        activation_format=SimpleNamespace(is_batched=False),
        moe_parallel_config=SimpleNamespace(use_ep=True),
    )
    tp_cfg = SimpleNamespace(
        activation_format=SimpleNamespace(is_batched=False),
        moe_parallel_config=SimpleNamespace(use_ep=False),
    )
    assert moe_mod.get_humming_moe_gemm_type(batched_cfg) == "grouped_masked"
    assert moe_mod.get_humming_moe_gemm_type(ep_cfg) == "grouped_contiguous"
    assert moe_mod.get_humming_moe_gemm_type(tp_cfg) == "indexed"
    act_mod = modules["vllm.model_executor.layers.quantization.utils.humming.activation"]
    act_res = act_mod.get_humming_activation("silu")
    assert "__expf" in act_res["activation_impl"]
    assert "ex2.approx" not in act_res["activation_impl"]


def test_install_gfx936_blocks_fp8_weights_in_linear_and_moe(monkeypatch, tmp_path):
    modules, calls, _ = _make_fake_env(monkeypatch, tmp_path, "gfx936")
    assert bridge.install() is True

    registered_types = [t for _, _, t in calls]
    assert "fp8" not in registered_types
    assert "fp8_block" not in registered_types
    assert registered_types == ["int8", "mp", "mxfp8", "mxfp4"]

    mp_cls = modules["vllm.model_executor.kernels.linear.mixed_precision.humming"].HummingLinearKernel
    assert mp_cls.can_implement(SimpleNamespace(act_type=torch.int8)) == (True, None)
    ok_fp8, reason = mp_cls.can_implement(SimpleNamespace(act_type=torch.float8_e4m3fn))
    assert ok_fp8 is False and "gfx936" in reason

    moe_mod = modules["vllm.model_executor.layers.fused_moe.experts.fused_humming_moe"]
    fp8_key = SimpleNamespace(dtype=torch.float8_e4m3fn, scale=SimpleNamespace(dtype=torch.float32, group_shape=SimpleNamespace(col=-1)))
    mxfp8_key = SimpleNamespace(dtype=torch.float8_e4m3fn, scale=SimpleNamespace(dtype=torch.uint8, group_shape=SimpleNamespace(col=32)))
    int8_key = SimpleNamespace(dtype=torch.int8, scale=SimpleNamespace(dtype=torch.float32, group_shape=SimpleNamespace(col=-1)))
    assert moe_mod.HummingExpertsBase._supports_quant_scheme(fp8_key, None) is False
    assert moe_mod.HummingExpertsBase._supports_quant_scheme(mxfp8_key, None) is True
    assert moe_mod.HummingExpertsBase._supports_quant_scheme(int8_key, None) is True


def test_master_switch_and_missing_package_skip_cleanly(monkeypatch, tmp_path):
    _, calls, records = _make_fake_env(monkeypatch, tmp_path, "gfx938")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert bridge.install() is False
    assert calls == [] and records == []

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setattr(provider.importlib.util, "find_spec", lambda n: None)
    assert bridge.install() is False
    assert calls == [] and records == []


def test_hcu_moe_permute_and_unpermute_roundtrip_with_expert_map():
    # 4 tokens, topk=2, global 4 experts, local rank owns global experts {1, 3} -> local {0, 1}
    hidden = torch.arange(4 * 8, dtype=torch.bfloat16).reshape(4, 8)
    topk_ids = torch.tensor([[1, 0], [3, -1], [0, 2], [3, 1]], dtype=torch.int32)
    topk_weights = torch.tensor(
        [[0.7, 0.3], [0.5, 0.5], [0.4, 0.6], [0.25, 0.75]], dtype=torch.float32
    )
    expert_map = torch.tensor([-1, 0, -1, 1], dtype=torch.int32)

    perm_x, _, offsets, inv_perm, _ = bridge._hcu_moe_permute(
        hidden, None, topk_ids, n_expert=4, n_local_expert=2, expert_map=expert_map
    )
    assert offsets.tolist() == [0, 2, 4]  # local expert 0 has 2 hits, local expert 1 has 2 hits
    out = torch.zeros_like(hidden)
    bridge._hcu_moe_unpermute(out, perm_x, topk_weights, inv_perm, offsets)

    # Token 0: only slot 0 (expert 1, weight 0.7) is local
    assert torch.allclose(out[0].float(), hidden[0].float() * 0.7, atol=2e-2)
    # Token 1: only slot 0 (expert 3, weight 0.5) is local
    assert torch.allclose(out[1].float(), hidden[1].float() * 0.5, atol=2e-2)
    # Token 2: neither expert 0 nor 2 is local -> zero
    assert torch.allclose(out[2].float(), torch.zeros(8), atol=1e-5)
    # Token 3: both slots local (0.25 + 0.75 = 1.0)
    assert torch.allclose(out[3].float(), hidden[3].float(), atol=1e-2)


def test_install_dynamic_arch_gfx946_without_static_allowlist(monkeypatch, tmp_path):
    _, calls, _ = _make_fake_env(monkeypatch, tmp_path, "gfx946")
    assert bridge.install() is True
    assert [t for _, _, t in calls] == ["int8", "mp", "mxfp8", "mxfp4", "fp8", "fp8_block"]


def test_hcu_moe_unpermute_ignores_nan_tail_rows():
    import torch
    from hcu_adapter.bridges.vllm_humming import _hcu_moe_unpermute

    # 2 tokens, topk=2, hidden=4; only 2 valid local rows (0, 1); rows 2..3 are NaN.
    perm = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [float("nan"), float("inf"), float("-inf"), float("nan")],
            [float("nan"), float("nan"), float("nan"), float("nan")],
        ],
        dtype=torch.bfloat16,
    )
    inv = torch.tensor([[0, 2], [3, 1]], dtype=torch.int32)
    weights = torch.tensor([[0.25, 0.75], [0.4, 0.6]], dtype=torch.float32)
    offsets = torch.tensor([0, 1, 2], dtype=torch.int64)
    out = torch.empty((2, 4), dtype=torch.bfloat16)
    _hcu_moe_unpermute(out, perm, weights, inv, expert_first_token_offset=offsets)
    assert torch.isfinite(out).all()
    expected = torch.tensor(
        [[0.25, 0.5, 0.75, 1.0], [3.0, 3.6, 4.2, 4.8]], dtype=torch.bfloat16
    )
    assert torch.allclose(out, expected, atol=2e-2, rtol=2e-2)


def test_hcu_moe_prepare_scatter_rejects_out_of_range_sentinel_ids_with_expert_map():
    # expert_map[-1] == 1 is owned by this rank; out-of-range sentinel IDs (>= numel)
    # must NOT be clamped to expert_map[-1] and routed to local expert 1.
    hidden = torch.ones((3, 8), dtype=torch.bfloat16)
    expert_map = torch.tensor([-1, 0, -1, 1], dtype=torch.int32)
    topk_ids = torch.tensor([[4, 99], [3, 100], [-1, 1]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.5, 0.5], [0.6, 0.4], [0.2, 0.8]], dtype=torch.float32)

    perm_x, _, offsets, inv_perm, _ = bridge._hcu_moe_permute(
        hidden, None, topk_ids, n_expert=4, n_local_expert=2, expert_map=expert_map
    )
    # Only global expert 1 (token 2, slot 1) -> local 0 and global expert 3 (token 1, slot 0) -> local 1
    assert offsets.tolist() == [0, 1, 2]
    out = torch.zeros_like(hidden)
    bridge._hcu_moe_unpermute(out, perm_x, topk_weights, inv_perm, offsets)
    assert torch.allclose(out[0].float(), torch.zeros(8), atol=1e-5)
    assert torch.allclose(out[1].float(), hidden[1].float() * 0.6, atol=2e-2)
    assert torch.allclose(out[2].float(), hidden[2].float() * 0.8, atol=2e-2)


def test_gfx936_schema_check_rejects_fp8_even_when_bs_dtype_is_none(monkeypatch, tmp_path):
    modules, _, _ = _make_fake_env(monkeypatch, tmp_path, "gfx936")
    assert bridge.install() is True
    schema_mod = modules["vllm.model_executor.layers.quantization.utils.humming.schema"]
    w_schema = SimpleNamespace(
        to_humming_schema=lambda dtype: SimpleNamespace(b_dtype="fp8e4m3", bs_dtype=None)
    )
    i_schema = SimpleNamespace(
        to_humming_schema=lambda dtype: SimpleNamespace(
            a_dtype="fp8e4m3", is_compatible_with=lambda w, d: True
        )
    )
    with pytest.raises(ValueError, match="gfx938"):
        schema_mod.check_and_fallback_input_schema(w_schema, i_schema, param_dtype=torch.bfloat16)
