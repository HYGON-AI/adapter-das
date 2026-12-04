# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from pathlib import Path
from textwrap import indent
from types import ModuleType
from unittest.mock import Mock

import pytest

from hcu_adapter.bridges import sglang_dsv4_quant, sglang_swiglu_clamp

ROOT = Path(__file__).resolve().parents[2]
MOE = "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe"
LEGACY_CLAMP = "sglang.kernels.ops.moe.dsv4"
ACTIVATION_CLAMP = "sglang.kernels.ops.activation.silu_and_mul_clamp"
ROPE = "sglang.kernels.ops.attention.dsv4"
MOE_SOURCE = """\
def _fused_moe_kernel_sequence(intermediate_cache1, intermediate_cache2, limit):
    N = 8
    swiglu_limit_for_silu_and_mul_clamp = swiglu_limit_for_triton = limit
    use_fp8_w8a8, block_shape, hooks, a2_scale = True, (128, 128), None, None
    if limit:
        if limit:
            assert _is_cuda or _is_xpu, ("CUDA/XPU only")
            if limit:
                if swiglu_limit_for_silu_and_mul_clamp is not None:
{clamp_import}

                    silu_and_mul_clamp(
                        intermediate_cache1.view(-1, N),
                        intermediate_cache2,
                        swiglu_limit_for_silu_and_mul_clamp,
                    )
                else:
                    silu_and_mul(intermediate_cache1.view(-1, N), intermediate_cache2)
            else:
                act_and_mul_triton(
                    intermediate_cache1.view(-1, N),
                    intermediate_cache2,
                    config,
                    topk_ids,
                    expert_ids,
                    down_moe_use_tma,
                    activation,
                    swiglu_limit=swiglu_limit_for_triton,
                )
    return intermediate_cache2, a2_scale
"""


@pytest.fixture
def fake_module(monkeypatch):
    modules = {}

    def create(name):
        if name not in modules:
            module = ModuleType(name)
            module.__path__ = []
            modules[name] = module
            monkeypatch.setitem(sys.modules, name, module)
            parent, _, child = name.rpartition(".")
            if parent:
                setattr(create(parent), child, module)
        return modules[name]

    return create


@pytest.mark.parametrize("clamp_path", (LEGACY_CLAMP, ACTIVATION_CLAMP))
def test_fusion_keeps_the_host_clamp_import_on_a_route_miss(
    fake_module, monkeypatch, tmp_path, clamp_path
):
    fake_module("torch")
    fake_module("triton").jit = lambda fn: fn
    fake_module("triton.language")
    spec = importlib.util.spec_from_file_location(
        "_test_dsv4_silu_fused_quant",
        ROOT / "hcu_adapter/features/dsv4/dsv4_silu_fused_quant.py",
    )
    feature = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(feature)
    monkeypatch.delenv("HCU_SILU_FUSED_QUANT", raising=False)
    provider = fake_module(clamp_path)
    provider.silu_and_mul_clamp = Mock()

    if clamp_path == ACTIVATION_CLAMP:
        clause = f"from {clamp_path} import (\n    silu_and_mul_clamp,\n)"
    else:
        clause = f"from {clamp_path} import silu_and_mul_clamp"
    source = MOE_SOURCE.format(clamp_import=indent(clause, " " * 20))
    file = tmp_path / "fused_moe.py"
    file.write_text(source, encoding="utf-8")
    moe = fake_module(MOE)
    moe.__file__ = str(file)
    moe._is_cuda, moe._is_xpu, moe._is_hip = False, False, True
    exec(compile(source, moe.__file__, "exec"), vars(moe))

    route = Mock(return_value=None)
    monkeypatch.setattr(feature, "_hcu_silu_fused_quant", route)
    feature.install()
    source_tensor, dest = Mock(), object()
    assert moe._fused_moe_kernel_sequence(source_tensor, dest, 10) == (dest, None)
    provider.silu_and_mul_clamp.assert_called_once_with(source_tensor.view.return_value, dest, 10)

    fused = (object(), object())
    route.return_value = fused
    assert moe._fused_moe_kernel_sequence(source_tensor, dest, 10) == fused
    provider.silu_and_mul_clamp.assert_called_once()

    file.write_text(source.replace(clause.splitlines()[0], "import other"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="activation anchors not found exactly once"):
        feature.install()


def test_swiglu_bridge_binds_the_moved_clamp_with_the_host_keyword(
    fake_module, monkeypatch, tmp_path
):
    monkeypatch.delenv("HCU_SWIGLU_CLAMP", raising=False)
    legacy = fake_module(LEGACY_CLAMP)
    current = fake_module(ACTIVATION_CLAMP)
    deep_gemm = fake_module("sglang.srt.layers.moe.moe_runner.deep_gemm")
    current.silu_and_mul_clamp = deep_gemm.silu_and_mul_clamp = Mock()
    implementation = Mock()
    fake_module("sgl_kernel.elementwise").silu_and_mul_clamp = implementation
    moe = fake_module(MOE)
    source = (
        "def _fused_moe_kernel_sequence():\n"
        "    assert _is_cuda or _is_xpu, ('CUDA/XPU only')\n"
    )
    file = tmp_path / "fused_moe.py"
    file.write_text(source, encoding="utf-8")
    moe.__file__ = str(file)
    moe._is_cuda, moe._is_xpu, moe._is_hip = False, False, True
    exec(compile(source, moe.__file__, "exec"), vars(moe))

    sglang_swiglu_clamp.install()
    assert legacy.silu_and_mul_clamp is implementation
    assert deep_gemm.silu_and_mul_clamp is current.silu_and_mul_clamp
    moe._fused_moe_kernel_sequence()
    src, dst = object(), object()
    current.silu_and_mul_clamp(src, dst, swiglu_limit=10)
    implementation.assert_called_once_with(src, dst, 10)


@pytest.mark.parametrize("module", ("norm_rope", "elementwise"))
def test_norm_rope_bridge_routes_the_host_module(fake_module, monkeypatch, module):
    dsv4_features = fake_module("hcu_adapter.features.dsv4")
    for name in ("dsv4_silu_fused_quant", "dsv4_mhc_stats", "dsv4_sparse_triton_gates"):
        setattr(dsv4_features, name, Mock())
    fake_module("sglang.srt.utils.common")
    if module == "elementwise":
        # When running against sglang v0.5.23/v1.0.0, real norm_rope is already
        # in sys.modules; remove it so the legacy elementwise fallback executes.
        monkeypatch.delitem(sys.modules, f"{ROPE}.norm_rope", raising=False)
    owner = fake_module(f"{ROPE}.{module}")
    owner._is_hip, owner._is_xpu = False, True

    sglang_dsv4_quant.install()

    assert owner._is_hip is True
    assert owner._is_xpu is False
