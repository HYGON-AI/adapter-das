from types import ModuleType, SimpleNamespace
import sys

import pytest
import torch

from hcu_adapter import aiter_moe


def _stub_vendor(monkeypatch, solution_type):
    """aiter.moe stub whose lookup succeeds with ``solution_type``; returns
    the list the vendor kernel appends to."""
    calls = []
    vendor = ModuleType("aiter.moe")
    vendor.MoeQuantType = SimpleNamespace(FP8_W8A8="fp8", W8A8="int8")
    vendor.get_aiter_moe_config = lambda **kwargs: (
        True, SimpleNamespace(need_shuffle=False, solution_type=solution_type)
    )

    def execute(*args, **kwargs):
        calls.append(kwargs)
        return args[0]

    vendor.aiter_moe = execute
    package = ModuleType("aiter")
    package.moe = vendor
    monkeypatch.setitem(sys.modules, "aiter", package)
    monkeypatch.setitem(sys.modules, "aiter.moe", vendor)
    return calls


def _call(block_shape=None):
    config = SimpleNamespace(
        inplace=False, no_combine=False, activation="silu",
        routed_scaling_factor=1.0, gemm1_alpha=None, gemm1_clamp_limit=None,
    )
    return aiter_moe.try_aiter_fused_moe(
        hidden_states=torch.ones(2, 4, dtype=torch.bfloat16),
        w1=torch.ones(2, 8, 4),
        w2=torch.ones(2, 4, 4),
        topk_output=(torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int32), None),
        moe_runner_config=config,
        use_fp8_w8a8=True,
        use_int8_w8a8=False,
        w1_scale=torch.ones(2, 8, 1),
        w2_scale=torch.ones(2, 4, 1),
        a1_scale=None,
        block_shape=block_shape,
    )


@pytest.mark.parametrize(
    "swiglu_limit,gemm1_clamp_limit,expected",
    [(10.0, None, 10.0), (10.0, 7.0, 10.0), (None, 7.0, 7.0),
     (None, None, None), (0.0, 7.0, 0.0)],
)
def test_model_swiglu_limit_reaches_vendor(
    monkeypatch, swiglu_limit, gemm1_clamp_limit, expected
):
    calls = _stub_vendor(monkeypatch, "moe_c")
    monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "aiter")
    config = SimpleNamespace(
        inplace=False, no_combine=False, activation="silu",
        routed_scaling_factor=1.0, gemm1_alpha=None,
        gemm1_clamp_limit=gemm1_clamp_limit, swiglu_limit=swiglu_limit,
    )
    x = torch.ones(2, 4, dtype=torch.bfloat16)
    result = aiter_moe.try_aiter_fused_moe(
        hidden_states=x,
        w1=torch.ones(2, 8, 4),
        w2=torch.ones(2, 4, 4),
        topk_output=(torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int32), None),
        moe_runner_config=config,
        use_fp8_w8a8=True,
        use_int8_w8a8=False,
        w1_scale=torch.ones(2, 8, 1),
        w2_scale=torch.ones(2, 4, 1),
        a1_scale=None,
        block_shape=None,
    )
    assert result is x
    assert len(calls) == 1
    assert calls[0]["gemm1_limit"] == expected


@pytest.mark.parametrize("solution_type", ["asm", "moe_c"])
def test_validated_solutions_reach_the_vendor_kernel(monkeypatch, solution_type):
    calls = _stub_vendor(monkeypatch, solution_type)
    monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "auto")
    assert _call(block_shape=[128, 128]) is not None
    assert _call() is not None
    assert len(calls) == 2


@pytest.mark.parametrize("mode", ["auto", "aiter"])
@pytest.mark.parametrize("solution_type", ["triton", None, "unknown"])
def test_solution_outside_the_validated_set_stays_on_the_stock_kernel(
    monkeypatch, mode, solution_type
):
    # DTK2610 wheels answer a shape with no tuned row with status=True and
    # their own default Triton config; the bridge validated ASM and moe_c only.
    calls = _stub_vendor(monkeypatch, solution_type)
    monkeypatch.setenv("HCU_FUSED_MOE_IMPL", mode)
    assert _call(block_shape=[128, 128]) is None
    assert _call() is None
    assert calls == []
