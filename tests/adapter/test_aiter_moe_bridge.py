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


@pytest.fixture
def qwen4_call(monkeypatch):
    _stub_vendor(monkeypatch, "triton")
    vendor = sys.modules["aiter.moe"]
    vendor.AiterMoeConfig = SimpleNamespace
    vendor.aiter_moe = lambda *args, **kwargs: args[5]
    monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "auto")
    monkeypatch.setattr(aiter_moe, "_qwen4_asm_build", lambda: True)
    props = SimpleNamespace(gcnArchName="gfx938:sramecc+:xnack-")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)

    def tensor(shape, dtype):
        return SimpleNamespace(
            shape=shape, dtype=dtype, device="cuda:0", is_cuda=True,
            dim=lambda: len(shape), is_contiguous=lambda: True,
        )

    args = dict(
        hidden_states=tensor((1, 2048), torch.bfloat16),
        w1=tensor((256, 1024, 2048), torch.float8_e4m3fn),
        w2=tensor((256, 2048, 512), torch.float8_e4m3fn),
        topk_output=(torch.ones(1, 8), torch.zeros(1, 8, dtype=torch.int32), None),
        moe_runner_config=SimpleNamespace(activation="silu", gate_up_interleaved=True),
        use_fp8_w8a8=True, use_int8_w8a8=False, a1_scale=None,
        w1_scale=tensor((256, 8, 16), torch.float32),
        w2_scale=tensor((256, 16, 4), torch.float32), block_shape=[128, 128],
    )
    return args, vendor, props


@pytest.mark.parametrize("lo,hi,first,second,rows", [
    (1, 24, 10007, 20000, 16), (25, 48, 10005, 20000, 16),
    (49, 320, 10002, 20000, 16), (321, 768, 11009, 21000, 32),
    (769, 1536, 11010, 21000, 32), (1537, 3072, 12003, 22000, 64),
    (3073, 8192, 12005, 22000, 64),
])
def test_qwen4_asm_boundaries(qwen4_call, lo, hi, first, second, rows):
    args, vendor, _ = qwen4_call
    for m in (lo, hi):
        args["hidden_states"].shape = (m, 2048)
        cfg = aiter_moe.try_aiter_fused_moe(**args)
        assert cfg.solution_type == "asm" and cfg.quant_type == "fp8"
        assert not cfg.need_shuffle and not cfg.need_shuffle_scale
        assert cfg.config == dict(SOL_ID1=first, SOL_ID2=second, BLOCK_SIZE_M=rows)
        vendor.get_aiter_moe_config = lambda **kw: (False, None)


@pytest.mark.parametrize("case", [
    "arch", "wheel", "disabled", "block", "scale", "dtype", "activation",
    "clamp", "fp32", "ungated", "ep", "router", "empty", "width", "topk", "int8", "unknown",
])
def test_qwen4_asm_rejects_unsupported(qwen4_call, case, monkeypatch):
    args, vendor, props = qwen4_call
    if case == "arch":
        props.gcnArchName = "gfx936"
    elif case == "wheel":
        monkeypatch.setattr(aiter_moe, "_qwen4_asm_build", lambda: False)
    elif case == "disabled":
        monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "triton")
    elif case == "block":
        args["block_shape"] = [64, 128]
    elif case == "scale":
        args["w1_scale"].shape = (256, 16, 8)
    elif case == "dtype":
        args["w2"].dtype = torch.int8
    elif case == "activation":
        args["moe_runner_config"].activation = "relu"
    elif case == "clamp":
        args["moe_runner_config"].swiglu_limit = 10
    elif case == "fp32":
        args["moe_runner_config"].silu_mul_keep_fp32 = True
    elif case == "ungated":
        args["moe_runner_config"].is_gated = False
    elif case == "ep":
        args["moe_runner_config"].num_experts = 512
    elif case == "router":
        args["moe_runner_config"].apply_router_weight_on_input = True
    elif case == "empty":
        args["hidden_states"].shape = (0, 2048)
    elif case == "width":
        args["w2"].shape = (256, 2048, 256)
    elif case == "topk":
        args["topk_output"] = (torch.ones(1, 4), torch.zeros(1, 4), None)
    elif case == "int8":
        args.update(use_fp8_w8a8=False, use_int8_w8a8=True)
    elif case == "unknown":
        vendor.get_aiter_moe_config = lambda **kw: (True, SimpleNamespace(solution_type="unknown"))
    assert aiter_moe.try_aiter_fused_moe(**args) is None


@pytest.mark.parametrize("solution", ["asm", "moe_c"])
def test_qwen4_native_config_wins(qwen4_call, solution):
    args, vendor, _ = qwen4_call
    native = SimpleNamespace(solution_type=solution)
    vendor.get_aiter_moe_config = lambda **kw: (True, native)
    assert aiter_moe.try_aiter_fused_moe(**args) is native


@pytest.mark.parametrize("solution", [None, "triton", "asm", "moe_c"])
def test_qwen4_tp4_uses_only_native_config(qwen4_call, solution, monkeypatch):
    args, vendor, _ = qwen4_call
    args["w1"].shape = (256, 256, 2048)
    args["w2"].shape = (256, 2048, 128)
    args["w1_scale"].shape = (256, 2, 16)
    args["w2_scale"].shape = (256, 16, 1)
    native = SimpleNamespace(solution_type=solution) if solution else None
    queries = []

    def lookup(**kwargs):
        queries.append(kwargs)
        return native is not None, native

    monkeypatch.setattr(vendor, "get_aiter_moe_config", lookup)
    monkeypatch.setattr(aiter_moe, "_qwen4_asm_config", lambda *a, **kw: pytest.fail("TP1 schedule"))
    result = aiter_moe.try_aiter_fused_moe(**args)
    assert [q["N1"] for q in queries] == [256]
    assert result is (native if solution in ("asm", "moe_c") else None)
