# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed BoltOps GEMM API in a fresh process on one allocated HCU."""
import pytest
from importlib.metadata import version

import torch
from boltops import gemm


def pack_awq(values):
    # Logical output columns 0..7 occupy nibbles 0,4,1,5,2,6,3,7.
    shifts = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device="cuda") * 4
    return (values.reshape(*values.shape[:-1], -1, 8) << shifts).sum(-1).int()


def inputs(case, m, n=256, k=512):
    # Dyadic scales and small integers give an exact FP32 oracle at K=512.
    def samples(*shape):
        return torch.randint(-7, 8, shape, device="cuda", dtype=torch.int32)

    if case == "batched_bf16":
        x = (samples(2, m, k) / 16).bfloat16()
        w = (samples(2, n, k) / 16).bfloat16()
        op = gemm.batched_gemm_bf16
    elif case == "awq":
        x = (samples(m, k) / 16).bfloat16()
        codes = torch.randint(16, (k, n), device="cuda")
        zeros = torch.randint(4, 12, (k // 128, n), device="cuda")
        scales = ((samples(k // 128, n) + 8) / 64).bfloat16()
        weight = ((codes - zeros.repeat_interleave(128, 0))
                  * scales.float().repeat_interleave(128, 0))
        packed, zp = pack_awq(codes), pack_awq(zeros)
        return x, lambda: gemm.gemm_a16w4(x, packed, scales, zp), lambda: x.float() @ weight
    elif case in ("bf16", "fp32"):
        dtype = torch.bfloat16 if case == "bf16" else torch.float32
        x, w = (samples(m, k) / 16).to(dtype), (samples(n, k) / 16).to(dtype)
        op = gemm.gemm_a16w16 if case == "bf16" else gemm.gemm_a32w32
    else:
        dtype = torch.int8 if case.startswith("int8") else torch.float8_e4m3fn
        x, w = samples(m, k).to(dtype), samples(n, k).to(dtype)
        if case.endswith("block"):
            xs = (samples(m, k // 128) + 8) / 64
            ws = (samples(n // 128, k // 128) + 8) / 64
            return (x, lambda: gemm.gemm_a8w8_blockscale(x, w, xs, ws),
                    lambda: (x.float() * xs.repeat_interleave(128, 1)) @ (
                        w.float() * ws.repeat_interleave(128, 0).repeat_interleave(128, 1)).T)
        xs, ws = (samples(m, 1) + 8) / 64, (samples(n) + 8) / 64
        return (x, lambda: gemm.gemm_a8w8(x, w, xs, ws),
                lambda: (x.float() * xs) @ (w.float() * ws[:, None]).T)
    return x, lambda: op(x, w), lambda: x.float() @ w.float().transpose(-1, -2)


def _cases():
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    cases = ["bf16", "batched_bf16", "fp32", "int8", "int8_block", "awq"]
    if arch == "gfx938":
        cases += ["fp8", "fp8_block"]
    return cases


@pytest.mark.parametrize("case", _cases())
@pytest.mark.parametrize("m", [16, 257])
def test_boltops_gemm_eager_and_graph(case, m, record_property):
    record_property("boltops", version("boltops"))
    torch.manual_seed(36)
    x, run, reference = inputs(case, m)
    dtype = torch.float32 if case == "fp32" else torch.bfloat16
    expected = reference().to(dtype)
    result = run()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(2):
        x.copy_((-x.float()).to(x.dtype))
        graph.replay()
        new = reference().to(dtype)
        assert not torch.equal(new, expected)
        torch.testing.assert_close(captured, new, rtol=0, atol=0)
        expected = new
    torch.cuda.synchronize()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_serve_linear_boltops_binding(dtype):
    from types import SimpleNamespace as NS

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm

    from hcu_adapter.bridges import vllm_gemm as bridge
    from hcu_adapter.bridges.vllm_model_load import POST_MODEL_LOAD_WORKER

    model = torch.nn.Module()
    # Use the official apply() with a worker-local dispatch pointer. No global
    # VllmConfig is needed to choose a default backend in the constructor.
    method = UnquantizedLinearMethod.__new__(UnquantizedLinearMethod)
    method._gemm_impl = rocm_unquantized_gemm
    model.quant_method = method
    model.other = torch.nn.Module()
    model.other.quant_method = NS(_gemm_impl=rocm_unquantized_gemm)
    config = NS(additional_config={}, kernel_config=NS(linear_backend="auto"),
                parallel_config=NS(worker_cls=POST_MODEL_LOAD_WORKER,
                                   distributed_executor_backend="uni", enable_elastic_ep=False))
    ctx = NS(vllm_config=config, worker=NS(get_model=lambda: model))
    bridge.bind(ctx)
    assert method._gemm_impl is rocm_unquantized_gemm
    config.additional_config[bridge.KEY] = "boltops"
    bridge.bind(ctx)
    bridge.bind(ctx)
    assert method._gemm_impl is bridge._linear
    assert model.other.quant_method._gemm_impl is rocm_unquantized_gemm
    torch.manual_seed(36)
    x = torch.randint(-3, 4, (2, 8, 512), device="cuda").to(dtype)
    model.weight = torch.randint(-3, 4, (256, 512), device="cuda").to(dtype)
    bias = torch.randint(-3, 4, (256,), device="cuda").to(dtype)

    def reference():
        return (x.float() @ model.weight.float().T + bias.float()).to(dtype)

    # A cached Python factory can still be traced by Dynamo. Require a
    # registered op target, with no logger or package import in the graph.
    compiled = torch.compile(lambda t: method.apply(model, t, bias),
                             backend="eager", fullgraph=True, dynamic=True)
    for value in (x, x[:, :4]):
        torch.testing.assert_close(compiled(value), reference()[:, :value.shape[1]], rtol=0, atol=0)
    for _ in range(3):
        torch.testing.assert_close(method.apply(model, x, bias), reference(), rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = method.apply(model, x, bias)
    for _ in range(2):
        x.neg_()
        graph.replay()
        torch.testing.assert_close(captured, reference(), rtol=0, atol=0)
