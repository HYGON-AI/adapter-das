# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""GPU parity and zero-persistent-memory tests for TRA-173 compressor prefill GEMM."""

from pathlib import Path
from runpy import run_path

import pytest
import torch

from hcu_adapter.kernels import compressor_gemm_triton

measure_output_memory = run_path(str(Path(__file__).with_name("tra173_memory.py")))[
    "measure_output_memory"
]


def _is_gfx938():
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    return arch.split(":", 1)[0] == "gfx938"


pytestmark = pytest.mark.skipif(
    not _is_gfx938(),
    reason="TRA-173 compressor GEMM GPU parity requires HIP gfx938 device",
)


@pytest.mark.parametrize(
    "m", [1, 30, 128, 256, 257, 511, 1024, 2048, 4096, 8192, 16384, 32768]
)
@pytest.mark.parametrize("n", [512, 1024])
def test_compressor_gemm_parity_and_zero_persistent_vram(m, n, record_property):
    gen = torch.Generator(device="cuda").manual_seed(173 + m + n)
    x = torch.randn((m, 5120), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25
    w = torch.randn((n, 5120), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25

    with torch.inference_mode():
        kernel = compressor_gemm_triton
        project = kernel.bf16_to_fp32_mm if m <= 256 else kernel.prefill_bf16_to_fp32_mm
        assert kernel.supported(x, w) == (m <= 256)
        assert kernel.prefill_supported(x, w) == (m > 256)
        ref = torch.mm(x, w.T, out_dtype=torch.float32)

        # Warmup once so Triton JIT cache does not skew allocation check.
        warm = project(x, w)
        del warm
        memory = measure_output_memory(torch, project, x, w)
        record_property("allocated_padding_bytes", memory["allocated_padding_bytes"])
        assert memory["memory_ok"], memory

        got_cmp = project(x, w)
        torch.testing.assert_close(got_cmp, ref, rtol=1e-3, atol=5e-3)
        cos = torch.nn.functional.cosine_similarity(
            got_cmp.flatten().float(), ref.flatten().float(), dim=0
        )
        assert float(cos) > 0.99999


def test_compressor_gemm_bounds_and_guards():
    w = torch.randn((512, 5120), device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        assert not compressor_gemm_triton.prefill_supported(
            torch.empty((0, 5120), device="cuda", dtype=torch.bfloat16), w
        )
        assert not compressor_gemm_triton.prefill_supported(
            torch.empty((32769, 5120), device="cuda", dtype=torch.bfloat16), w
        )
        assert not compressor_gemm_triton.prefill_supported(
            torch.empty((512, 5120), device="cuda", dtype=torch.bfloat16)[::2], w
        )


@pytest.mark.parametrize('backend', ['triton', 'hipblaslt'])
@pytest.mark.parametrize('n', [512, 1024])
@torch.inference_mode()
def test_compressor_identical_prefix_across_256_rows(monkeypatch, record_property, backend, n):
    # Use the same allocation, leading rows and weights across the algorithm
    # boundary. The sentinel dot exposes loss of small terms in FP32.
    kernel = compressor_gemm_triton
    monkeypatch.setenv('VLLM_BATCH_INVARIANT', '0')
    monkeypatch.setenv('VLLM_USE_LINEAR_BF16_FP32_USE_BLASLT', '1' if backend == 'hipblaslt' else '0')
    gen = torch.Generator(device='cuda').manual_seed(173)
    x = torch.randn((257, 5120), device='cuda', dtype=torch.bfloat16, generator=gen) / 4
    weight = torch.randn((n, 5120), device='cuda', dtype=torch.bfloat16, generator=gen) / 4
    for row in (x[0], weight[0]):
        row.zero_()
        row[0] = 1
        row[640] = row[704] = 2 ** -12

    launches = []
    provider = kernel._prefill_hipblaslt

    def trace(values, w):
        result = provider(values, w)
        launches.append('triton' if result is None else 'hipblaslt')
        return result

    monkeypatch.setattr(kernel, '_prefill_hipblaslt', trace)

    def project():
        return (kernel.bf16_to_fp32_mm(x[:256], weight),
                kernel.prefill_bf16_to_fp32_mm(x, weight))

    def compare(mode, fixed, prefill):
        large = prefill[:256]
        ref = torch.mm(x[:256], weight.T, out_dtype=torch.float32)
        for actual in (fixed, large):
            torch.testing.assert_close(actual, ref, rtol=1e-3, atol=5e-3)
        torch.testing.assert_close(fixed, large, rtol=1e-3, atol=5e-3)
        record_property(mode + '_max_abs', (fixed - large).abs().max().item())
        record_property(mode + '_sentinel_delta', (fixed[0, 0] - large[0, 0]).item())
        # Projection diagnostics, not a model KV-cache equivalence claim.
        record_property(mode + '_bf16_projection_byte_diffs', int(
            (fixed.bfloat16().view(torch.uint8) != large.bfloat16().view(torch.uint8)).sum()))
        if n == 1024:
            def members(t):
                return t.topk(512, dim=-1).indices.sort(dim=-1).values
            record_property(mode + '_top512_rows_changed',
                            int((members(fixed) != members(large)).any(dim=1).sum()))

    eager = project()
    if backend == 'hipblaslt' and launches == ['triton']:
        pytest.skip('optional hipBLASLt extension unavailable or declined')
    assert launches == [backend]
    compare('eager_' + backend, *eager)
    # Capture deliberately uses Triton, even with the optional binding loaded.
    monkeypatch.setenv('VLLM_USE_LINEAR_BF16_FP32_USE_BLASLT', '0')
    warm = project()
    monkeypatch.setenv('VLLM_USE_LINEAR_BF16_FP32_USE_BLASLT', '1' if backend == 'hipblaslt' else '0')
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = project()
    assert launches[-1] == 'triton'
    graph.replay()
    for expected, actual in zip(warm, captured):
        assert torch.equal(expected, actual)
    compare('capture_triton', *captured)
