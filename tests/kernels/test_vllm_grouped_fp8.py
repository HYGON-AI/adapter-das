# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Block FP8: Core's live ends, both workspace types and a partial last tile."""

import pytest
import torch


@pytest.fixture
def ops():
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("requires GPU")
    from hcu_adapter.features.deep_gemm import deep_gemm_fp8_triton as kernels

    return kernels, "cuda"


def _inputs(shape, device):
    # The exact result 1.0009765625 is distinguishable from 1 in FP16 only.
    x = torch.ones(shape, device=device).to(torch.float8_e4m3fn)
    xs = torch.full((*shape[:-1], 1), 1.0009765625 / 128, device=device)
    w = torch.ones((5, 128, 128), device=device).to(torch.float8_e4m3fn)
    ws = torch.arange(1, 6, dtype=torch.float32, device=device).view(5, 1, 1)
    return (x, xs), (w, ws)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_psum_gaps_and_empty_experts(ops, dtype):
    kernels, device = ops
    a, b = _inputs((512, 128), device)
    out = torch.full_like(a[0], -1, dtype=dtype)
    ends = torch.tensor([1, 128, 128, 193, 384], device=device, dtype=torch.int32)

    def run():
        kernels.m_grouped_fp8_gemm_nt_contiguous(a, b, out, ends, use_psum_layout=True)

    def check(ranges):
        expected = torch.full_like(out, -1)
        for start, stop, expert in ranges:
            expected[start:stop] = (expert + 1) * 1.0009765625
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    run()
    check([(0, 1, 0), (128, 193, 3), (256, 384, 4)])
    if device == "cuda":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
    out.fill_(-1)
    ends.copy_(torch.tensor([0, 64, 192, 256, 256], dtype=torch.int32, device=device))
    if device == "cuda":
        graph.replay()
    else:
        run()
    check([(0, 64, 1), (128, 192, 2)])
    with pytest.raises(ValueError, match="layout entries"):
        kernels.m_grouped_fp8_gemm_nt_contiguous(a, b, out, ends)
    ids = torch.arange(4, dtype=torch.int32, device=device).repeat_interleave(128)
    kernels.m_grouped_fp8_gemm_nt_contiguous(a, b, out, ids)
    check([(128 * i, 128 * (i + 1), i) for i in range(4)])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_masked_non_aligned_capacity(ops, dtype):
    kernels, device = ops
    a, b = _inputs((5, 40, 128), device)
    out = torch.full_like(a[0], -1, dtype=dtype)
    rows = [1, 0, 32, 33, 40]
    counts = torch.tensor(rows, dtype=torch.int32, device=device)
    kernels.fp8_m_grouped_gemm_nt_masked(a, b, out, counts, expected_m=40)
    expected = torch.full_like(out, -1)
    for expert, count in enumerate(rows):
        expected[expert, :count] = (expert + 1) * 1.0009765625
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
