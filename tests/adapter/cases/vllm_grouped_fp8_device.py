# SPDX-License-Identifier: Apache-2.0
"""Numerical tests for the DTK grouped entry points used by vLLM EP."""

import pytest
import torch


@pytest.mark.parametrize("layout", ["contiguous", "masked"])
@torch.inference_mode()
def test_grouped_channel_fp8(layout, monkeypatch):
    for switch in ("HCU_DEEPGEMM_BRIDGE", "HCU_TRITON_CONTIG", "HCU_TRITON_MASKED_FP8"):
        monkeypatch.setenv(switch, "1")
    from hcu_adapter.bridges import vllm_deep_gemm as bridge

    assert bridge.install() and bridge.support_deep_gemm()
    import deep_gemm
    import deepgemm

    assert deep_gemm.dtk_deepgemm is deepgemm
    # Contiguous ids are sorted and aligned. Masked mode includes a partial
    # group and a completely idle expert. Padding has no defined output.
    e, m, n, k = 4, 256, 2048, 2048
    dev = "cuda"
    torch.manual_seed(36)
    fp8 = torch.float8_e4m3fn
    x = torch.randint(-2, 3, (e, m, k), device=dev).to(fp8)
    w = torch.randint(-2, 3, (e, n, k), device=dev).to(fp8)
    xs = torch.rand(e, m, device=dev) + 0.5
    ws = torch.rand(e, n, device=dev) + 0.5
    out = torch.full((e, m, n), torch.nan, device=dev, dtype=torch.bfloat16)
    if layout == "contiguous":
        sizes = [m] * e
        ids = torch.arange(e, device=dev, dtype=torch.int32).repeat_interleave(m)
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            (x.view(-1, k), xs.flatten()), (w, ws), out.view(-1, n), ids,
        )
    else:
        sizes = [m, 64, 1, 0]
        counts = torch.tensor(sizes, dtype=torch.int32, device=dev)
        deep_gemm.m_grouped_fp8_gemm_nt_masked((x, xs), (w, ws), out, counts, 80)
    for g, rows in enumerate(sizes):
        if not rows:
            continue
        ref = x[g, :rows].float() @ w[g].float().T
        ref *= xs[g, :rows, None] * ws[g, None, :]
        actual = out[g, :rows].float()
        assert torch.isfinite(actual).all()
        err = torch.linalg.vector_norm(actual - ref) / torch.linalg.vector_norm(ref)
        assert err.item() < 0.01, (layout, g, err.item())
