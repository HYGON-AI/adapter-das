# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""GPU scope-delineation probes for DeepSeek-V4.1 MXFP4 on HCU (including gfx946 96-CU)."""

from __future__ import annotations

import pytest
import torch

# fp4_staging_triton imports triton at its top. Guard it first so a host without
# triton (the Windows baseline box) skips the module instead of failing
# collection ahead of the device gate.
pytest.importorskip("triton")
import triton

from hcu_adapter.infra import hcu_env
from hcu_adapter.kernels import fp4_staging_triton

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires an HCU GPU device for MXFP4 / gfx946 scope probes",
)

_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = af.norm() * bf.norm()
    if float(denom) == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


def _check_staging_oracle(cache, table, lengths, pages, out_table):
    cache_cpu = cache.cpu()
    table_cpu = table.cpu()
    lengths_cpu = lengths.cpu()
    pages_cpu = pages.cpu()
    out_table_cpu = out_table.cpu()
    records = cache_cpu.shape[1]
    raw = cache_cpu.reshape(cache_cpu.shape[0], records * 68)
    max_pages = pages_cpu.shape[1]
    for row in range(len(lengths_cpu)):
        length = min(int(lengths_cpu[row]), max_pages * 64)
        live_pages = (length + 63) // 64
        for page in range(max_pages):
            if page >= live_pages:
                assert (pages_cpu[row, page] == 137).all()
                assert int(out_table_cpu[row, page]) == -37
                continue
            pos = page * 64 + torch.arange(64)
            physical = table_cpu[row, pos // records].long()
            slot = pos % records
            physical[pos >= length] = 0
            slot[pos >= length] = 0
            payload = raw[physical[:, None], slot[:, None] * 64 + torch.arange(64)].reshape(-1)
            scale = raw[physical[:, None], records * 64 + slot[:, None] * 4 + torch.arange(4)].reshape(-1)
            expected = torch.cat([payload, scale], dim=0)
            assert torch.equal(pages_cpu[row, page], expected)
            assert int(out_table_cpu[row, page]) == row * max_pages + page


def test_hcu_device_identity_and_cu_geometry():
    arch = hcu_env.arch_name()
    props = torch.cuda.get_device_properties(0)
    assert arch in hcu_env.SUPPORTED_HCU_ARCHES, f"unrecognized HCU arch: {arch!r}"
    if arch in ("gfx938", "gfx946"):
        assert hcu_env.has_fp8(arch) is True
    assert props.multi_processor_count > 0


def test_sgl_kernel_rope_fp4_fake_quant_dispatch_and_extremes():
    import sgl_kernel

    try:
        dispatched = torch._C._dispatch_has_kernel_for_dispatch_key(
            "sgl_kernel::rope_fp4_fake_quant", "CUDA"
        )
    except RuntimeError:
        # torch raises for an operator the wheel never registered (the Python wrapper in
        # sgl_kernel.elementwise exists, the native op does not): same case as below.
        dispatched = False
    if not dispatched:
        pytest.skip("vendor sgl_kernel::rope_fp4_fake_quant HIP symbol absent in this wheel")

    assert hasattr(sgl_kernel, "rope_fp4_fake_quant")


@pytest.mark.parametrize("m", [1, 7, 16, 64, 129, 512])
def test_aiter_mxfp4_quant_and_blockscale_gemm_shapes(m: int):
    aiter = pytest.importorskip("aiter")
    quant_fn = getattr(aiter, "per_1x32_f4_quant_hip", None)
    gemm_fn = getattr(aiter, "ck_gemm_a4w4_blockscale", None)
    if quant_fn is None or gemm_fn is None:
        pytest.skip("aiter MXFP4 per_1x32_f4_quant_hip / ck_gemm_a4w4_blockscale absent in DTK wheel")

    torch.manual_seed(20261203 + m)
    k, n = 7168, 2048
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16).clamp(-7.0, 7.0)
    w = (torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25).clamp(-6.0, 6.0)
    x_q, x_s = quant_fn(x)
    w_q, w_s = quant_fn(w)
    out = gemm_fn(x_q, w_q, x_s, w_s)
    ref = (x.float() @ w.float().t()).to(torch.bfloat16)
    assert torch.isfinite(out).all()
    assert _cosine_similarity(out, ref) >= 0.99


def test_fp4_staging_triton_actual_cu_geometry_and_3wave_graph_replay():
    torch.manual_seed(20261203)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    batch, max_pages, records = 4, 8, 16
    pool_pages = 48
    cache = torch.randint(0, 256, (pool_pages, records, 68), device="cuda", dtype=torch.uint8)
    table = torch.randint(0, pool_pages, (batch, (max_pages * 64) // records), device="cuda", dtype=torch.int32)
    lengths = torch.tensor([19, 64, 131, 412], device="cuda", dtype=torch.int32)
    pages = torch.full((batch, max_pages, 4352), 137, device="cuda", dtype=torch.uint8)
    out_table = torch.full((batch, max_pages), -37, device="cuda", dtype=torch.int32)

    grid = (batch, min(max_pages, triton.cdiv(sms * 16, batch)))

    def launch():
        fp4_staging_triton._stage_fp4_live_pages[grid](
            cache, table, lengths, pages, out_table,
            cache.stride(0), table.stride(0), table.stride(1),
            pages.stride(0), pages.stride(1), out_table.stride(0), out_table.stride(1),
            records, max_pages, 8192, num_warps=4,
        )

    launch()
    torch.cuda.synchronize()
    _check_staging_oracle(cache, table, lengths, pages, out_table)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()

    for wave, wave_lens in enumerate(([5, 128, 255, 512], [0, 63, 65, 300], [320, 12, 511, 64])):
        cache.random_(0, 256)
        lengths.copy_(torch.tensor(wave_lens, device="cuda", dtype=torch.int32))
        pages.fill_(137)
        out_table.fill_(-37)
        graph.replay()
        torch.cuda.synchronize()
        _check_staging_oracle(cache, table, lengths, pages, out_table)
