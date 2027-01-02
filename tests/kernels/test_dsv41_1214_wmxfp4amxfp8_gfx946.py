# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Round-1 single-card GPU probes for DeepSeek-V4.1-Flash-1214 (Wmxfp4Amxfp8) on gfx946."""

from __future__ import annotations

import pytest
import torch

# The @triton.jit bodies below need a real triton import. Guard it first so a
# host without triton (the Windows baseline box) skips the module instead of
# failing collection ahead of the gfx946 gate.
pytest.importorskip("triton")
import triton
import triton.language as tl

from hcu_adapter.infra import hcu_env
from hcu_adapter.kernels import fp4_staging_triton

def _on_gfx946() -> bool:
    try:
        return torch.cuda.is_available() and hcu_env.arch_name() == "gfx946"
    except Exception:
        return False


# Every probe below drives gfx946-only vendor paths; on the other HCU arches they
# fail instead of exercising anything, so the whole module skips there.
pytestmark = pytest.mark.skipif(not _on_gfx946(), reason="requires an HCU gfx946 GPU device")

# DeepSeek-V4.1-Flash-1214 text_config (ModelScope config.json verified 2026-12-28)
H = 5120
I = 2304
E_MAIN = 384
TOPK_MAIN = 6
SWIGLU_LIMIT = 10.0
RMS_EPS = 1e-20
HC_MULT = 4
HC_ITERS = 20
HC_EPS = 1e-6
INDEX_HEADS = 32
INDEX_DIM = 128

_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = af.norm() * bf.norm()
    if float(denom) == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


def _quantize_mxfp4_ref(x: torch.Tensor):
    """Reference OCP MXFP4 (E2M1 + UE8M0, group=32, low nibble even, high nibble odd)."""
    assert x.shape[-1] % 32 == 0
    orig_shape = x.shape
    g = x.float().reshape(-1, 32)
    amax = g.abs().amax(dim=-1, keepdim=True)
    raw = amax / 6.0
    # ceil pow2 exponent clamped to normal UE8M0 range [0..254], zero -> 127 (scale 1.0)
    exp = torch.ceil(torch.log2(raw.clamp_min(2.0 ** -126))) + 127.0
    exp = torch.where(amax == 0, torch.full_like(exp, 127.0), exp).clamp(0.0, 254.0)
    scale_u8 = exp.to(torch.uint8)
    scale_f32 = torch.exp2(scale_u8.float() - 127.0)
    scaled = g / scale_f32
    lut = torch.tensor(_E2M1_LUT, device=x.device, dtype=torch.float32)
    # tie-to-even (RNE) via nearest lookup with even index preference
    diffs = (scaled.unsqueeze(-1) - lut).abs()
    codes = diffs.argmin(dim=-1).to(torch.uint8)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).reshape(*orig_shape[:-1], orig_shape[-1] // 2)
    return packed.contiguous(), scale_u8.reshape(*orig_shape[:-1], orig_shape[-1] // 32).contiguous()


def _dequantize_mxfp4_ref(packed: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1_LUT, device=packed.device, dtype=torch.float32)
    lo = (packed & 0x0F).long()
    hi = (packed >> 4).long()
    codes = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    sf = torch.exp2(scale_u8.float() - 127.0).repeat_interleave(32, dim=-1)
    return lut[codes] * sf


def _quantize_mxfp8_ref(x: torch.Tensor, group_size: int = 32):
    """Reference MXFP8 (E4M3FN + UE8M0, group=32/128)."""
    orig_shape = x.shape
    g = x.float().reshape(-1, group_size)
    amax = g.abs().amax(dim=-1, keepdim=True)
    raw = amax / 448.0
    exp = torch.ceil(torch.log2(raw.clamp_min(2.0 ** -126))) + 127.0
    exp = torch.where(amax == 0, torch.full_like(exp, 127.0), exp).clamp(0.0, 254.0)
    scale_u8 = exp.to(torch.uint8)
    scale_f32 = torch.exp2(scale_u8.float() - 127.0)
    q = (g / scale_f32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (
        q.reshape(orig_shape).contiguous(),
        scale_u8.reshape(*orig_shape[:-1], orig_shape[-1] // group_size).contiguous(),
        scale_f32.reshape(*orig_shape[:-1], orig_shape[-1] // group_size).contiguous(),
    )


@triton.jit
def _dot_scaled_mxfp8_mxfp4_kernel(
    A_ptr, AS_ptr, B_ptr, BS_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak, stride_asm, stride_ask,
    stride_bn, stride_bk, stride_bsn, stride_bsk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        offs_kb = k0 // 2 + tl.arange(0, BLOCK_K // 2)
        offs_ks = k0 // 32 + tl.arange(0, BLOCK_K // 32)
        a = tl.load(A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        a_s = tl.load(AS_ptr + offs_m[:, None] * stride_asm + offs_ks[None, :] * stride_ask)
        b = tl.load(B_ptr + offs_n[:, None] * stride_bn + offs_kb[None, :] * stride_bk)
        b_s = tl.load(BS_ptr + offs_n[:, None] * stride_bsn + offs_ks[None, :] * stride_bsk)
        acc = tl.dot_scaled(a, a_s, "e4m3", tl.trans(b), b_s, "e2m1", acc=acc)
    tl.store(C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc.to(tl.bfloat16))


# ---------------------------------------------------------------------------
# T1: Hardware Identity, Dtypes, and Triton tl.dot_scaled (MXFP8 x MXFP4)
# ---------------------------------------------------------------------------

def test_t1_gfx946_hardware_and_dtypes():
    arch = hcu_env.arch_name()
    props = torch.cuda.get_device_properties(0)
    print(f"[T1] arch={arch}, gcnArchName={props.gcnArchName}, CUs={props.multi_processor_count}, VRAM={props.total_memory / 1024**3:.1f} GiB")
    assert arch == "gfx946"
    assert hcu_env.has_fp8(arch) is True
    assert hasattr(torch, "float4_e2m1fn_x2")
    assert hasattr(torch, "float8_e8m0fnu")
    assert hasattr(tl, "dot_scaled")


def test_t1_triton_dot_scaled_mxfp8_x_mxfp4():
    torch.manual_seed(20261228)
    m, n, k = 32, 64, 128
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.5
    xq, xs, _ = _quantize_mxfp8_ref(x, 32)
    wq_p, ws = _quantize_mxfp4_ref(w)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    _dot_scaled_mxfp8_mxfp4_kernel[(m // 32, n // 32)](
        xq, xs, wq_p, ws, out, m, n, k,
        xq.stride(0), xq.stride(1), xs.stride(0), xs.stride(1),
        wq_p.stride(0), wq_p.stride(1), ws.stride(0), ws.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=32, BLOCK_N=32, BLOCK_K=128,
    )
    torch.cuda.synchronize()
    w_ref = _dequantize_mxfp4_ref(wq_p, ws)
    x_ref = xq.float() * torch.exp2(xs.float() - 127.0).repeat_interleave(32, dim=-1)
    ref = (x_ref @ w_ref.t()).to(torch.bfloat16)
    cos = _cos(out, ref)
    print(f"[T1] tl.dot_scaled MXFP8xMXFP4 cos={cos:.6f}")
    assert torch.isfinite(out).all()
    assert cos >= 0.985


# ---------------------------------------------------------------------------
# T2: aiter Native Wmxfp4Amxfp8 (wfp4a8) & Quant Primitives
# ---------------------------------------------------------------------------

def test_t2_aiter_moe_c_wfp4a8_quant_e8m0():
    aiter = pytest.importorskip("aiter")
    torch.manual_seed(20261228)
    x = torch.randn((16, H), device="cuda", dtype=torch.bfloat16)
    q, s = aiter.moe_c_wfp4a8_quant_e8m0(x, 32, False)
    torch.cuda.synchronize()
    assert q.shape == (16, H)
    assert s.dtype == torch.uint8 and s.shape == (16, H // 32)
    recon = q.float() * torch.exp2(s.float() - 127.0).repeat_interleave(32, dim=-1)
    cos = _cos(recon, x)
    print(f"[T2] aiter.moe_c_wfp4a8_quant_e8m0 (gs=32, H={H}) cos={cos:.6f}, max_s={int(s.max())}")
    assert torch.isfinite(recon).all()
    assert not (s == 255).any()
    assert cos >= 0.99

    # Also test gated_silu=True on 2*I width (DSV4.1-1214 moe_intermediate_size=2304)
    xg = torch.randn((16, 2 * I), device="cuda", dtype=torch.bfloat16)
    qg, sg = aiter.moe_c_wfp4a8_quant_e8m0(xg, 32, True)
    torch.cuda.synchronize()
    assert qg.shape == (16, I) and sg.shape == (16, I // 32)
    recon_g = qg.float() * torch.exp2(sg.float() - 127.0).repeat_interleave(32, dim=-1)
    gate, up = xg.float().chunk(2, dim=-1)
    ref_g = torch.nn.functional.silu(gate) * up
    cos_g = _cos(recon_g, ref_g)
    print(f"[T2] aiter.moe_c_wfp4a8_quant_e8m0 (gated_silu=True, I={I}) cos={cos_g:.6f}")
    assert torch.isfinite(recon_g).all()
    assert cos_g >= 0.985


def test_t2_aiter_dynamic_per_group_scaled_quant_fp4():
    aiter = pytest.importorskip("aiter")
    torch.manual_seed(20261228)
    m, k = 16, H
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((m, k // 2), device="cuda", dtype=torch.uint8)
    scales = torch.empty((m, k // 32), device="cuda", dtype=torch.uint8)
    aiter.dynamic_per_group_scaled_quant_fp4(out, x, scales, group_size=32, shuffle_scale=False)
    torch.cuda.synchronize()
    recon = _dequantize_mxfp4_ref(out, scales)
    cos = _cos(recon, x)
    print(f"[T2] aiter.dynamic_per_group_scaled_quant_fp4 (gs=32, shuffle=False) cos={cos:.6f}")
    assert torch.isfinite(recon).all()
    assert not (scales == 255).any()
    assert cos >= 0.97


@pytest.mark.parametrize("block_shape", [(0, 32), (32, 32)])
def test_t2_aiter_gfx946_wfp4a8_configs_and_candidates(block_shape):
    from aiter import fused_moe_c

    cfg = fused_moe_c.gfx946_wfp4a8_configs("gfx946", "fp4_w4a8", block_size=32, is_bottom=False)
    cands1 = fused_moe_c.wfp4a8_groupwise_candidates(
        2 * I, H, 1, block_shape, m=16, e=16, topk=TOPK_MAIN, arch="gfx946"
    )
    cands2 = fused_moe_c.wfp4a8_groupwise_candidates(
        H, I, 2, block_shape, m=16, e=16, topk=TOPK_MAIN, arch="gfx946"
    )
    print(f"[T2] block_shape={block_shape}: cfg={cfg}, cands1={len(cands1)}, cands2={len(cands2)}")
    assert cfg is not None
    assert len(cands1) > 0 and len(cands2) > 0


@pytest.mark.parametrize("m", [1, 16, 128])
def test_t2_aiter_wfp4a8_groupwise_run_dsv41_1214_shape(m: int):
    from aiter import fused_moe_c

    torch.manual_seed(20261228 + m)
    e, topk = 16, TOPK_MAIN
    # DSV4.1-1214 exact H=5120, I=2304 (TP1/local E=16 for single-card fit)
    x = torch.randn((m, H), device="cuda", dtype=torch.bfloat16)
    w1_p = torch.randint(0, 256, (e, 2 * I, H // 2), device="cuda", dtype=torch.uint8)
    w2_p = torch.randint(0, 256, (e, H, I // 2), device="cuda", dtype=torch.uint8)
    w1_s = torch.full((e, 2 * I, H // 32), 123, device="cuda", dtype=torch.uint8)
    w2_s = torch.full((e, H, I // 32), 123, device="cuda", dtype=torch.uint8)
    ids = torch.argsort(torch.rand((m, e), device="cuda"), dim=-1)[:, :topk].to(torch.int32).contiguous()
    router = torch.softmax(torch.randn((m, topk), device="cuda", dtype=torch.float32), dim=-1).contiguous()

    out = fused_moe_c.wfp4a8_groupwise_run(
        x, w1_p, w2_p, router, ids,
        w1_scale=w1_s, w2_scale=w2_s,
        block_shape=(0, 32),
        activation="silu",
        is_gated=True,
        routed_scaling_factor=1.5,
        gemm1_limit=SWIGLU_LIMIT,
    )
    torch.cuda.synchronize()
    assert out.shape == (m, H) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    print(f"[T2] wfp4a8_groupwise_run M={m} H={H} I={I} E={e} OK (norm={float(out.float().norm()):.4f})")


def test_t2_aiter_wfp4a4_groupwise_probe():
    from aiter import fused_moe_c

    cands = fused_moe_c.wfp4a4_groupwise_candidates(
        2 * I, H, 1, (0, 32), m=16, e=16, topk=TOPK_MAIN, arch="gfx946"
    )
    print(f"[T2] wfp4a4_groupwise_candidates count={len(cands)}: {cands[:2]}")
    assert len(cands) > 0


# ---------------------------------------------------------------------------
# T3: deepgemm Native gfx946 Dense MXFP8 [32,32], FP4xFP8 & Paged MQA FP4
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(1, 2048, H), (16, 2048, H), (128, 2048, H), (16, H, 2048)])
def test_t3_deepgemm_mxfp8_block32_dense_gemm(shape):
    import deepgemm
    from deepgemm.gemm import fp8_fp4_gemm_nt

    m, n, k = shape
    torch.manual_seed(20261228 + m + n)
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.5
    aq, as_u8, as_f32 = _quantize_mxfp8_ref(a, 32)
    # 32x32 block scale for B
    b_blk = b.float().reshape(n // 32, 32, k // 32, 32)
    b_amax = b_blk.abs().amax(dim=(1, 3))
    b_exp = torch.where(
        b_amax == 0,
        torch.full_like(b_amax, 127.0),
        torch.ceil(torch.log2((b_amax / 448.0).clamp_min(2.0 ** -126))) + 127.0,
    ).clamp(0.0, 254.0)
    bs_u8 = b_exp.to(torch.uint8).contiguous()
    bs_f32 = torch.exp2(bs_u8.float() - 127.0)
    bq = (b_blk / bs_f32[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(n, k).contiguous()

    d = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    fp8_fp4_gemm_nt((aq, as_u8), (bq, bs_u8), d, recipe=(1, 32, 32))
    torch.cuda.synchronize()
    a_ref = aq.float() * as_f32.repeat_interleave(32, dim=-1)
    b_ref = bq.float() * bs_f32.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    ref = (a_ref @ b_ref.t()).to(torch.bfloat16)
    cos = _cos(d, ref)
    print(f"[T3] deepgemm MXFP8 (1,32,32) M={m} N={n} K={k} cos={cos:.6f}")
    assert torch.isfinite(d).all()
    assert cos >= 0.99


def test_t3_deepgemm_fp4_x_fp8_gemm_nt():
    from deepgemm.gemm import fp8_fp4_gemm_nt, pack_ue8m0_scales

    torch.manual_seed(20261228)
    m, n, k = 16, 2048, H
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.5
    aq, as_u8 = _quantize_mxfp4_ref(a)
    bq, bs_u8, bs_f32 = _quantize_mxfp8_ref(b, 128)
    as_f32 = torch.exp2(as_u8.float() - 127.0)
    as_p = pack_ue8m0_scales(as_f32)
    bs_p = pack_ue8m0_scales(bs_f32)
    d = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    fp8_fp4_gemm_nt((aq, as_p), (bq, bs_p), d, recipe_a=(1, 32), recipe_b=(1, 128))
    torch.cuda.synchronize()
    a_ref = _dequantize_mxfp4_ref(aq, as_u8)
    b_ref = bq.float() * bs_f32.repeat_interleave(128, dim=-1)
    ref = (a_ref @ b_ref.t()).to(torch.bfloat16)
    cos = _cos(d, ref)
    print(f"[T3] deepgemm FP4(1,32) x FP8(1,128) M={m} N={n} K={k} cos={cos:.6f}")
    assert torch.isfinite(d).all()
    assert cos >= 0.985


@pytest.mark.parametrize("rows_per_req", [1, 5])
def test_t3_deepgemm_paged_mqa_logits_fp4_and_graph(rows_per_req: int):
    from deepgemm.gemm import pack_ue8m0_scales
    from deepgemm.paged_mqa_logits import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_fp4_metadata

    torch.manual_seed(20261228 + rows_per_req)
    num_req, page_size, max_pages_per_req = 2, 64, 4
    batch = num_req * rows_per_req
    pool_pages = num_req * max_pages_per_req + 2
    cus = torch.cuda.get_device_properties(0).multi_processor_count

    q = torch.randn((batch, 1, INDEX_HEADS, INDEX_DIM), device="cuda", dtype=torch.bfloat16)
    q_p, q_s_u8 = _quantize_mxfp4_ref(q)
    q_sf = pack_ue8m0_scales(torch.exp2(q_s_u8.float() - 127.0).reshape(batch * INDEX_HEADS, 4))
    q_sf = q_sf.reshape(batch, 1, INDEX_HEADS)

    kv_raw = torch.randn((pool_pages, page_size, INDEX_DIM), device="cuda", dtype=torch.bfloat16)
    kv_p, kv_s_u8 = _quantize_mxfp4_ref(kv_raw)
    kv_cache = torch.cat(
        [kv_p.reshape(pool_pages, page_size * 64), kv_s_u8.reshape(pool_pages, page_size * 4)], dim=1
    ).contiguous()
    kv_cache_view = kv_cache.reshape(pool_pages, page_size, 1, 68)

    weights = torch.rand((batch, INDEX_HEADS), device="cuda", dtype=torch.float32)
    lens = torch.tensor([96, 200] if rows_per_req == 1 else [96, 97, 98, 99, 100, 180, 181, 182, 183, 184], device="cuda", dtype=torch.int32)
    block_table = torch.arange(num_req * max_pages_per_req, device="cuda", dtype=torch.int32).reshape(num_req, max_pages_per_req)
    if rows_per_req > 1:
        bt_use = block_table.repeat_interleave(rows_per_req, dim=0).contiguous()
    else:
        bt_use = block_table

    meta = get_paged_mqa_logits_fp4_metadata(lens, page_size, cus, rows_per_request=rows_per_req)
    out = torch.full((batch, max_pages_per_req * page_size), float("-inf"), device="cuda", dtype=torch.float32)
    fp8_fp4_paged_mqa_logits(
        (q_p, q_sf), kv_cache_view, weights, lens, bt_use, meta,
        max_context_len=max_pages_per_req * page_size,
        table_block_size=page_size, out=out, rows_per_request=rows_per_req,
    )
    torch.cuda.synchronize()
    for r in range(batch):
        assert torch.isfinite(out[r, : int(lens[r])]).all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fp8_fp4_paged_mqa_logits(
            (q_p, q_sf), kv_cache_view, weights, lens, bt_use, meta,
            max_context_len=max_pages_per_req * page_size,
            table_block_size=page_size, out=out, rows_per_request=rows_per_req,
        )
    for wave in range(3):
        out.fill_(float("-inf"))
        lens.add_(1).clamp_max_(max_pages_per_req * page_size)
        graph.replay()
        torch.cuda.synchronize()
        for r in range(batch):
            assert torch.isfinite(out[r, : int(lens[r])]).all()
    print(f"[T3] deepgemm fp8_fp4_paged_mqa_logits rows_per_req={rows_per_req} (CUs={cus}) + 3-wave Graph OK")


# ---------------------------------------------------------------------------
# T4: lightop DSV4.1-1214 FP4 & Fusion Probes
# ---------------------------------------------------------------------------

def test_t4_lightop_fuse_silu_mul_clamp_quant_int8_limit10():
    from lightop import fuse_silu_mul_clamp_quant

    torch.manual_seed(20261228)
    m = 32
    x = (torch.randn((m, 2 * I), device="cuda", dtype=torch.bfloat16) * 4.0).contiguous()
    out, scales = fuse_silu_mul_clamp_quant(x, SWIGLU_LIMIT)
    torch.cuda.synchronize()
    assert out.dtype == torch.int8 and out.shape == (m, I)
    gate, up = x.float().chunk(2, dim=-1)
    gate = gate.clamp(max=SWIGLU_LIMIT)
    up = up.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    ref = torch.nn.functional.silu(gate) * up
    recon = out.float() * scales
    cos = _cos(recon, ref)
    print(f"[T4] lightop.fuse_silu_mul_clamp_quant (INT8 per-token, limit=10.0, I={I}) cos={cos:.6f}")
    assert torch.isfinite(recon).all()
    assert cos >= 0.99


def test_t4_lightop_hc_mix_stats_sinkhorn_deepgemm():
    from lightop import hc_mix_stats_sinkhorn_deepgemm, split_tf32_hc_weight

    torch.manual_seed(20261228)
    m = 16
    x_flat = torch.randn((m, HC_MULT * H), device="cuda", dtype=torch.bfloat16)
    w_fp32 = torch.randn((HC_MULT + HC_MULT + HC_MULT * HC_MULT, HC_MULT * H), device="cuda", dtype=torch.float32) * 0.02
    weight_parts = split_tf32_hc_weight(w_fp32)
    hc_scale = torch.ones((3,), device="cuda", dtype=torch.float32)
    hc_base = torch.zeros((24,), device="cuda", dtype=torch.float32)
    pre, post, comb = hc_mix_stats_sinkhorn_deepgemm(
        x_flat, weight_parts, hc_scale, hc_base, HC_ITERS, RMS_EPS, HC_EPS, HC_MULT
    )
    torch.cuda.synchronize()
    for i, t in enumerate((pre, post, comb)):
        assert torch.isfinite(t).all(), f"output {i} has non-finite values"
    print(f"[T4] lightop.hc_mix_stats_sinkhorn_deepgemm (hc_mult=4, iters=20, rms_eps=1e-20) OK: {tuple(pre.shape)}, {tuple(post.shape)}, {tuple(comb.shape)}")


def test_t4_lightop_dsv41_gather_index_k_fp4():
    import lightop.op as lop

    torch.manual_seed(20261228)
    page_size, num_pages = 64, 4
    cache = torch.randint(0, 256, (num_pages, page_size * 68), device="cuda", dtype=torch.uint8)
    slots = torch.tensor([0, 5, 63, 64, 127, 255], device="cuda", dtype=torch.int64)
    payload, scales = lop.dsv41_gather_index_k_fp4(cache, slots, page_size)
    torch.cuda.synchronize()
    assert payload.shape[0] == len(slots) and scales.shape[0] == len(slots)
    print(f"[T4] lightop.dsv41_gather_index_k_fp4 OK: payload={tuple(payload.shape)}, scales={tuple(scales.shape)}")


def test_t4_lightop_dsv41_select_candidate_blocks():
    import lightop.op as lop

    torch.manual_seed(20261228)
    bsz, max_blocks = 2, 16
    logits = torch.randn((bsz, max_blocks * 8), device="cuda", dtype=torch.float32)
    seq_lens = torch.tensor([48, 128], device="cuda", dtype=torch.int32)
    out_mask = torch.zeros((bsz, max_blocks * 8), device="cuda", dtype=torch.bool)
    out_ids = torch.full((bsz, max_blocks), -1, device="cuda", dtype=torch.int32)
    lop.dsv41_select_candidate_blocks(logits, seq_lens, 8, out_mask, out_ids)
    torch.cuda.synchronize()
    print(f"[T4] lightop.dsv41_select_candidate_blocks OK: active_blocks={out_mask.sum(dim=-1).tolist()}")


@pytest.mark.parametrize("rows_per_req", [1, 5])
def test_t4_lightop_paged_mqa_logits_fp4_abi_and_run(rows_per_req: int):
    import lightop.attention as la

    abi = getattr(la, "PAGED_MQA_LOGITS_FP4_ABI", None)
    print(f"[T4] lightop.attention.PAGED_MQA_LOGITS_FP4_ABI={abi}")
    assert abi is not None
    torch.manual_seed(20261228)
    num_req, page_size, max_pages = 2, 64, 4
    batch = num_req * rows_per_req
    pool_pages = num_req * max_pages + 2
    q = torch.randint(0, 256, (batch, 1, INDEX_HEADS, 64), device="cuda", dtype=torch.uint8)
    q_sf = torch.full((batch, 1, INDEX_HEADS), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
    kv = torch.zeros((pool_pages, page_size, 1, 68), device="cuda", dtype=torch.uint8)
    weights = torch.ones((batch, INDEX_HEADS), device="cuda", dtype=torch.float32)
    lens = torch.tensor([64, 128] if rows_per_req == 1 else [64, 65, 66, 67, 68, 120, 121, 122, 123, 124], device="cuda", dtype=torch.int32)
    bt = torch.arange(num_req * max_pages, device="cuda", dtype=torch.int32).reshape(num_req, max_pages)
    if rows_per_req > 1:
        bt = bt.repeat_interleave(rows_per_req, dim=0).contiguous()
    meta = la.get_paged_mqa_logits_fp4_metadata(
        lens, page_size, torch.cuda.get_device_properties(0).multi_processor_count, rows_per_request=rows_per_req
    )
    out = la.paged_mqa_logits_fp4(
        q, q_sf, kv, weights, lens, bt, schedule_meta=meta, max_context_len=max_pages * page_size,
        table_block_size=page_size, rows_per_request=rows_per_req,
    )
    torch.cuda.synchronize()
    for r in range(batch):
        assert torch.isfinite(out[r, : int(lens[r])]).all()
    print(f"[T4] lightop.paged_mqa_logits_fp4 rows_per_req={rows_per_req} OK: out={tuple(out.shape)}, stride={out.stride()}")


# ---------------------------------------------------------------------------
# T5: Actual 48-CU fp4_staging_triton 3-wave Graph & Extreme-Value Stability
# ---------------------------------------------------------------------------

def test_t5_fp4_staging_triton_actual_cu_3wave_graph():
    torch.manual_seed(20261228)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    batch, max_pages, records, pool_pages = 4, 8, 16, 48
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
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for wave_lens in ([5, 128, 255, 512], [0, 63, 65, 300], [320, 12, 511, 64]):
        cache.random_(0, 256)
        lengths.copy_(torch.tensor(wave_lens, device="cuda", dtype=torch.int32))
        pages.fill_(137)
        out_table.fill_(-37)
        graph.replay()
        torch.cuda.synchronize()
        for r, l in enumerate(wave_lens):
            live_p = (l + 63) // 64
            if live_p < max_pages:
                assert (pages[r, live_p:] == 137).all()
                assert (out_table[r, live_p:] == -37).all()
    print(f"[T5] fp4_staging_triton actual {sms}-CU 3-wave Graph Replay OK")


def test_t5_aiter_wfp4a8_quant_extremes_zero_and_1e20():
    aiter = pytest.importorskip("aiter")
    x = torch.zeros((4, H), device="cuda", dtype=torch.bfloat16)
    x[1].fill_(1e-20)
    x[2].fill_(6.0)
    x[3].fill_(-6.0)
    q, s = aiter.moe_c_wfp4a8_quant_e8m0(x, 32, False)
    torch.cuda.synchronize()
    assert not torch.isnan(q.float()).any()
    assert not torch.isinf(q.float()).any()
    assert not (s == 255).any(), "UE8M0 0xFF (NaN) emitted on zero/1e-20 row!"
    print(f"[T5] aiter.moe_c_wfp4a8_quant_e8m0 zero/1e-20 extremes OK (min_s={int(s.min())}, max_s={int(s.max())})")
