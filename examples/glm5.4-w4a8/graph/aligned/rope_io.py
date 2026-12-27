# SPDX-License-Identifier: Apache-2.0
"""Preserve BF16 RoPE intermediates while fusing Decode Q/KV staging."""

import torch
import triton
import triton.language as tl


@triton.jit
def rounded_rope(X, Cos, Sin, request, c, mask):
    pair = c % 64 // 2
    a = tl.load(X + 2 * pair, mask, 0).to(tl.float32)
    b = tl.load(X + 2 * pair + 1, mask, 0).to(tl.float32)
    x = tl.load(Cos + request * 32 + pair).to(tl.float32)
    y = tl.load(Sin + request * 32 + pair).to(tl.float32)
    ar = (a * x).to(tl.bfloat16).to(tl.float32)
    bi = (b * y).to(tl.bfloat16).to(tl.float32)
    br = (b * x).to(tl.bfloat16).to(tl.float32)
    ai = (a * y).to(tl.bfloat16).to(tl.float32)
    return tl.where(c % 2 == 0, ar - bi, br + ai).to(tl.bfloat16).to(tl.float32)


@triton.jit
def pack_query(
    Q, Latent, Cos, Sin, Out, Limits, LAT_REQ: tl.constexpr, LAT_HEAD: tl.constexpr, FP8: tl.constexpr
):
    row = tl.program_id(0)
    request = row // 64
    head = row % 64
    cols = tl.arange(0, 1024)
    latent = tl.load(Latent + request * LAT_REQ + head * LAT_HEAD + cols, cols < 512, 0)
    rot = rounded_rope(Q + row * 256 + 192, Cos, Sin, request, cols, (cols >= 512) & (cols < 576))
    value = tl.where(cols < 512, latent.to(tl.float32), rot)
    tl.store(Limits + row, tl.sum(((cols < 576) & ~(tl.abs(value) <= 448)).to(tl.int32), 0) == 0)
    codes = value.to(tl.float8e4nv)
    if FP8:
        restored = codes.to(tl.uint8, bitcast=True)
    else:
        restored = codes.to(tl.bfloat16)
    tl.store(Out + row * 576 + cols, restored, cols < 576)


@triton.jit
def store_kv(KV, Latent, Cos, Sin, Bank, Cursor, Limits, Local, CAP: tl.constexpr, STRIDE: tl.constexpr):
    request = tl.program_id(0)
    if Local is not None:  # noqa: SIM102 - specialize away the pointer load
        if request >= tl.load(Local):
            tl.store(Limits + request, True)
            return
    cols = tl.arange(0, 1024)
    latent = tl.load(Latent + request * 512 + cols, cols < 512, 0)
    rot = rounded_rope(KV + request * STRIDE + 512, Cos, Sin, request, cols, (cols >= 512) & (cols < 576))
    value = tl.where(cols < 512, latent.to(tl.float32), rot)
    tl.store(Limits + request, tl.sum(((cols < 576) & ~(tl.abs(value) <= 448)).to(tl.int32), 0) == 0)
    slot = tl.load(Cursor)
    raw = value.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tl.store(Bank + (request * CAP + slot) * 576 + cols, raw, cols < 576)


def prepare_query(q, latent, cos, sin, *, fp8=False):
    count = q.size(0)
    out = q.new_empty((count, 1, 64, 576), dtype=torch.uint8 if fp8 else q.dtype)
    limits = torch.empty((count * 64,), device=q.device, dtype=torch.bool)
    pack_query[(count * 64,)](
        q,
        latent,
        cos,
        sin,
        out,
        limits,
        latent.stride(0),
        latent.stride(1),
        fp8,
        enable_fp_fusion=False,
    )
    torch._assert_async(limits.all(), "batched Q outside E4M3")
    return out.view(torch.float8_e4m3fn) if fp8 else out


def write_kv(kv, latent, cos, sin, bank, cursor, local):
    count = kv.size(0)
    limits = torch.empty((count,), device=kv.device, dtype=torch.bool)
    store_kv[(count,)](
        kv,
        latent,
        cos,
        sin,
        bank,
        cursor,
        limits,
        local,
        bank.size(1),
        kv.stride(0),
        enable_fp_fusion=False,
    )
    torch._assert_async(limits.all(), "KV outside E4M3")
