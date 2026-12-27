# SPDX-License-Identifier: Apache-2.0
"""RMSNorm + row INT8 for the GLM 6144-wide pre-QKV input on gfx938."""

import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def reference_order_rstd(X, row, EPS: tl.constexpr, ROUND_DIV: tl.constexpr):
    # Reference launch observed in the gfx938 trace: four waves of 64
    # threads, consecutive four-value vectors per lane, width 6144.
    lanes = tl.arange(0, 256)
    total = tl.full((256,), 0, tl.float32)
    for block in tl.static_range(6):
        address = X + row * 6144 + block * 1024 + lanes * 4
        for col in tl.static_range(4):
            x = tl.load(address + col).to(tl.float32)
            total += x * x
    for offset in tl.static_range(5, -1, -1):
        total += tl.gather(total, lanes ^ (1 << offset), axis=0)
    total += tl.gather(total, lanes ^ 128, axis=0)
    total += tl.gather(total, lanes ^ 64, axis=0)
    squares = tl.sum(tl.where(lanes == 0, total, 0.0), axis=0)
    if ROUND_DIV:
        mean = tl.div_rn(squares, 6144.0)
    else:
        mean = squares * (1.0 / 6144.0)
    return tl.rsqrt(mean + EPS)


@triton.jit
def vectorized_rstd(X, Out, EPS: tl.constexpr, ROUND_DIV: tl.constexpr):
    row = tl.program_id(0)
    tl.store(Out + row, reference_order_rstd(X, row, EPS, ROUND_DIV))


@triton.jit
def aligned_quant_kernel(X, W, Q, S, EPS: tl.constexpr, ROUND_DIV: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 8192)
    inv = reference_order_rstd(X, row, EPS, ROUND_DIV)
    x = tl.load(X + row * 6144 + col, col < 6144, 0).to(tl.float32)
    weight = tl.load(W + col, col < 6144, 0).to(tl.float32)
    norm = (x * inv * weight).to(tl.bfloat16).to(tl.float32)
    step = tl.maximum(tl.div_rn(tl.max(tl.abs(norm), axis=0), 127.0), 1.0e-12)
    code = tl.maximum(-127.0, tl.minimum(127.0, tl.div_rn(norm, step)))
    tl.store(Q + row * 6144 + col, libdevice.rint(code).to(tl.int8), col < 6144)
    tl.store(S + row, step)


def aligned_quant(x, weight, eps, round_div):
    codes = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty(x.size(0), device=x.device, dtype=torch.float32)
    aligned_quant_kernel[(x.size(0),)](
        x,
        weight,
        codes,
        scales,
        eps,
        round_div,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return codes, scales


def project_input(x, weight):
    # Both branches are kept available while qualifying the container's native
    # division. The A/B launcher supplies the branch that matches its ATen.
    round_div = os.environ["BS64_RMS_DIV"] == "rn"
    if (
        x.shape != (len(x), 6144)
        or len(x) not in range(1, 17)
        or weight.shape != (6144,)
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        raise ValueError("expected contiguous batch GLM pre-QKV inputs")
    return aligned_quant(x, weight, 1.0e-5, round_div)
