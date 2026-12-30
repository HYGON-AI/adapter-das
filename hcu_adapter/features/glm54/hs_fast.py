# SPDX-License-Identifier: Apache-2.0
"""Verified HiSparse kernels for the 16-row wave and replicated BF16 head."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _wv_peak(X, W, Y, Peak):
    h = tl.program_id(0)
    j = tl.program_id(1)
    m = tl.program_id(2) * 16 + tl.arange(0, 16)
    n = tl.arange(0, 128) + j * 128
    acc = tl.full((16, 128), 0., tl.float32)
    for step in range(8):
        k = step * 64 + tl.arange(0, 64)
        x = tl.load(X + (m[:, None] * 64 + h) * 512 + k[None, :])
        w = tl.load(W + (h * 512 + k[:, None]) * 256 + n[None, :])
        acc = tl.dot(x, w, acc)
    # Absmax must see the BF16-rounded projection, not the accumulator.
    y = acc.to(tl.bfloat16)
    tl.store(Y + (m[:, None] * 64 + h) * 256 + n[None, :], y)
    tl.store(Peak + (m * 64 + h) * 2 + j, tl.max(tl.abs(y.to(tl.float32)), 1))


@triton.jit
def _quant_from_peak(Y, Peak, Codes, Scale):
    i = tl.program_id(0)
    j = tl.program_id(1)
    peak = tl.max(tl.load(Peak + i * 128 + tl.arange(0, 128)), 0)
    step = tl.maximum(tl.div_rn(peak, 127.), 1.e-12)
    idx = i * 16384 + j * 512 + tl.arange(0, 512)
    x = tl.load(Y + idx).to(tl.float32)
    v = tl.maximum(-127., tl.minimum(127., tl.div_rn(x, step)))
    tl.store(Codes + idx, libdevice.rint(v).to(tl.int8))
    if j == 0:
        tl.store(Scale + i, step)


def wv_codes(x, wv):
    if (x.shape not in ((16, 64, 512), (32, 64, 512), (48, 64, 512), (64, 64, 512)) or wv.shape != (64, 512, 256)
            or not x.is_contiguous() or not wv.is_contiguous()
            or x.dtype != torch.bfloat16 or wv.dtype != x.dtype):
        raise ValueError("Unexpected HiSparse W_V layout")
    y = x.new_empty(len(x), 16384)
    peak = x.new_empty((len(x), 128), dtype=torch.float32)
    codes = torch.empty_like(y, dtype=torch.int8)
    scale = peak.new_empty(len(x))
    _wv_peak[(64, 2, len(x) // 16)](x, wv, y, peak)
    _quant_from_peak[(len(x), 32)](y, peak, codes, scale, enable_fp_fusion=False)
    return codes, scale


@triton.jit(do_not_specialize=["m"])
def _head(X, W, Values, Ids, m, BM: tl.constexpr, BN: tl.constexpr, TOP: tl.constexpr):
    i = tl.program_id(1) * BM + tl.arange(0, BM)
    j = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0., tl.float32)
    for step in range(6144 // 64):
        k = step * 64 + tl.arange(0, 64)
        a = tl.load(X + i[:, None] * 6144 + k[None, :], i[:, None] < m, 0.)
        b = tl.load(W + j[:, None] * 6144 + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    scores = acc.to(tl.bfloat16).to(tl.float32)
    if TOP:
        v, index = tl.max(scores, 1, return_indices=True, return_indices_tie_break_left=True)
        off = i * (154880 // BN) + tl.program_id(0)
        tl.store(Values + off, v, i < m)
        tl.store(Ids + off, index + tl.program_id(0) * BN, i < m)
    else:
        # Synthetic verification and constrained sampling need every logit.
        tl.store(Values + i[:, None] * 154880 + j[None, :], scores, i[:, None] < m)


@triton.jit
def _top1(Values, Ids, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    v = tl.load(Values + row * N + col, col < N, -float('inf'))
    j = tl.argmax(v, 0, tie_break_left=True)
    tl.store(Out + row, tl.load(Ids + row * N + j))


def head(x, w, *, top=False):
    m = len(x)
    if (not 1 <= m <= 48 or x.shape != (m, 6144) or w.shape != (154880, 6144)
            or not x.is_cuda or x.dtype != torch.bfloat16 or w.dtype != x.dtype
            or not w.is_contiguous()):
        logits = torch.nn.functional.linear(x, w).float()
        return logits.argmax(-1) if top else logits
    bm = 16 if m <= 16 else 32
    special = (top and m == 8) or (not top and m == 32)
    bn = 64 if bm == 16 or special else 128
    n = len(w) // bn
    values = x.new_empty((m, n if top else len(w)), dtype=torch.float32)
    ids = torch.empty_like(values, dtype=torch.int32) if top else None
    opts = dict(num_warps=2 if top else 4, num_stages=1, matrix_instr_nonkdim=16) if special else {}
    _head[(n, triton.cdiv(m, bm))](x.contiguous(), w, values, ids, m, bm, bn, top, **opts)
    if not top:
        return values
    out = x.new_empty(m, dtype=torch.long)
    _top1[(m,)](values, ids, out, n, triton.next_power_of_2(n))
    return out


def draft_project(x, pair, *, swiglu=False):
    from .online_ops import row_quant, split_mm, glm54_ops
    shape = tuple(pair[0].shape)
    if (not swiglu and len(x) == 8 and pair[0].is_contiguous()
            and shape in ((2624, 6144), (4096, 2048), (16384, 2048))):
        return split_mm(*row_quant(x), pair, (32, 256, 2 if shape[0] == 2624 else 1, 2))
    return glm54_ops.project(x, pair, swiglu=swiglu)
