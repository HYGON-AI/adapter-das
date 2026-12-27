# SPDX-License-Identifier: Apache-2.0
"""Decode Q absorption and V expansion using the existing BF16 weight layouts."""

import torch
import triton
import triton.language as tl

from rope_io import rounded_rope

VERIFY_QUERY = {8: (16, 64, 32, 2), 16: (16, 64, 32, 2), 64: (64, 64, 64, 4)}
VERIFY_VALUE = {16: (64, 64, 64, 4), 64: (64, 128, 64, 4)}


@triton.jit
def _project(
    X,
    W,
    Cos,
    Sin,
    Y,
    Valid,
    Peaks,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    XR: tl.constexpr,
    XH: tl.constexpr,
    XC: tl.constexpr,
    WH: tl.constexpr,
    WK: tl.constexpr,
    WN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    QUERY: tl.constexpr,
    ROTATED: tl.constexpr,
    PARTIAL_MAX: tl.constexpr,
):
    head = tl.program_id(2)
    mi = tl.program_id(1)
    ni = tl.program_id(0)
    row = mi * BM + tl.arange(0, BM)
    col = ni * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    input_start = X + row[:, None] * XR + head * XH
    w_head = W + head * WH
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        inner = tile * BK + k
        a = tl.load(input_start + inner[None, :] * XC, (row[:, None] < M) & (inner[None, :] < K), 0.0)
        b = tl.load(
            w_head + inner[:, None] * WK + col[None, :] * WN, (inner[:, None] < K) & (col[None, :] < N), 0.0
        )
        acc = tl.dot(a, b, acc)
    active = (row[:, None] < M) & (col[None, :] < N)
    value = acc.to(tl.bfloat16)
    if QUERY:
        dest = Y + (row[:, None] * 64 + head) * 576
        codes = value.to(tl.float32).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        tl.store(dest + col[None, :], codes, active)
        bad = tl.sum(tl.sum((active & ~(tl.abs(value.to(tl.float32)) <= 448.0)).to(tl.int32), 1), 0)
        if ni == 0:
            rope_col = tl.arange(0, 64)
            if ROTATED:
                rot = tl.load(input_start + (192 + rope_col[None, :]) * XC, row[:, None] < M, 0.0).to(
                    tl.float32
                )
            else:
                tl.static_assert(XC == 1)
                rot = rounded_rope(
                    input_start + 192,
                    Cos,
                    Sin,
                    tl.minimum(row[:, None], M - 1),
                    rope_col[None, :],
                    row[:, None] < M,
                )
            rotated = rot.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            tl.store(dest + 512 + rope_col[None, :], rotated, row[:, None] < M)
            bad += tl.sum(tl.sum(((row[:, None] < M) & ~(tl.abs(rot) <= 448.0)).to(tl.int32), 1), 0)
        flag = (head * tl.num_programs(1) + mi) * tl.num_programs(0) + ni
        tl.store(Valid + flag, bad == 0)
    else:
        tl.store(Y + (row[:, None] * 64 + head) * N + col[None, :], value, active)
        if PARTIAL_MAX:
            col_blocks = tl.num_programs(0)
            peak = tl.max(tl.where(active, tl.abs(value.to(tl.float32)), 0.0), 1)
            tl.store(Peaks + (row * 64 + head) * col_blocks + ni, peak, row < M)


def _dispatch(x, w, cos, sin, config, *, query=False, partial_max=False):
    m = x.size(0)
    _, k, n = w.shape
    bm, bn, bk, warps = config
    grid = (triton.cdiv(n, bn), triton.cdiv(m, bm), 64)
    if query:
        out = x.new_empty((m, 1, 64, 576), dtype=torch.uint8)
        valid = x.new_empty((grid[0] * grid[1] * 64,), dtype=torch.bool)
    else:
        out = x.new_empty((m, 64, n))
        valid = x.new_empty((m, 64 * grid[0]), dtype=torch.float32) if partial_max else None
    _project[grid](
        x,
        w,
        cos,
        sin,
        out,
        valid if query else None,
        valid if partial_max else None,
        m,
        n,
        k,
        *x.stride(),
        *w.stride(),
        bm,
        bn,
        bk,
        query,
        cos is None,
        partial_max,
        num_warps=warps,
        matrix_instr_nonkdim=16,
        enable_fp_fusion=False,
    )
    return out, valid


def query_fp8(q, wk, config, cos=None, sin=None):
    packed, valid = _dispatch(q, wk, cos, sin, config, query=True)
    torch._assert_async(valid.all(), "batched Q outside E4M3")
    return packed.view(torch.float8_e4m3fn)
