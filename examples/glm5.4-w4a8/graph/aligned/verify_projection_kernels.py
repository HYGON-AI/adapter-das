# SPDX-License-Identifier: Apache-2.0
"""Small-row split-K INT8 projection with the reference scale order."""

import torch
import triton
import triton.language as tl


@triton.jit
def int8_split(
    x,
    w,
    row_scale,
    channel_scale,
    temp,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PARTS: tl.constexpr,
):
    row = tl.program_id(2) * BM + tl.arange(0, BM)
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    shard = tl.program_id(1)
    tile = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.int32)
    for i in range(K // (PARTS * BK)):
        inner = shard * (K // PARTS) + i * BK + tile
        a = tl.load(x + row[:, None] * K + inner[None, :], row[:, None] < M, 0)
        b = tl.load(w + col[:, None] * K + inner[None, :], col[:, None] < N, 0)
        acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
    at = row[:, None] * N + col[None, :]
    live = (row[:, None] < M) & (col[None, :] < N)
    if PARTS > 1:
        tl.store(temp + shard * M * N + at, acc, live)
    else:
        r = tl.load(row_scale + row, row < M, 0.0)
        c = tl.load(channel_scale + col, col < N, 0.0)
        tl.store(out + at, (acc.to(tl.float32) * r[:, None]) * c[None, :], live)


@triton.jit
def finish_int8_split(
    temp, row_scale, channel_scale, out, M: tl.constexpr, N: tl.constexpr, PARTS: tl.constexpr
):
    row = tl.program_id(1)
    col = tl.program_id(0) * 256 + tl.arange(0, 256)
    at = row * N + col
    result = tl.full((256,), 0, tl.int32)
    for shard in tl.static_range(PARTS):
        result += tl.load(temp + shard * M * N + at, col < N, 0)
    r = tl.load(row_scale + row)
    c = tl.load(channel_scale + col, col < N, 0.0)
    tl.store(out + at, (result.to(tl.float32) * r) * c, col < N)


def split_mm(codes, row, pair, config):
    w, c = pair
    m = len(codes)
    n, k = w.shape
    bn, bk, parts, warps, *tile = config
    bm = tile[0] if tile else 16
    out = codes.new_empty((m, n), dtype=torch.bfloat16)
    temp = codes.new_empty((parts, m, n), dtype=torch.int32) if parts > 1 else out
    int8_split[(triton.cdiv(n, bn), parts, triton.cdiv(m, bm))](
        codes, w, row, c, temp, out, m, n, k, bm, bn, bk, parts, num_warps=warps, enable_fp_fusion=False
    )
    if parts > 1:
        finish_int8_split[(triton.cdiv(n, 256), m)](temp, row, c, out, m, n, parts, enable_fp_fusion=False)
    return out
