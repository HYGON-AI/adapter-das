# SPDX-License-Identifier: Apache-2.0
"""Screen exact HIP Graph projections that currently underuse HBM at BS64."""

import torch
import triton
import triton.language as tl

from gemm_repair import finish_split

SHAPES = {
    "qkv": (2624, 6144),
    "qkv_index": (2752, 6144),
    "shared_gate": (4096, 6144),
    "qb": (16384, 2048),
}


@triton.jit
def tiled_mm(
    X,
    W,
    R,
    C,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr,
    PACKED: tl.constexpr,
):
    block = tl.program_id(0)
    part = tl.program_id(1)
    row = tl.arange(0, 16)
    col = tl.arange(0, BN)
    n = block * BN + col
    k = tl.arange(0, BK)
    acc = tl.full((16, BN), 0, tl.int32)
    for i in range(K // SPLIT // BK):
        tile = part * (K // SPLIT // BK) + i
        offset = tile * BK + k
        x = tl.load(X + row[:, None] * K + offset[None, :], row[:, None] < 8, 0)
        if PACKED:
            ptr = W + (block * (K // BK) + tile) * BK * BN
            weight = tl.load(ptr + k[:, None] * BN + col[None, :])
        else:
            weight = tl.load(W + n[None, :] * K + offset[:, None], n[None, :] < N, 0)
        acc = tl.dot(x, weight, acc, out_dtype=tl.int32)
    if SPLIT == 1:
        r = tl.load(R + row, row < 8, 0.0)
        c = tl.load(C + n, n < N, 0.0)
        value = (acc.to(tl.float32) * r[:, None]) * c[None, :]
    else:
        value = acc
    tl.store(Y + ((part * 8 + row[:, None]) * N + n[None, :]), value, (row[:, None] < 8) & (n[None, :] < N))


def pack(w, bn, bk):
    n, k = w.shape
    data = torch.nn.functional.pad(w, (0, 0, 0, -n % bn))
    return data.reshape(-1, bn, k // bk, bk).permute(0, 2, 3, 1).contiguous()


def launch(q, r, w, c, n, k, config):
    bn, bk, split, warps, packed = config
    out = q.new_empty((8, n), dtype=torch.bfloat16)
    partial = q.new_empty((split, 8, n), dtype=torch.int32) if split > 1 else out
    tiled_mm[(triton.cdiv(n, bn), split)](
        q,
        w,
        r,
        c,
        partial,
        n,
        k,
        bn,
        bk,
        split,
        packed,
        num_warps=warps,
        matrix_instr_nonkdim=16,
        enable_fp_fusion=False,
    )
    if split > 1:
        finish_split[(triton.cdiv(n, 256), 8)](
            partial, r, c, out, n, split, 256, False, enable_fp_fusion=False
        )
    return out
