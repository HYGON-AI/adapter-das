# SPDX-License-Identifier: Apache-2.0
"""Ragged GLM-5.3 prefill MQA retaining vLLM's per-head BF16 rounding."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prefill_logits(
    q, k, weights, scale, starts, ends, output, rows, columns,
    heads: tl.constexpr, dim: tl.constexpr, tile_m: tl.constexpr, tile_n: tl.constexpr,
):
    m = tl.program_id(0) * tile_m + tl.arange(0, tile_m)
    n = tl.program_id(1) * tile_n + tl.arange(0, tile_n)
    d = tl.arange(0, dim)
    live_m = m < rows
    live_n = n < columns
    lo = tl.load(starts + m, live_m, other=columns)
    hi = tl.load(ends + m, live_m, other=0)
    valid = live_m[:, None] & live_n[None, :] & (n[None, :] >= lo[:, None]) & (n[None, :] < hi[:, None])
    destination = output + m.to(tl.int64)[:, None] * columns + n[None, :]
    store_mask = live_m[:, None] & live_n[None, :]
    if tl.max(tl.max(valid.to(tl.int32), 1), 0) == 0:
        tl.store(destination, float("-inf"), store_mask)
        return

    keys = tl.load(k + d[:, None] + n[None, :] * dim, live_n[None, :], other=0)
    kv_scale = tl.load(scale + n, live_n, other=0)
    acc = tl.zeros((tile_m, tile_n), tl.float32)
    for head in range(heads):
        query = tl.load(q + (m[:, None] * heads + head) * dim + d[None, :],
                        live_m[:, None], other=0)
        weight = tl.load(weights + m * heads + head, live_m, other=0)
        dots = tl.dot(query, keys).to(tl.bfloat16).to(tl.float32)
        dots = tl.maximum(dots * kv_scale[None, :], 0.)
        acc += dots * weight[:, None]
    tl.store(destination, tl.where(valid, acc, float("-inf")), store_mask)


def fused_prefill_mqa_logits(q, kv, weights, starts, ends):
    keys, scales = kv
    rows, heads, dim = q.shape
    columns = keys.shape[0]
    output = torch.empty((rows, columns), dtype=torch.float32, device=q.device)
    if rows and columns:
        _prefill_logits[(triton.cdiv(rows, 16), triton.cdiv(columns, 32))](
            q.to(torch.bfloat16).contiguous(), keys.to(torch.bfloat16).contiguous(),
            weights.contiguous(), scales.reshape(-1).contiguous(), starts.contiguous(),
            ends.contiguous(), output, rows, columns, heads, dim, 16, 32,
            num_warps=4, enable_fp_fusion=False,
        )
    return output
