# SPDX-License-Identifier: Apache-2.0
"""Read the PS16 FP8 indexer pages written by GLM-5.3 ROCm KPool."""

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_mqa_ps16(
    q, values, scales, weights, lens, blocks, out,
    block_stride, scale_stride, table_stride, num_pages, table_width, columns,
    page_size: tl.constexpr, rows_per_request: tl.constexpr, per_row: tl.constexpr,
    splits: tl.constexpr, tile: tl.constexpr, heads: tl.constexpr, dim: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    request = row // rows_per_request
    if per_row:
        length = tl.load(lens + row)
    else:
        length = tl.load(lens + request) - rows_per_request + row % rows_per_request + 1
    length = tl.minimum(tl.maximum(length, 0), columns)
    h = tl.arange(0, heads)
    d = tl.arange(0, dim)
    qval = tl.load(q + (row * heads + h[:, None]) * dim + d[None, :]).to(tl.bfloat16)
    w = tl.load(weights + row * heads + h)
    for start in tl.range(split * tile, columns, splits * tile):
        pos = start + tl.arange(0, tile)
        destination = out + row.to(tl.int64) * columns + pos
        logical_page = start // page_size
        if start < length and logical_page < table_width:
            page = tl.load(blocks + request * table_stride + logical_page).to(tl.int64)
            valid = (pos < length) & (page >= 0) & (page < num_pages)
            slot = pos % page_size
            # The root writer interleaves the K bytes in 16x16 blocks.
            within = ((slot[:, None] // 16) * (16 * dim)
                      + (d[None, :] // 16) * 256
                      + (slot[:, None] % 16) * 16 + d[None, :] % 16)
            raw = tl.load(values + page * block_stride + within, valid[:, None], other=0).to(tl.int32)
            exp = (raw >> 3) & 15
            frac = raw & 7
            exponent = tl.where(exp == 0, -6, exp - 7)
            mantissa = tl.where(exp == 0, frac, frac + 8).to(tl.float32) * 0.125
            power = ((exponent + 127) << 23).to(tl.float32, bitcast=True)
            signed = tl.where((raw & 128) == 0, mantissa * power, -(mantissa * power))
            k = tl.where((exp == 15) & (frac == 7), float("nan"), signed).to(tl.bfloat16)
            s = tl.load(scales + page * scale_stride + page_size * dim // 4 + slot,
                        valid, other=0)
            dots = tl.maximum(tl.dot(k, tl.trans(qval)), 0.)
            score = tl.sum(dots * w[None, :], axis=1) * s
            tl.store(destination, tl.where(valid, score, float("-inf")), pos < columns)
        else:
            tl.store(destination, float("-inf"), pos < columns)


def paged_mqa_ps16(q, cache, weights, lengths, table, columns):
    if q.ndim != 4 or cache.ndim != 4 or table.ndim != 2 or columns < 0:
        raise ValueError("GLM PS16 paged MQA received incompatible decode dimensions")
    batch, next_n, heads, dim = q.shape
    pages, page, kv_heads, cache_dim = cache.shape
    block_stride = cache.stride(0)
    if (q.dtype != torch.float8_e4m3fn or (heads, dim) != (32, 128)
            or cache.dtype != torch.uint8 or (kv_heads, cache_dim) != (1, dim + 4)
            or page == 0 or page % 16
            or cache.stride(-1) != 1 or cache.stride(1) != cache_dim
            or cache.storage_offset() % 4 or block_stride % 4
            or (pages > 1 and block_stride < page * cache_dim)
            or any(t.device != q.device for t in (cache, weights, lengths, table))
            or weights.dtype != torch.float32
            or lengths.dtype != torch.int32 or table.dtype != torch.int32
            or weights.shape != (batch * next_n, heads) or table.shape[0] != batch
            or lengths.numel() not in (batch, batch * next_n)):
        raise ValueError("GLM PS16 paged MQA received an incompatible FP8 cache or decode metadata")
    out = q.new_empty((batch * next_n, columns), dtype=torch.float32)
    if not out.numel():
        return out
    flat = cache.as_strided((pages, page * cache_dim), (cache.stride(0), 1))
    tile = 16 if page % 32 else 32
    splits = min(64, triton.cdiv(columns, tile))
    table = table.contiguous()
    _paged_mqa_ps16[(batch * next_n, splits)](
        q.to(torch.bfloat16).contiguous(), flat, flat.view(torch.float32),
        weights.contiguous(), lengths.contiguous(), table, out,
        flat.stride(0), flat.stride(0) // 4, table.stride(0), pages, table.shape[1], columns,
        page, next_n, lengths.numel() == batch * next_n, splits, tile, heads, dim,
        num_warps=4, enable_fp_fusion=False,
    )
    return out
