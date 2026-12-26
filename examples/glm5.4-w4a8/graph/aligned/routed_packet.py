# SPDX-License-Identifier: Apache-2.0
"""Fuse GLM's CT activation quantizer and route metadata into the EP packet."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

PACKET_PLANS = {8: (512, 4), 16: (2048, 4), 64: (2048, 4)}


@triton.jit
def _write_packet(
    X,
    Scores,
    Indices,
    Order,
    Physical,
    Bytes,
    Words,
    Floats,
    Local,
    H: tl.constexpr,
    TOP: tl.constexpr,
    STRIDE: tl.constexpr,
    NE: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    values = tl.load(X + row * H + cols, cols < H, 0.0).to(tl.float32)
    peak = tl.max(tl.abs(values), 0)
    step = tl.div_rn(peak, 127.5).to(tl.bfloat16).to(tl.float32)
    step = tl.where(step == 0, 0.0078125, step)
    out_cols = tile * TILE + tl.arange(0, TILE)
    chunk = tl.load(X + row * H + out_cols, out_cols < H, 0.0).to(tl.float32)
    codes = tl.div_rn(chunk, step).to(tl.bfloat16).to(tl.float32)
    codes = libdevice.rint(tl.maximum(-128.0, tl.minimum(127.0, codes)))
    tl.store(Bytes + row * STRIDE + out_cols, codes.to(tl.int8), out_cols < H)

    if tile == 0:
        lane = tl.arange(0, TOP)
        index_lane = lane if Order is None else tl.load(Order + row * TOP + lane)
        logical = tl.load(Indices + row * TOP + index_lane)
        physical = tl.load(Physical + logical)
        score = tl.load(Scores + row * NE + logical)
        # ATen on ROCm reduces each eight-column row with increasing shuffle
        # offsets (1, 2, 4). Keep its FP32 rounding before the reciprocal.
        pairs = score + tl.gather(score, lane ^ 1, axis=0)
        quads = pairs + tl.gather(pairs, lane ^ 2, axis=0)
        total = tl.maximum(quads + tl.gather(quads, lane ^ 4, axis=0), 1.0e-20)
        normalized = score * (tl.div_rn(1.0, total) * 2.5)
        meta = row * (STRIDE // 4) + H // 4
        tl.store(Floats + meta, step)
        if Local is not None:
            physical = tl.where(row < tl.load(Local), physical.to(tl.int32), -1)
            normalized = tl.where(row < tl.load(Local), normalized, 0.0)
        tl.store(Words + meta + 1 + lane, physical.to(tl.int32))
        tl.store(Floats + meta + 1 + TOP + lane, normalized)


def packet(h, layer, *, local, tile=8192, warps=4):
    scores = F.linear(h.float(), layer["router"]).sigmoid()
    logical, order = (scores + layer["bias"]).topk(8, dim=-1).indices, None
    return write_packet(
        h, scores, logical, layer["physical"], tile=tile, warps=warps, order=order, local=local
    )


def write_packet(h, scores, logical, placement, *, tile, warps, local, order=None):
    hidden = h.size(1)
    stride = hidden + 4 * (1 + 2 * 8)
    out = torch.empty((len(h), stride), device=h.device, dtype=torch.uint8)
    _write_packet[(len(h), triton.cdiv(hidden, tile))](
        h.contiguous(),
        scores,
        logical,
        order,
        placement,
        out.view(torch.int8),
        out.view(torch.int32),
        out.view(torch.float32),
        local,
        hidden,
        8,
        stride,
        scores.size(1),
        triton.next_power_of_2(hidden),
        tile,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return out
