# SPDX-License-Identifier: Apache-2.0
"""Profile exact row quantization with more GPU blocks per request row."""

import torch
import triton
import triton.language as tl
from hcu_vllm_das.parallel import glm54_ops
from triton.language.extra import libdevice

BS64_TILES = {(6144, False): 1024, (16384, False): 2048, (12288, True): 2048}


@triton.jit
def read_activation(X, base, col, K: tl.constexpr, SWIGLU: tl.constexpr):
    x = tl.load(X + base + col, col < K, 0.0).to(tl.float32)
    if SWIGLU:
        up = tl.load(X + base + K + col, col < K, 0.0).to(tl.float32)
        x = (x * tl.sigmoid(x) * up).to(tl.bfloat16).to(tl.float32)
    return x


@triton.jit
def quant_tiles(
    X, Out, Scale, K: tl.constexpr, TILE: tl.constexpr, BLOCK: tl.constexpr, SWIGLU: tl.constexpr
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    start = row * K * (2 if SWIGLU else 1)
    # Each block uses the maximum of the entire row, as the reference does.
    # Reuse this row through cache while the blocks divide the quantization work.
    all_cols = tl.arange(0, BLOCK)
    peak = tl.max(tl.abs(read_activation(X, start, all_cols, K, SWIGLU)), 0)
    step = tl.maximum(tl.div_rn(peak, 127.0), 1.0e-12)
    cols = tile * TILE + tl.arange(0, TILE)
    y = read_activation(X, start, cols, K, SWIGLU)
    code = tl.maximum(-127.0, tl.minimum(127.0, tl.div_rn(y, step)))
    tl.store(Out + row * K + cols, libdevice.rint(code).to(tl.int8), cols < K)
    if tile == 0:
        tl.store(Scale + row, step)


def quant(x, swiglu, tile, warps):
    x = x.contiguous()
    k = x.size(-1) // (2 if swiglu else 1)
    codes = x.new_empty((len(x), k), dtype=torch.int8)
    steps = x.new_empty(len(x), dtype=torch.float32)
    block = triton.next_power_of_2(k)
    if tile:
        quant_tiles[(len(x), triton.cdiv(k, tile))](
            x,
            codes,
            steps,
            k,
            tile,
            block,
            swiglu,
            num_warps=warps,
            enable_fp_fusion=False,
        )
    else:
        glm54_ops._quant[(len(x),)](
            x,
            codes,
            steps,
            None,
            len(x),
            k,
            block,
            swiglu,
            False,
            num_warps=warps,
            enable_fp_fusion=False,
        )
    return codes, steps


def bs64_quant(reference, x, *, swiglu=False, counts=None):
    if counts is None and x.ndim == 2 and x.size(0) in range(1, 17) and x.dtype == torch.bfloat16:
        tile = BS64_TILES.get((x.size(1) // (2 if swiglu else 1), swiglu))
        if tile is not None:
            return quant(x, swiglu, tile, 4)
    return reference(x, swiglu=swiglu, counts=counts)
