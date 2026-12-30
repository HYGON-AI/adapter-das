# SPDX-License-Identifier: Apache-2.0
"""Projection and EP plans from graph/aligned for the gfx938 online graph."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl
from hcu_vllm_das.parallel import glm54_ops
from hcu_vllm_das.parallel.glm54_decode import dense
from triton.language.extra import libdevice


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


def native_plans(q, r, w, c):
    from lightop.minimax31_decode_lt import _library

    lib = _library(None)
    plan = lib.create_plan(w.size(0), q.size(0), q.size(1), c.data_ptr(), r.data_ptr(), 0)
    if not plan:
        return []
    try:
        return sorted(
            {
                lib.solution_id(plan, i)
                for i in range(lib.plan_count(plan))
                if lib.solution_workspace(plan, i) == 0
            }
        )
    finally:
        lib.destroy_plan(plan)


def lt(q, r, w, c, solution):
    from lightop.minimax31_decode_lt import project as lt_project

    return lt_project(None, w, c.flatten(), q, r, solution)


TILES = {(6144, False): 1024, (16384, False): 2048, (12288, True): 2048}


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
    return codes, steps


def row_quant(x, swiglu=False):
    tile = TILES.get((x.size(1) // (2 if swiglu else 1), swiglu))
    if tile is None:
        return glm54_ops.quant(x, swiglu=swiglu)
    return quant(x, swiglu, tile, 4)


# Stress-tested small Decode widths. Keep the original branch if the
# installed runtime does not expose the exact zero-workspace solution.
SMALL_PLANS = {
    (4, 6144, 2048): 27155,
}


class Projection:
    def __init__(self, rank):
        self.rank = rank
        self.solutions = {}
        self.hs_tuned = False
        self.hs_small = False

    def __call__(self, x, pair, *, swiglu=False):
        shape = tuple(pair[0].shape)
        if self.hs_tuned and len(x) == 32 and not swiglu:
            if shape == (2624, 6144):
                return self.output(*row_quant(x), pair)
            if shape == (16384, 2048):
                return split_mm(*row_quant(x), pair, (64, 128, 1, 2, 32))
            if shape == (4096, 6144):
                return split_mm(*row_quant(x), pair, (32, 256, 2, 2, 32))
        if shape == (2624, 6144):
            return split_mm(*row_quant(x), pair, (64, 256, 4, 4) if len(x) <= 4 else (32, 256, 2, 2))
        if shape in ((6144, 16384), (6144, 2048)):
            q, r = row_quant(x, swiglu=swiglu)
            return self.output(q, r, pair)
        if not swiglu and shape in ((16384, 2048), (4096, 6144)):
            if len(x) == 1 and shape == (4096, 6144):
                return dense.project(x, pair)
            config = (32, 256, 1, 2) if shape == (16384, 2048) else (32, 256, 2, 2)
            return split_mm(*row_quant(x), pair, config)
        # Preserve native Lt choices and the single-row GEMV for the other projections.
        return dense.project(x, pair, swiglu=swiglu)

    def output(self, q, r, pair):
        shape = tuple(pair[0].shape)
        key = (len(q), shape)
        if key not in self.solutions:
            plans = native_plans(q, r, *pair)
            tuned = self.hs_tuned and len(q) == 32
            best = {(2624, 6144): 27222, (6144, 16384): 27228, (6144, 2048): 27285}
            requested = best.get(shape) if tuned else 27220
            if self.hs_small:
                requested = SMALL_PLANS.get((len(q), *shape), requested)
            alt = 27220 if shape[0] == 6144 and 27220 in plans else None
            self.solutions[key] = requested if requested in plans else alt
            if self.rank == 0 or tuned:
                print(f"GLM54 Lt rank={self.rank} {key} solution={self.solutions[key]}", flush=True)
        if self.solutions[key] is not None:
            return lt(q, r, *pair, self.solutions[key])
        return split_mm(q, r, pair, (32, 256, 2, 2))


@triton.jit
def _write_packet(
    X,
    Scores,
    Indices,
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
        logical = tl.load(Indices + row * TOP + lane)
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



def tie_order(device):
    # The gfx938 ATen warp selector returns the stable top eight and then
    # applies an 8-entry sort. Its ordering of equal values is not stable.
    # Probe the 2**7 possible adjacent-equality masks before graph capture.
    patterns = torch.arange(128, device=device)[:, None]
    distinct = ((patterns >> torch.arange(7, device=device)) & 1).float()
    values = torch.full((128, 256), -10., device=device)
    values[:, 0] = 0
    values[:, 1:8] = -distinct.cumsum(1)
    return values.topk(8, dim=1).indices.int().contiguous()


@triton.jit
def _top8(Scores, Bias, Ids, Permutations):
    row = tl.program_id(0)
    columns = tl.arange(0, 256)
    values = tl.load(Scores + row * 256 + columns) + tl.load(Bias + columns).to(tl.float32)
    # Convert finite floats to order-preserving signed keys. Smaller expert
    # numbers win equal scores. Canonicalize signed zero before ranking.
    bits = tl.where(values == 0., 0., values).to(tl.int32, bitcast=True)
    order = bits ^ ((bits >> 31) & 0x7fffffff)
    keys = (order.to(tl.int64) << 8) | (255 - columns).to(tl.int64)
    top = tl.topk(keys, 8)
    ids = 255 - (top & 255).to(tl.int32)
    lane = tl.arange(0, 8)
    scores = (top >> 8).to(tl.int32)
    after = tl.gather(scores, (lane + 1) % 8, axis=0)
    pattern = tl.sum(tl.where((after != scores) & (lane < 7), 1 << lane, 0), 0)
    index = tl.load(Permutations + pattern * 8 + lane)
    tl.store(Ids + row * 8 + lane, tl.gather(ids, index, axis=0))


def route_top8(scores, bias, permutations):
    if permutations is None or scores.shape[1] != 256 or bias.numel() != 256 or not bias.is_contiguous():
        return (scores + bias).topk(8, dim=-1).indices
    ids = scores.new_empty((len(scores), 8), dtype=torch.int32)
    _top8[(len(scores),)](scores, bias, ids, permutations, num_warps=1, enable_fp_fusion=False)
    return ids


def packet(h, layer, *, local, permutations, tile=8192, warps=4):
    if len(h) == 16:
        logits = h.new_empty((16, layer["router"].size(0)), dtype=torch.float32)
        for x, dest in zip(h.float().chunk(2), logits.chunk(2)):
            torch.mm(x, layer["router"].T, out=dest)
        scores = logits.sigmoid()
    else:
        scores = F.linear(h.float(), layer["router"]).sigmoid()
    logical = route_top8(scores, layer["bias"], permutations)
    return write_packet(
        h, scores, logical, layer["physical"], tile=tile, warps=warps, local=local
    )


def write_packet(h, scores, logical, placement, *, tile, warps, local):
    hidden = h.size(1)
    stride = hidden + 4 * (1 + 2 * 8)
    out = torch.empty((len(h), stride), device=h.device, dtype=torch.uint8)
    _write_packet[(len(h), triton.cdiv(hidden, tile))](
        h.contiguous(),
        scores,
        logical,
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


HIDDEN = 6144
TOP = 8
FIELD = 4
PACKET = HIDDEN + FIELD * (1 + 2 * TOP)


@triton.jit
def pack_wire(
    Bytes,
    Words,
    Floats,
    Rows,
    Live,
    A,
    S,
    FIRST: tl.constexpr,
    EXPERTS: tl.constexpr,
    CAP: tl.constexpr,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    STRIDE: tl.constexpr,
):
    pair = tl.program_id(0)
    row = pair // TOPK
    meta = row * (STRIDE // 4) + H // 4
    expert = tl.load(Words + meta + 1 + pair % TOPK) - FIRST
    if (expert >= 0) & (expert < EXPERTS):
        index = tl.atomic_add(Live + expert, 1)
        tl.store(Rows + pair, index)
        dest = expert * CAP + index
        cols = tl.arange(0, 8192)
        x = tl.load(Bytes + row * STRIDE + cols, cols < H, 0)
        tl.store(A + dest * H + cols, x, cols < H)
        tl.store(S + dest, tl.load(Floats + meta))


@triton.jit
def merge_wire(
    Down,
    Words,
    Floats,
    Rows,
    Out,
    FIRST: tl.constexpr,
    EXPERTS: tl.constexpr,
    CAP: tl.constexpr,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * 256 + tl.arange(0, 256)
    meta = row * (STRIDE // 4) + H // 4
    value = tl.full((256,), 0, tl.float32)
    for j in tl.static_range(TOPK):
        expert = tl.load(Words + meta + 1 + j) - FIRST
        active = (expert >= 0) & (expert < EXPERTS)
        i = tl.load(Rows + row * TOPK + j, active, 0)
        x = tl.load(Down + (expert * CAP + i) * H + cols, active, 0).to(tl.float32)
        value += x * tl.load(Floats + meta + 1 + TOPK + j, active, 0)
    tl.store(Out + row * H + cols, value)


def scheduled_products(x, scale, live, packed, expected, *, tuned=False):
    import deepgemm as dg

    w1, w2, s1, s2 = packed
    gate_schedule = {"MODE": 1321 if tuned else 1161, "PERSISTENT_MULTIPLIER": 8}
    down_schedule = None
    # expected is ceil(local verify rows / 4) for the eight-rank MTP3 graph.
    if tuned and len(live)==33:
        if expected==1 and x.size(1)==128:
            gate_schedule = down_schedule = {"MODE":1162,"PERSISTENT_MULTIPLIER":8}
        elif expected==12 and x.size(1)==384:
            gate_schedule = down_schedule = {"MODE":1322,"PERSISTENT_MULTIPLIER":4}
        elif expected==16 and x.size(1)==512:
            gate_schedule = {"MODE":1642,"PERSISTENT_MULTIPLIER":12}
            down_schedule = {"MODE":1642,"PERSISTENT_MULTIPLIER":4}
    up = x.new_empty((*x.shape[:2], w1.size(1)), dtype=torch.bfloat16)
    dg.m_grouped_w4a8_gemm_nt_masked_hipc(
        (x, scale),
        (w1, s1),
        up,
        live,
        expected,
        config=gate_schedule,
    )
    if tuned and up.shape in ((33, 256, 4096), (33, 128, 4096), (33, 384, 4096), (33, 512, 4096)) and live.shape == (33,) and live.is_contiguous():
        from .hs_live import quant
        q, r = quant(up, live, p=256, w=4)
    else:
        q, r = glm54_ops.quant(up, swiglu=True, counts=live)
    down = x.new_empty((*x.shape[:2], w2.size(1)), dtype=torch.bfloat16)
    dg.m_grouped_w4a8_gemm_nt_masked_hipc(
        (q, r.unsqueeze(-1)),
        (w2, s2),
        down,
        live,
        expected,
        config=down_schedule,
    )
    return down



def expert_partial(expert, h, layer, project, local, transport, permutations, *, shared_stream=None, split_shared=False, early_shared=False):
    rows = len(h)
    tile = 256 if rows <= 2 else 512 if rows <= 8 else 1024 if rows <= 12 else 2048
    message = packet(h, layer, local=local, tile=tile, permutations=permutations)
    gathered = message.new_empty((rows * 8, PACKET))
    if shared_stream is not None:
        shared_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(shared_stream):
            shared_up = project(h, layer["gate_up"])
            if not split_shared or early_shared:
                common = project(shared_up, layer["down"], swiglu=True)
    if transport is None:
        work = dist.all_gather_into_tensor(gathered, message, group=expert.group, async_op=True)
    else:
        transport.packet(message, True)
    if shared_stream is None:
        common = project(project(h, layer["gate_up"]), layer["down"], swiglu=True)
    if transport is None:
        work.wait()
    else:
        transport.packet(gathered, False)
    total = rows * 8
    cap = ((total + 127) // 128) * 128
    first = expert.e * expert.rank
    a = message.new_empty((expert.e, cap, HIDDEN), dtype=torch.int8)
    scale = message.new_empty((expert.e, cap, 1), dtype=torch.float32)
    live = message.new_zeros(expert.e, dtype=torch.int32)
    indices = torch.empty((total, TOP), device=h.device, dtype=torch.int32)
    words = gathered.view(torch.int32)
    floats = gathered.view(torch.float32)
    pack_wire[(total * TOP,)](
        gathered, words, floats, indices, live, a, scale, first, expert.e, cap, HIDDEN, TOP, PACKET
    )
    down = scheduled_products(a, scale, live, layer["packed"], max(1, (total + 31) // 32),
                              tuned=split_shared)
    if split_shared and not early_shared:
        # Share Gate/Up with dispatch. Release Down alongside return writes.
        shared_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(shared_stream):
            common = project(shared_up, layer["down"], swiglu=True)
    if transport is not None:
        if shared_stream is not None:
            return transport.merge(down, words, indices, common, shared_stream=shared_stream), None
        return transport.merge(down, words, indices, common), None
    partial = h.new_empty((total, HIDDEN), dtype=torch.float32)
    merge_wire[(total, 24)](
        down,
        words,
        floats,
        indices,
        partial,
        first,
        expert.e,
        cap,
        HIDDEN,
        TOP,
        PACKET,
        enable_fp_fusion=False,
    )
    return partial, common


@triton.jit
def _ordered_sum(Received, Shared, Output, N: tl.constexpr):
    # Reproduce the single-request rank-0 FP32 addition order measured on
    # the gfx938 eight-card reference. Keep it fixed across DP migrations.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    acc = tl.load(Received + N + i)
    for source in tl.static_range(7):
        rank = (3, 2, 4, 6, 5, 7, 0)[source]
        acc += tl.load(Received + rank * N + i)
    tl.store(Output + i, acc + tl.load(Shared + i).to(tl.float32))


def ordered_sum(received, shared):
    """Combine eight source-major FP32 partials with the local shared expert."""
    out = torch.empty_like(shared)
    _ordered_sum[(out.numel() // 256,)](received, shared, out, out.numel())
    return out


def prompt_mlp(expert, h, layer, valid, project, layout=None, *, skip_zero=False, ordered=False):
    """Bound masked-GEMM scratch while keeping CP, routing and reduction intact."""
    from hcu_vllm_das.parallel.glm54_decode.moe import local_moe

    if ordered and layout is not None:
        raise ValueError("Ordered IFB reduction requires rank-major rows")
    gathered = h.new_empty((8 * len(h), 6144))
    dist.all_gather_into_tensor(gathered, h.contiguous(), group=expert.group)
    x = gathered[:valid] if layout is None else gathered.index_select(0, layout.live)
    ids, weights = expert.route(x, layer)
    local = (ids - expert.e * expert.rank).int().contiguous()
    if skip_zero:
        # The IFB graph zeros padding before the bias-free MLP. Exclude these
        # rows from pack8's atomic counts without changing collective shapes.
        local.masked_fill_(x.abs().amax(dim=-1, keepdim=True) == 0, -1)
    rows_out = len(gathered) if layout is None else layout.stride * 8
    partial = h.new_zeros((rows_out, 6144), dtype=torch.float32)
    for begin in range(0, valid, 512):
        rows = slice(begin, min(valid, begin + 512))
        values = local_moe(x[rows], local[rows], weights[rows], layer["packed"])
        if layout is None:
            partial[rows].copy_(values)
        else:
            partial.index_copy_(0, layout.dest[rows], values)
    if ordered:
        # IFB sends a request to any DP rank. RCCL reduce-scatter varies the
        # FP32 sum order with the destination, which can change BF16 rounding.
        # Receive each source separately and use the decode reduction order.
        received = torch.empty_like(partial)
        work = dist.all_to_all_single(received, partial, group=expert.group, async_op=True)
    else:
        routed = partial.new_empty((rows_out // 8, 6144))
        work = dist.reduce_scatter_tensor(routed, partial, group=expert.group, async_op=True)
    common = project(project(h, layer["gate_up"]), layer["down"], swiglu=True)
    work.wait()
    if ordered:
        return ordered_sum(received, common)
    if layout is not None:
        from hcu_vllm_das.parallel.glm54_parallel import gather
        routed = gather(routed, expert.group).index_select(0, layout.owned)
        common = common[:len(routed)]
    return (common.float() + routed).bfloat16()
