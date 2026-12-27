# SPDX-License-Identifier: Apache-2.0
"""Avoid copying EP packet fields between the collective and the expert kernels."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from hcu_vllm_das.parallel import glm54_ops
from hcu_vllm_das.parallel.glm54_decode import moe
from hcu_vllm_das.parallel.glm54_hipc import ct_quant

HIDDEN = 6144
TOP = 8
FIELD = 4
PACKET = HIDDEN + FIELD * (1 + 2 * TOP)


@triton.jit
def send_wire(
    X, S, IDs, Weights, Bytes, Words, Floats, H: tl.constexpr, TOPK: tl.constexpr, STRIDE: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.arange(0, 8192)
    x = tl.load(X + row * H + cols, cols < H, 0)
    tl.store(Bytes + row * STRIDE + cols, x, cols < H)
    meta = row * (STRIDE // 4) + H // 4
    i = tl.arange(0, TOPK)
    tl.store(Floats + meta, tl.load(S + row))
    tl.store(Words + meta + 1 + i, tl.load(IDs + row * TOPK + i).to(tl.int32))
    tl.store(Floats + meta + 1 + TOPK + i, tl.load(Weights + row * TOPK + i))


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
    Shared=None,
    TP_SHARED: tl.constexpr = False,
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
    if TP_SHARED:
        value += tl.load(Shared + row * H + cols).to(tl.float32)
    tl.store(Out + row * H + cols, value)


@triton.jit
def sum_received(Recv, Shared, Out, TOTAL: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    value = tl.full((256,), 0.0, tl.float32)
    for source in tl.static_range(8):
        value += tl.load(Recv + source * TOTAL + i, i < TOTAL, 0).to(tl.float32)
    value += tl.load(Shared + i, i < TOTAL, 0).to(tl.float32)
    tl.store(Out + i, value, i < TOTAL)


def exchange_fp32(partial, shared, group=None):
    received = torch.empty_like(partial)
    dist.all_to_all_single(received, partial, group=group)
    out = torch.empty_like(shared)
    sum_received[(triton.cdiv(out.numel(), 256),)](received, shared, out, out.numel())
    return out


def scheduled_products(x, scale, live, packed, expected, *, gate_only=False):
    import deepgemm as dg

    w1, w2, s1, s2 = packed
    schedule = {"MODE": 1162, "PERSISTENT_MULTIPLIER": 8}
    gate_schedule = {"MODE": 1161, "PERSISTENT_MULTIPLIER": 8} if gate_only else schedule
    up = x.new_empty((*x.shape[:2], w1.size(1)), dtype=torch.bfloat16)
    dg.m_grouped_w4a8_gemm_nt_masked_hipc(
        (x, scale),
        (w1, s1),
        up,
        live,
        expected,
        config=gate_schedule,
    )
    q, r = glm54_ops.quant(up, swiglu=True, counts=live)
    down = x.new_empty((*x.shape[:2], w2.size(1)), dtype=torch.bfloat16)
    dg.m_grouped_w4a8_gemm_nt_masked_hipc(
        (q, r.unsqueeze(-1)),
        (w2, s2),
        down,
        live,
        expected,
        **({} if gate_only else {"config": schedule}),
    )
    return down


def expert_mlp(
    expert,
    h,
    layer,
    project,
    *,
    valid_rows,
    ipc_merge=None,
    packet_plan=None,
    serial_shared=False,
    gate_only=False,
):
    def shared():
        return project(project(h, layer["gate_up"]), layer["down"], swiglu=True)

    if "packed" not in layer:
        return shared()
    rows = len(h)
    if packet_plan is None:
        ids, weights = expert.route(h, layer)
        if valid_rows is not None and valid_rows < rows * 8:
            row_ids = torch.arange(rows, device=h.device) + expert.rank * rows
            ids = ids.masked_fill(row_ids[:, None] >= valid_rows, -1)
        x, s = ct_quant(h)
        packet = x.new_empty((rows, PACKET))
        send_wire[(rows,)](
            x,
            s,
            ids,
            weights,
            packet,
            packet.view(torch.int32),
            packet.view(torch.float32),
            HIDDEN,
            TOP,
            PACKET,
        )
    else:
        from routed_packet import packet as make_packet

        tile, warps = packet_plan
        packet = make_packet(h, layer, local=valid_rows, tile=tile, warps=warps)
    gathered = packet.new_empty((rows * 8, PACKET))
    work = dist.all_gather_into_tensor(gathered, packet, group=expert.group, async_op=True)
    if serial_shared:
        work.wait()
    common = shared()
    if not serial_shared:
        work.wait()

    total = rows * 8
    cap = ((total + 127) // 128) * 128
    first = expert.e * expert.rank
    a = packet.new_empty((expert.e, cap, HIDDEN), dtype=torch.int8)
    scale = packet.new_empty((expert.e, cap, 1), dtype=torch.float32)
    live = packet.new_zeros(expert.e, dtype=torch.int32)
    indices = torch.empty((total, TOP), device=h.device, dtype=torch.int32)
    words = gathered.view(torch.int32)
    floats = gathered.view(torch.float32)
    pack_wire[(total * TOP,)](
        gathered, words, floats, indices, live, a, scale, first, expert.e, cap, HIDDEN, TOP, PACKET
    )
    if gate_only:
        down = scheduled_products(a, scale, live, layer["packed"], max(1, (total + 31) // 32), gate_only=True)
    else:
        down = moe.products(a, scale, live, layer["packed"], max(1, (total + 31) // 32))
    if ipc_merge is not None:
        return ipc_merge(down, words, indices, common)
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
        None,
        False,
        enable_fp_fusion=False,
    )
    return exchange_fp32(partial, common, expert.group)
