# SPDX-License-Identifier: Apache-2.0
"""Rank-local DSA for vLLM-owned DP Decode graphs."""
import torch
import triton
import triton.language as tl

from .model import TOP_K
from .hs_profile import LIMITS, draft_pitch
from .hs_dsa10 import offset as packed_offset


# N changes on each chunk and draft step. It also sets the row stride.
@triton.jit(do_not_specialize=["N"], do_not_specialize_on_alignment=["N"])
def _scores(Query, Page, Weight, Table, Positions, Scores,
            STRIDE: tl.constexpr, BLOCK: tl.constexpr, N, TILE: tl.constexpr, PITCH: tl.constexpr = 0, PACKED: tl.constexpr = False):
    row = tl.program_id(1)
    start = tl.program_id(0) * TILE
    pos = tl.load(Positions + row)
    if start > pos:
        return
    t = start + tl.arange(0, TILE)
    live = (t <= pos) & (t < N)
    b = tl.load(Table + row * STRIDE + t // BLOCK, live, 0)
    ids = b.to(tl.int64) * BLOCK + t % BLOCK
    h = tl.arange(0, 32)
    c = tl.arange(0, 128)
    q = tl.load(Query + (row * 32 + h[:, None]) * 128 + c[None, :])
    k = tl.load(Page + (packed_offset(ids[:, None], c[None, :]) if PACKED else ids[:, None] * 128 + c[None, :]), live[:, None], 0.)
    weights = tl.load(Weight + row * 32 + h)
    logits = tl.maximum(tl.dot(q, tl.trans(k)), 0.)
    score = tl.sum(logits * weights[:, None], 0)
    tl.store(Scores + row * (PITCH if PITCH else N) + t, score, live)


def select(q, page, weights, positions, table, block, dense, limit, *, logical=False, owners=None, radix=False, transpose=False, packed_update=None):
    """Keep the workspace linear in context, without expanding all 32 heads."""
    use_radix = radix and draft_pitch(limit) and (owners is not None or len(q) in (8, 16, 32, 48, 64))
    # Eager draft length grows at every token. Keep the radix specialization
    # fixed while _scores still masks page reads to the true length and position.
    pitch = draft_pitch(limit) if use_radix and owners is None else 0
    direct = use_radix and transpose and owners is not None and len(q) in range(4, 65 if limit==5120 else 49 if limit==66560 else 33, 4) and limit in LIMITS
    scores = torch.empty((len(q), pitch or limit), device=q.device, dtype=torch.float32)
    if not direct:
        scores.fill_(-torch.inf)
    args = (q.contiguous(), page, weights.contiguous(), table, positions, scores)
    if packed_update is not None:
        if not (direct and block == 16):
            raise RuntimeError("Packed target pages require the HiSparse MTP3 selector")
        from .hs_dsa10 import update_score
        update_score(*args, owners, *packed_update)
    if direct:
        if packed_update is None:
            from .hs_scan import scan
            scan[(limit // 64, len(q) // 4)](*args, owners, table.stride(0), limit, block, False, False, num_warps=4)
    elif owners is not None and len(q) in (32, 48):
        from .hs_index import joint
        joint[(triton.cdiv(limit, 64), 8)](*args, owners, table.stride(0), limit, block,
                                          64, False, 4 if len(q) == 32 else 2, len(q) // 8,
                                          transpose and len(q) == 32, num_warps=4)
    elif owners is not None and len(q) == 16:
        _score_group[(len(q) // 4, triton.cdiv(limit, 64))](*args, owners, table.stride(0), limit, block, packed_update is not None)
    else:
        _scores[(triton.cdiv(limit, 128), len(q))](*args, table.stride(0), block, limit, 128, pitch, packed_update is not None)
    if use_radix:
        from .hs_radix import select_ids
        ids = select_ids(scores)
    else:
        ids = scores.topk(TOP_K, sorted=False).indices.sort(dim=-1).values
    # A short row's unused topk results may point past the end of the table.
    ids = ids.clamp_max(positions[:, None])
    if logical:
        # Hybrid KV groups need independent logical-to-physical translation.
        return torch.where(positions[:, None] < TOP_K, dense, ids)
    physical = table.gather(1, ids // block).long() * block + ids % block
    return torch.where(positions[:, None] < TOP_K, dense, physical)


def read(main, tail, rows, window, positions):
    """FlashMLA sees selected keys followed by the separate second-cycle SWA bank."""
    values = main.data.index_select(0, rows.flatten()).view(len(rows), TOP_K, 576)
    if tail is None:
        return values
    extra = tail.data.index_select(0, window.flatten()).view(len(rows), 128, 576)
    # Short rows place SWA immediately after their live main bank.
    start = (positions + 1).clamp_max(TOP_K)
    offsets = start[:, None] + torch.arange(128, device=rows.device)
    joined = torch.cat((values, extra), 1)
    return joined.scatter_(1, offsets[:, :, None].expand_as(extra), extra)


@triton.jit
def _score_group(Q, P, W, T, Pos, Y, Owners, STR: tl.constexpr, N: tl.constexpr, B: tl.constexpr, PACKED: tl.constexpr = False):
    # Routing can change between replays. Only the same live owner may share
    # a paged K tile. Incomplete groups (including padding) read per row.
    row = tl.program_id(0) * 4
    start = tl.program_id(1) * 64
    t = start + tl.arange(0, 64)
    h = tl.arange(0, 32)
    c = tl.arange(0, 128)
    r = row + tl.arange(0, 4)
    lanes = tl.load(Owners + r)
    positions = tl.load(Pos + r)
    end = tl.max(positions, 0)
    if start > end:
        return
    if (tl.min(lanes, 0) >= 0) & (tl.min(lanes, 0) == tl.max(lanes, 0)):
        valid = (t <= end) & (t < N)
        block = tl.load(T + row * STR + t // B, valid, 0)
        ids = block.to(tl.int64) * B + t % B
        k = tl.load(P + (packed_offset(ids[:, None], c[None, :]) if PACKED else ids[:, None] * 128 + c[None, :]), valid[:, None], 0.)
        for v in tl.static_range(4):
            a = row + v
            q = tl.load(Q + (a * 32 + h[:, None]) * 128 + c[None, :])
            w = tl.load(W + a * 32 + h)
            logits = tl.maximum(tl.dot(q, tl.trans(k)), 0.)
            live = (t <= tl.load(Pos + a)) & (t < N)
            tl.store(Y + a * N + t, tl.sum(logits * w[:, None], 0), live)
    else:
        for a in range(row, row + 4):
            live = (t <= tl.load(Pos + a)) & (t < N)
            block = tl.load(T + a * STR + t // B, live, 0)
            ids = block.to(tl.int64) * B + t % B
            k = tl.load(P + (packed_offset(ids[:, None], c[None, :]) if PACKED else ids[:, None] * 128 + c[None, :]), live[:, None], 0.)
            q = tl.load(Q + (a * 32 + h[:, None]) * 128 + c[None, :])
            w = tl.load(W + a * 32 + h)
            logits = tl.maximum(tl.dot(q, tl.trans(k)), 0.)
            tl.store(Y + a * N + t, tl.sum(logits * w[:, None], 0), live)
