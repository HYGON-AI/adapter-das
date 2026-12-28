# SPDX-License-Identifier: Apache-2.0
"""Rank-local DSA for vLLM-owned DP Decode graphs."""
import torch
import triton
import triton.language as tl

from .model import TOP_K


# N changes on each chunk and draft step. It also sets the row stride.
@triton.jit(do_not_specialize=["N"], do_not_specialize_on_alignment=["N"])
def _scores(Query, Page, Weight, Table, Positions, Scores,
            STRIDE: tl.constexpr, BLOCK: tl.constexpr, N, TILE: tl.constexpr):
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
    k = tl.load(Page + ids[:, None] * 128 + c[None, :], live[:, None], 0.)
    weights = tl.load(Weight + row * 32 + h)
    logits = tl.maximum(tl.dot(q, tl.trans(k)), 0.)
    score = tl.sum(logits * weights[:, None], 0)
    tl.store(Scores + row * N + t, score, live)


def select(q, page, weights, positions, table, block, dense, limit, *, logical=False):
    """Keep the workspace linear in context, without expanding all 32 heads."""
    scores = torch.full((len(q), limit), -torch.inf, device=q.device, dtype=torch.float32)
    _scores[(triton.cdiv(limit, 128), len(q))](
        q.contiguous(), page, weights.contiguous(), table, positions, scores,
        table.stride(0), block, limit, 128,
    )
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
