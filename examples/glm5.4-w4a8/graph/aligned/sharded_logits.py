# SPDX-License-Identifier: Apache-2.0
"""A greedy-only reduction for a contiguous vocabulary sharded across TP ranks."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

TOKEN_BITS = 18
TOKEN_MASK = (1 << TOKEN_BITS) - 1


def greedy(text, rows):
    partial = F.linear(rows, text.head)
    if len(text.head) * dist.get_world_size(text.tp) > TOKEN_MASK + 1:
        raise ValueError("vocabulary does not fit the greedy reduction")
    torch._assert_async(torch.isfinite(partial).all(), "invalid logits")
    score, local_index = partial.max(dim=-1)
    score = torch.where(score == 0, 0, score).float()
    bits = score.view(torch.int32).to(torch.int64)
    ordered = torch.where(bits < 0, (~bits) & 0xFFFFFFFF, bits ^ 0x80000000)
    global_index = local_index + text.rank * len(text.head)
    # Lexicographic maximum of score and inverted token ID gives the same
    # smallest-index tie break as argmax on concatenated shards.
    key = (ordered << TOKEN_BITS) | (TOKEN_MASK - global_index)
    dist.all_reduce(key, op=dist.ReduceOp.MAX, group=text.tp)
    return TOKEN_MASK - (key & TOKEN_MASK)
