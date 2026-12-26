# SPDX-License-Identifier: Apache-2.0
"""Device-side valid-prefix masking for a graph with fixed physical addresses."""

import torch
import triton
import triton.language as tl


@triton.jit
def _store_key(X, Bank, Position, Local, PITCH: tl.constexpr):
    b = tl.program_id(0)
    if b < tl.load(Local):
        c = tl.arange(0, 128)
        dest = (b * PITCH + tl.load(Position)) * 128 + c
        tl.store(Bank + dest, tl.load(X + b * 128 + c))


def store_key(key, keys, position, local):
    _store_key[(len(key),)](key.contiguous(), keys, position, local, keys.size(1))


@triton.jit
def _score(Q, K, W, Out, Length, Local, PITCH: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if b >= tl.load(Local):
        # Distinct, in-range TopK rows without touching the inactive key bank.
        tl.store(Out + b * PITCH + i, -i.to(tl.float32), i < PITCH)
        return
    length = tl.load(Length)
    j = tl.arange(0, 128)
    h = tl.arange(0, 32)
    k = tl.load(K + (b * PITCH + i[:, None]) * 128 + j[None, :], i[:, None] < length, 0.0)
    q = tl.load(Q + (b * 32 + h[:, None]) * 128 + j[None, :])
    w = tl.load(W + b * 32 + h)
    prod = tl.maximum(tl.dot(k, tl.trans(q)), 0.0) * 0.08838834764831845
    score = tl.sum(prod * w[None, :], 1)
    tl.store(Out + b * PITCH + i, tl.where(i < length, score, -float("inf")), i < PITCH)


def select(q, keys, w, length, local):
    b, pitch, d = keys.shape
    if not keys.is_contiguous() or d != 128 or q.shape != (b, 32, 128) or w.shape != (b, 32):
        raise ValueError("unexpected DSA layout")
    torch._assert_async(((length >= 2048) & (length <= pitch)).all(), "invalid DSA cursor")
    scores = q.new_empty(b, pitch, dtype=torch.float32)
    _score[(triton.cdiv(pitch, 128), b)](
        q.contiguous(), keys, w.contiguous(), scores, length, local, pitch, 128
    )
    return scores.topk(2048, dim=1, sorted=False).indices
