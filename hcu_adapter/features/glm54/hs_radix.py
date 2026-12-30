# SPDX-License-Identifier: Apache-2.0
"""Stable sparse index selection. No CPU reads or data-dependent allocations."""
import torch
import triton
import triton.language as tl


@triton.jit
def _ordered(ptr, i, n: tl.constexpr):
    x = tl.load(ptr + i, i < n, -float("inf"))
    bits = x.to(tl.uint32, bitcast=True)
    return tl.where(bits >> 31 != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)


@triton.jit
def _hist(X, Prefix, Hist, N: tl.constexpr, B: tl.constexpr, T: tl.constexpr, SHIFT: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    i = tile * B + tl.arange(0, B)
    key = _ordered(X + row * N, i, N)
    valid = i < N
    if SHIFT != 24:
        prefix = tl.load(Prefix + 2 * row).to(tl.uint32)
        valid = valid & ((key >> (SHIFT + 8)) == (prefix >> (SHIFT + 8)))
    digit = ((key >> SHIFT) & 255).to(tl.int32)
    # Avoid contended atomics for low-entropy tiles. Test the digit only
    # after filtering the prefix. Invalid and empty tiles add no counts.
    lo = tl.min(tl.where(valid, digit, 256), 0)
    hi = tl.max(tl.where(valid, digit, -1), 0)
    if lo >= hi:
        size = tl.sum(valid.to(tl.int32), 0)
        counts = tl.where(tl.arange(0, 256) == lo, size, 0)
    else:
        counts = tl.histogram(digit, 256, mask=valid)
    tl.store(Hist + (row*T + tile)*256 + tl.arange(0, 256), counts)


@triton.jit
def _cut(Hist, Prefix, T: tl.constexpr, P: tl.constexpr, SHIFT: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 256)
    i = tl.arange(0, P)
    h = tl.load(Hist + (row*T+i[:,None])*256+j[None,:], i[:,None] < T, 0)
    counts = tl.sum(h.to(tl.int32), 0)
    high = tl.cumsum(counts, 0, reverse=True) - counts
    rank = 2048
    prefix = 0
    if SHIFT != 24:
        rank = tl.load(Prefix + 2*row + 1)
        prefix = tl.load(Prefix + 2*row)
    selected = (high < rank) & (high + counts >= rank)
    digit = tl.sum(tl.where(selected, j, 0), 0)
    rest = tl.sum(tl.where(selected, rank - high, 0), 0)
    tl.store(Prefix + 2*row, prefix | (digit << SHIFT))
    tl.store(Prefix + 2*row + 1, rest)


@triton.jit
def _count(X, Prefix, Counts, N: tl.constexpr, B: tl.constexpr, T: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    i = tile * B + tl.arange(0, B)
    key = _ordered(X + row * N, i, N)
    cut = tl.load(Prefix + 2*row).to(tl.uint32)
    h = tl.sum(((key > cut) & (i < N)).to(tl.int32), 0)
    e = tl.sum(((key == cut) & (i < N)).to(tl.int32), 0)
    tl.store(Counts + row*2*T + tile, h)
    tl.store(Counts + row*2*T + tile + T, e)


@triton.jit
def _offset(Counts, Prefix, T: tl.constexpr, P: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, P)
    start = Counts + row*2*T + j
    h = tl.load(start, j < T, 0)
    e = tl.load(start + T, j < T, 0)
    quota = tl.load(Prefix + 2*row + 1)
    before = tl.cumsum(e, 0) - e
    take = tl.minimum(tl.maximum(quota - before, 0), e)
    size = h + take
    offset = tl.cumsum(size, 0) - size
    tl.store(start, offset, j < T)
    tl.store(start + T, tl.where(size > 0, take, -1), j < T)


@triton.jit
def _emit(X, Prefix, Counts, Out, N: tl.constexpr, B: tl.constexpr, T: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    take = tl.load(Counts + row*2*T + T + tile)
    if take < 0:
        return
    base = tl.load(Counts + row*2*T + tile)
    cut = tl.load(Prefix + 2*row).to(tl.uint32)
    i = tile * B + tl.arange(0, B)
    key = _ordered(X + row * N, i, N)
    eq = key == cut
    use = ((key > cut) | (eq & (tl.cumsum(eq.to(tl.int32), 0) <= take))) & (i < N)
    dest = base + tl.cumsum(use.to(tl.int32), 0) - 1
    tl.store(Out + row * 2048 + dest, i, use & (dest < 2048))


def select_ids(x, b=4096, warps=4):
    # Four MSD passes find the cutoff and rank within its tie group.
    # Prefix counts allocate disjoint outputs in ascending token order.
    # Every tile fits in a signed 16-bit histogram.
    if b not in (1024, 2048, 4096, 8192):
        raise ValueError("Unsupported radix tile")
    m,n = x.shape
    assert x.dtype == torch.float32 and x.is_cuda and x.is_contiguous() and 2048 <= n <= 148480
    t = triton.cdiv(n,b)
    prefix = x.new_empty((m,2),dtype=torch.int32)
    hist = x.new_empty((m,t,256),dtype=torch.int16)
    for shift in (24,16,8,0):
        _hist[(t,m)](x,prefix,hist,n,b,t,shift,num_warps=warps)
        _cut[(m,)](hist,prefix,t,triton.next_power_of_2(t),shift,num_warps=8)
    size = 1024
    t = triton.cdiv(n,size)
    counts = x.new_empty((m,2,t),dtype=torch.int32)
    out = x.new_empty((m,2048),dtype=torch.long)
    _count[(t,m)](x,prefix,counts,n,size,t,num_warps=2)
    _offset[(m,)](counts,prefix,t,triton.next_power_of_2(t),num_warps=1)
    _emit[(t,m)](x,prefix,counts,out,n,size,t,num_warps=4)
    return out
