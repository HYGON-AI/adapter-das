# SPDX-License-Identifier: Apache-2.0
"""Stage the current DP row locally. Replicate all 106 writes in one collective."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _gather_blocks(Main, Tail, Current, Rows, Positions, Out, slot,
                   N: tl.constexpr, GROUP: tl.constexpr):
    # Load 576-byte KV rows in groups. The final row of each bank is still
    # in the rank-local update buffer, pending the end-of-step AllGather.
    batch = tl.program_id(1)
    start = tl.program_id(0) * GROUP
    pos = tl.load(Positions + batch).to(tl.int32)
    limit = pos
    if N > 2048:
        limit = pos + tl.minimum(pos + 1, 128)
    if start > limit:
        return
    t = start + tl.arange(0, GROUP)
    live = t <= limit
    logical = t
    if N > 2048:
        logical = tl.where(t > pos, t - tl.minimum(pos + 1, 128), t)
    physical = tl.load(Rows + batch * 2048 + logical, live, 0).to(tl.int32)
    stride: tl.constexpr = 576 // 8
    src = Main + physical * stride
    local = Current + (batch * 106 + slot) * stride
    if N > 2048:
        src = tl.where(t > pos, Tail + physical * stride, src)
        src = tl.where(logical == pos, tl.where(t > pos, local, local - 28 * stride), src)
    else:
        src = tl.where(logical == pos, local, src)
    c = tl.arange(0, 128)
    mask = live[:, None] & (c[None, :] < stride)
    x = tl.load(tl.multiple_of(src, 2)[:, None] + c[None, :], mask, 0)
    tl.store(Out + (batch * N + t[:, None]) * stride + c[None, :], x, mask)


@triton.jit
def _scatter(Pointers, Slots, Payload):
    row = tl.program_id(0)
    slot = tl.program_id(1)
    pos = tl.load(Slots + row)
    base = tl.load(Pointers + slot).to(tl.pointer_type(tl.uint8))
    col = tl.arange(0, 1024)
    code = tl.load(Payload + (row * 106 + slot) * 576 + col, col < 576, 0)
    tl.store(base + pos * 576 + col, code, col < 576)


class StepKV:
    def __init__(self, pages, width, device):
        self.pointers = torch.tensor([page.data.data_ptr() for page in pages], device=device)
        self.current = torch.empty((width, 106, 576), device=device, dtype=torch.uint8)
        self.valid = torch.empty((106, width), device=device, dtype=torch.bool)

    def stage(self, slot, kv, latent, cs):
        _stage[(len(kv),)](kv, latent, *cs, self.current, self.valid, slot, kv.stride(0),
                           enable_fp_fusion=False)

    def read(self, main, tail, rows, positions, slot):
        n = 2176 if tail is not None else 2048
        out = self.current.new_empty((len(rows), n, 576))
        dtype = torch.int64
        _gather_blocks[(triton.cdiv(n, 8), len(rows))](
            main.data.view(dtype), None if tail is None else tail.data.view(dtype),
            self.current.view(dtype), rows, positions, out.view(dtype), slot, n, 8,
            num_warps=2,
        )
        return out

    def commit_local(self, slots):
        torch._assert_async(self.valid.all(), "dense KV exceeds E4M3 range")
        _scatter[(len(slots), 106)](self.pointers, slots, self.current)

    def commit(self, group, slots):
        torch._assert_async(self.valid.all(), "dense KV exceeds E4M3 range")
        payload = self.current.new_empty((len(slots), 106, 576))
        dist.all_gather_into_tensor(payload, self.current, group=group)
        _scatter[(len(slots), 106)](self.pointers, slots, payload)


@triton.jit
def rounded_rope(X, Cos, Sin, request, c, mask):
    pair = c % 64 // 2
    a = tl.load(X + 2 * pair, mask, 0).to(tl.float32)
    b = tl.load(X + 2 * pair + 1, mask, 0).to(tl.float32)
    x = tl.load(Cos + request * 32 + pair).to(tl.float32)
    y = tl.load(Sin + request * 32 + pair).to(tl.float32)
    ar = (a * x).to(tl.bfloat16).to(tl.float32)
    bi = (b * y).to(tl.bfloat16).to(tl.float32)
    br = (b * x).to(tl.bfloat16).to(tl.float32)
    ai = (a * y).to(tl.bfloat16).to(tl.float32)
    return tl.where(c % 2 == 0, ar - bi, br + ai).to(tl.bfloat16).to(tl.float32)



@triton.jit
def _stage(KV, Latent, Cos, Sin, Current, Valid, slot, STRIDE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, 1024)
    val = tl.load(Latent + row * 512 + cols, cols < 512, 0).to(tl.float32)
    rot = rounded_rope(KV + row * STRIDE + 512, Cos, Sin, row, cols, (cols >= 512) & (cols < 576))
    v = tl.where(cols < 512, val, rot)
    ok = tl.sum(((cols < 576) & ~(tl.abs(v) <= 448)).to(tl.int32), 0) == 0
    tl.store(Valid + slot * tl.num_programs(0) + row, ok)
    code = v.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tl.store(Current + (row * 106 + slot) * 576 + cols, code, cols < 576)


@triton.jit
def _peaks(Q, Latent, Cos, Sin, X, Peak, M: tl.constexpr):
    head = tl.program_id(0)
    row = tl.program_id(1)
    c = tl.arange(0, 1024)
    v = tl.load(Latent + (head * M + row) * 512 + c, c < 512, 0).to(tl.float32)
    rot = rounded_rope(Q + (row * 64 + head) * 256 + 192, Cos, Sin, row, c, (c >= 512) & (c < 576))
    value = tl.where(c < 512, v, rot)
    tl.store(X + (row * 64 + head) * 576 + c, value, c < 576)
    tl.store(Peak + row * 64 + head, tl.max(tl.abs(value), 0))


@triton.jit
def _quant_q(X, Peak, Out, Scale):
    row = tl.program_id(1)
    head = tl.program_id(0)
    maxima = tl.load(Peak + row * 64 + tl.arange(0, 64))
    # Match ATen's FP32 tensor / scalar lowering, including one-ULP
    # differences from division. A changed scale also changes FP8 ties.
    scale = tl.maximum(tl.max(maxima, 0), 1.0e-12) * (1.0 / 448.0)
    if head == 0:
        tl.store(Scale + row, scale)
    c = tl.arange(0, 1024)
    offset = (row * 64 + head) * 576 + c
    value = tl.load(X + offset, c < 576, 0).to(tl.float32)
    codes = tl.minimum(448., tl.maximum(-448., tl.div_rn(value, scale)))
    tl.store(Out + offset, codes.to(tl.float8e4nv).to(tl.uint8, bitcast=True), c < 576)


@triton.jit
def _absorb(X, W, O, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
            S: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Retain head-major layout for the per-request scale calculation.
    i = tl.program_id(2) * 16 + tl.arange(0, 16)
    j = tl.program_id(0) * BN + tl.arange(0, BN)
    h = tl.program_id(1)
    v = tl.full((16, BN), 0., tl.float32)
    for step in range(K // BK):
        c = step * BK + tl.arange(0, BK)
        x = tl.load(X + (i[:, None] * 64 + h) * S + c[None, :], i[:, None] < M, 0.)
        w = tl.load(W + (h * K + c[:, None]) * N + j[None, :])
        v = tl.dot(x, w, v)
    tl.store(O + (h * M + i[:, None]) * N + j[None, :], v, i[:, None] < M)


def prepare_query(q, wk, cs):
    m = len(q)
    if m >= 4:
        latent = q.new_empty((64, m, 512))
        _absorb[(4, 64, triton.cdiv(m, 16))](q, wk, latent, m, 512, 192, 256, 128, 32,
                         num_warps=4, matrix_instr_nonkdim=16, enable_fp_fusion=False)
    else:
        latent = torch.bmm(q[:, :, :192].transpose(0, 1), wk)
    x = q.new_empty((m, 1, 64, 576))
    out = torch.empty_like(x, dtype=torch.uint8)
    peaks = q.new_empty((m, 64), dtype=torch.float32)
    scales = peaks.new_empty(m)
    _peaks[(64, m)](q, latent, *cs, x, peaks, m, enable_fp_fusion=False)
    _quant_q[(64, m)](x, peaks, out, scales, enable_fp_fusion=False)
    return out.view(torch.float8_e4m3fn), scales
