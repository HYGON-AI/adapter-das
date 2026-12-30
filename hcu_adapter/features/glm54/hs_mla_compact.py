# SPDX-License-Identifier: Apache-2.0
"""gfx938 FlashMLA, 4 to 48 rows. Keep compact FP8 probabilities, not FP32 partial outputs."""
import torch
import triton
import triton.language as tl


@triton.jit
def _exp2(x):
    return tl.inline_asm_elementwise("v_exp_f32 $0, $1", constraints="=v,v", args=[x],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _log2(x):
    return tl.inline_asm_elementwise("v_log_f32 $0, $1", constraints="=v,v", args=[x],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _recip(x):
    return tl.inline_asm_elementwise("v_rcp_f32 $0, $1", constraints="=v,v", args=[x],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _qk(Q, K, Sq, Sk, P, Factor, Lse, N: tl.constexpr):
    page = tl.program_id(0)
    row = page // N
    h = tl.arange(0, 64)
    k = tl.arange(0, 64)
    sq = tl.load(Sq + row)
    sk = tl.load(Sk)
    acc = tl.full((64, 64), 0., tl.float32)
    for i in tl.static_range(9):
        d = i * 64 + tl.arange(0, 64)
        q = tl.load(Q + (row * 64 + h[:, None]) * 576 + d[None, :])
        x = tl.load(K + (page * 64 + k[:, None]) * 576 + d[None, :])
        acc = tl.dot(q, tl.trans(x), acc)
    peak = tl.max(acc, 1)
    scale = sq * sk * 0.09016844005556021  # log2(e) / 16
    p = _exp2(tl.fma(acc, scale, -(peak * scale)[:, None]))
    tl.store(P + (page * 64 + h[:, None]) * 64 + k[None, :], p.to(tl.float8e4nv))

    # DTK accumulates four columns followed by four at offset +32. Preserve
    # lane order, then reduce the eight lanes via XOR distances 2, 1, 4.
    sub = tl.permute(tl.reshape(p, (64, 2, 8, 4)), (0, 2, 1, 3))
    even, odd = tl.split(tl.reshape(sub, (64, 8, 4, 2)))
    a0, a2 = tl.split(tl.reshape(even, (64, 8, 2, 2)))
    a1, a3 = tl.split(tl.reshape(odd, (64, 8, 2, 2)))
    v0, v4 = tl.split(a0)
    v1, v5 = tl.split(a1)
    v2, v6 = tl.split(a2)
    v3, v7 = tl.split(a3)
    s = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7
    a, b = tl.split(tl.permute(tl.reshape(s, (64, 2, 2, 2)), (0, 1, 3, 2)))
    a, b = tl.split(a + b)
    a, b = tl.split(a + b)
    total = a + b
    lse = tl.fma(peak, sq * sk * 0.0625, _log2(total) * 0.6931471805599453)
    tl.store(Factor + page * 64 + h, _recip(total) * sk)
    tl.store(Lse + page * 64 + h, lse)


@triton.jit
def _natural_exp(x):
    # The combine kernel converts back to FP32 *after* multiplying by log2(e).
    log2e = tl.full((), 0x3ff71547652b82fe, tl.int64).to(tl.float64, bitcast=True)
    return _exp2((x.to(tl.float64) * log2e).to(tl.float32))


@triton.jit
def _weights(Lse, Alpha, N: tl.constexpr, H: tl.constexpr):
    pid = tl.program_id(0)
    h = pid * H + tl.arange(0, H)
    i = tl.arange(0, 64)
    offsets = ((pid // (64 // H)) * N + i[:, None]) * 64 + h[None, :] % 64
    x = tl.load(Lse + offsets, i[:, None] < N, -float("inf"))
    peak = tl.max(x, 0)
    s = _natural_exp(x - peak[None, :])
    for j in tl.static_range(6):
        left, right = tl.split(tl.permute(tl.reshape(s, (2, 32 >> j, H)), (1, 2, 0)))
        s = left + right
    logsum = _log2(tl.reshape(s, (H,))) * 0.6931471805599453 + peak
    tl.store(Alpha + offsets, _natural_exp(x - logsum[None, :]), i[:, None] < N)


@triton.jit
def _finish(P, KV, Factor, Alpha, Y, N: tl.constexpr, H: tl.constexpr, T: tl.constexpr,
            U: tl.constexpr):
    pid = tl.program_id(0)
    nt: tl.constexpr = 512 // T
    nh: tl.constexpr = 64 // H
    row = pid // (nt * nh)
    tile = pid % (nt * nh)
    h = tile // nt * H + tl.arange(0, H)
    v = tile % nt * T + tl.arange(0, T)
    k = tl.arange(0, 64)
    acc = tl.full((H, T), 0., tl.float32)
    for i in tl.range(0, N, loop_unroll_factor=U):
        page = row * N + i
        p = tl.load(P + (page * 64 + h[:, None]) * 64 + k[None, :])
        x = tl.load(KV + (page * 64 + k[:, None]) * 576 + v[None, :])
        scale = tl.load(Factor + page * 64 + h)
        alpha = tl.load(Alpha + page * 64 + h)
        # The rounded partial must be multiplied first. Distributing the factor
        # over alpha changes the accumulation even with identical Q scales.
        partial = tl.dot(p, x) * scale[:, None]
        acc = tl.fma(partial, alpha[:, None], acc)
    tl.store(Y + (row * 64 + h[:, None]) * 512 + v[None, :], acc)


class Batch:
    """One immutable launch plan for full 2048 or 2176 token banks."""

    def __init__(self, m, length):
        self.dev = torch.cuda.current_device()
        if torch.cuda.get_device_properties(self.dev).gcnArchName.split(':')[0] != "gfx938":
            raise RuntimeError("compact FlashMLA requires gfx938")
        if m not in (4, 8, 12, 16, 32, 48, 64) or length not in (2048, 2176):
            raise ValueError("unsupported FlashMLA shape")
        self.m = m
        self.length = length

    def __call__(self, q, kv, sq, sk):
        if (torch.cuda.current_device() != self.dev or q.shape != (self.m, 1, 64, 576)
                or kv.shape != (self.m, self.length, 576) or sq.shape != (self.m,) or sk.shape != (1,)
                or q.dtype != torch.float8_e4m3fn or kv.dtype != q.dtype
                or sq.dtype != torch.float32 or sk.dtype != torch.float32
                or not all(x.is_cuda and x.device.index == self.dev and x.is_contiguous()
                           for x in (q, kv, sq, sk))):
            raise ValueError("unexpected FlashMLA input layout or device")
        n = self.length // 64
        pages = self.m * n
        p = q.new_empty((pages, 64, 64))
        factor = sq.new_empty((pages, 64))
        lse = torch.empty_like(factor)
        alpha = torch.empty_like(factor)
        y = torch.empty((self.m, 64, 512), device=q.device, dtype=torch.bfloat16)
        _qk[(pages,)](q, kv, sq, sk, p, factor, lse, n, num_warps=2,
                      matrix_instr_nonkdim=16, enable_fp_fusion=False)
        _weights[(self.m * 8,)](lse, alpha, n, 8, num_warps=1, enable_fp_fusion=False)
        _finish[(self.m * 4,)](p, kv, factor, alpha, y, n, 64, 128, 2, num_warps=4,
                        num_stages=2, matrix_instr_nonkdim=16, enable_fp_fusion=False)
        return y
