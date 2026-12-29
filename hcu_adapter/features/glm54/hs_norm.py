# SPDX-License-Identifier: Apache-2.0
"""GLM residual-add and RMSNorm, with BF16 residual rounding before statistics."""
import torch
import triton
import triton.language as tl


@triton.jit
def _norm(X, Delta, W, Residual, Y, SX: tl.constexpr, D: tl.constexpr,
          BLOCK: tl.constexpr, MID: tl.constexpr, SPLIT: tl.constexpr):
    i = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    ok = col < D
    v = tl.load(X + i * SX + col, ok, 0.).to(tl.float32)
    if Delta is not None:
        v += tl.load(Delta + i * D + col, ok, 0.).to(tl.float32)
        v = v.to(tl.bfloat16).to(tl.float32)
        tl.store(Residual + i * D + col, v, ok)
    squares = v * v
    if SPLIT:
        squares = tl.sum(tl.reshape(squares,(BLOCK//4,4)),1)
    inv = tl.rsqrt(tl.sum(squares,0) * (1.0 / D) + 1.0e-5)
    y = v * inv
    if MID:
        y = y.to(tl.bfloat16).to(tl.float32)
    w = tl.load(W+col,ok,0.).to(tl.float32)
    tl.store(Y + i * D + col, y*w, ok)


def apply_norm(x, weight, delta=None, *, mid=False, warps=4, split=False):
    m,d=x.shape
    assert x.stride(-1)==1 and x.is_cuda and x.dtype==torch.bfloat16 and d in (512,2048,6144)
    assert weight.shape==(d,) and weight.is_contiguous() and weight.dtype==x.dtype and weight.device==x.device
    assert delta is None or (delta.shape==x.shape and delta.is_contiguous() and delta.device==x.device and delta.dtype==x.dtype)
    out=x.new_empty(m,d)
    res=torch.empty_like(out) if delta is not None else None
    _norm[(m,)](x,delta,weight,res,out,x.stride(0),d,triton.next_power_of_2(d),mid,split,
               num_warps=warps,enable_fp_fusion=False)
    return res,out


def graph_norm(x, weight, delta=None):
    """Opt-in wide path only. Restore ATen semantics on unsupported layouts."""
    d = x.shape[-1]
    if (x.ndim != 2 or not x.is_cuda or x.dtype != torch.bfloat16 or not x.shape[0]
            or x.stride(-1) != 1 or d not in (512, 2048, 6144)
            or weight.shape != (d,) or not weight.is_contiguous()
            or weight.device != x.device or weight.dtype != x.dtype
            or (delta is not None and (delta.shape != x.shape or not delta.is_contiguous()
                or delta.device != x.device or delta.dtype != x.dtype))):
        r = x if delta is None else x + delta
        return r, torch.nn.functional.rms_norm(r, (d,), weight, 1.e-5)
    warps = 4 if d == 512 else 1 if d == 2048 else 8 if delta is None else 16
    return apply_norm(x, weight, delta, warps=warps, split=d == 6144 and delta is None)
