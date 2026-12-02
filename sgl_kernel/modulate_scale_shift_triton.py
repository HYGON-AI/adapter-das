import torch
import triton
import triton.language as tl


@triton.jit
def _modulate_scale_shift(
    X, Scale, Shift, Out, SIZE, BATCH_STRIDE,
    D: tl.constexpr, SINGLE_BATCH: tl.constexpr, BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < SIZE
    row_offsets = offsets % D
    if not SINGLE_BATCH:
        row_offsets += offsets // BATCH_STRIDE * D
    x = tl.load(X + offsets, valid, other=0).to(tl.float32)
    scale = tl.load(Scale + row_offsets, valid, other=0).to(tl.float32)
    shift = tl.load(Shift + row_offsets, valid, other=0).to(tl.float32)
    dtype = Out.dtype.element_ty
    factor = (1.0 + scale).to(dtype).to(tl.float32)
    product = (x * factor).to(dtype).to(tl.float32)
    result = (product + shift).to(dtype)
    tl.store(Out + offsets, result, valid)


def modulate_scale_shift(x, scale, shift, *, out=None):
    if out is None:
        out = torch.empty_like(x)
    block = 2048
    _modulate_scale_shift[(triton.cdiv(x.numel(), block),)](
        x, scale, shift, out, x.numel(), x.shape[1] * x.shape[2],
        D=x.shape[2], SINGLE_BATCH=x.shape[0] == 1, BLOCK=block,
        num_warps=4, enable_fp_fusion=False,
    )
    return out
