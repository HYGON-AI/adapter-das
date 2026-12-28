# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Keep SGLang's per-output reduction order within HIP launch limits."""

import sys

import torch

from hcu_adapter import registry

try:
    import triton
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    triton = None

_BLOCK_SIZE = 1024
_NUM_WARPS = 4
_GRID_X = 1 << 20  # Four Wave64 warps per program give at most 2**28 threads in X.
_GRID_Y = 65535


def compute_mean_grid(total: int) -> tuple[int, int, int]:
    if total <= 0:
        return (0, 0, 0)
    if total <= _GRID_X:
        return (total, 1, 1)
    y_total = (total + _GRID_X - 1) // _GRID_X
    if y_total <= _GRID_Y:
        return (_GRID_X, y_total, 1)
    return (_GRID_X, _GRID_Y, (y_total + _GRID_Y - 1) // _GRID_Y)


if triton is not None:
    import triton.language as tl

    @triton.jit
    def _mean_kernel_hip(
        input_ptr,
        output_ptr,
        input_stride0: tl.int64,
        input_stride1: tl.int64,
        input_stride2: tl.int64,
        output_stride0: tl.int64,
        output_stride1: tl.int64,
        M: tl.int64,
        N: tl.int64,
        K: tl.int64,
        BLOCK_SIZE: tl.constexpr,
        GRID_X: tl.constexpr,
        GRID_Y: tl.constexpr,
    ):
        pid = (
            tl.program_id(2).to(tl.int64) * GRID_Y + tl.program_id(1).to(tl.int64)
        ) * GRID_X + tl.program_id(0).to(tl.int64)
        m_idx = pid // K
        k_idx = pid % K
        if m_idx >= M or k_idx >= K:
            return

        if input_ptr.dtype.element_ty == tl.float64:
            acc = tl.zeros((), dtype=tl.float64)
        else:
            acc = 0.0
        for n_start in range(0, N, BLOCK_SIZE):
            n_offsets = n_start + tl.arange(0, BLOCK_SIZE)
            mask = n_offsets < N
            input_idx = (
                m_idx * input_stride0
                + n_offsets.to(tl.int64) * input_stride1
                + k_idx * input_stride2
            )
            vals = tl.load(input_ptr + input_idx, mask=mask, other=0.0)
            acc += tl.sum(vals)

        mean_val = acc / N
        output_idx = m_idx * output_stride0 + k_idx * output_stride1
        tl.store(output_ptr + output_idx, mean_val)


def mean_dim_hip(
    input: torch.Tensor,
    dim: int,
    keepdim: bool = False,
    dtype: "torch.dtype | None" = None,
) -> torch.Tensor:
    assert input.is_cuda or input.is_xpu, "Input must be a CUDA or XPU tensor"
    assert -input.ndim <= dim < input.ndim, (
        f"Invalid dimension {dim} for tensor with {input.ndim} dimensions"
    )
    if dim < 0:
        dim += input.ndim

    if dtype is None:
        if input.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
            dtype = torch.float32
        else:
            dtype = input.dtype
    if input.dtype != dtype:
        input = input.to(dtype)

    shape = list(input.shape)
    M = 1
    for i in range(dim):
        M *= shape[i]
    N = shape[dim]
    K = 1
    for i in range(dim + 1, len(shape)):
        K *= shape[i]

    input_3d = input.reshape(M, N, K)
    output_shape = shape.copy()
    if keepdim:
        output_shape[dim] = 1
    else:
        del output_shape[dim]

    output = torch.empty(output_shape, dtype=dtype, device=input.device)
    if M * K == 0:
        return output
    if keepdim:
        output_2d = output.reshape(M, 1, K).squeeze(1)
    else:
        output_2d = output.reshape(M, K)

    grid = compute_mean_grid(M * K)
    _mean_kernel_hip[grid](
        input_3d,
        output_2d,
        *input_3d.stride(),
        *output_2d.stride(),
        M,
        N,
        K,
        BLOCK_SIZE=_BLOCK_SIZE,
        GRID_X=_GRID_X,
        GRID_Y=_GRID_Y,
        num_warps=_NUM_WARPS,
    )
    return output


mean_dim_hip._hcu_hip_3d_grid = True


def patch_package(package):
    if getattr(package, "mean_dim", None) is not mean_dim_hip:
        package.mean_dim = mean_dim_hip


def patch_module(module):
    if module.mean_dim is not mean_dim_hip:
        registry.register(
            "batch_invariant_mean",
            mean_dim_hip,
            target=f"{module.__name__}:mean_dim",
            mechanism=registry.MECH_REBIND,
        )
        module.mean_dim = mean_dim_hip
    package = sys.modules.get(module.__package__)
    if package is not None:
        patch_package(package)
