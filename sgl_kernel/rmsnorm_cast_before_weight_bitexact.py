# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm on HCU with FP32 statistics and BF16 rounding before the learned weight.

Both entry points share a single-wave HIP kernel. It covers widths 64–127 and
widths 128–8128 divisible by four, with at least 16 rows and fewer than 2**29
elements. The kernel follows HIP ATen's scalar reduction below width 128 and
its vec4 reduction with four FP32 accumulators per lane from width 128 onward.
It assumes the same FP32 reduction order across HCU devices, with 32 or 64
lanes and ascending shuffle offsets.

For other widths or smaller row counts, the plain variant uses a HIP square
kernel, ATen's FP32 mean, and a HIP normalization kernel within the same
element-count limit.
The scale variant multiplies the BF16 weighted result by a per-batch scale,
rounds to BF16, and optionally adds a residual with a final BF16 rounding.
Remaining valid shapes use eager Torch with the same BF16 rounding points.
The Ming-Image adapter checks each fusion signature against eager Torch on
its first eligible call outside graph capture and falls back on a mismatch.
"""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache
def _module():
    from sglang.kernels.jit.utils import load_jit

    source = Path(__file__).resolve().parent / "diffusion_rope_csrc"
    names = (
        "rmsnorm_cast_before_weight_bitexact",
        "rmsnorm_cast_before_weight_scale_bitexact",
        "rmsnorm_square",
        "rmsnorm_normalize",
    )
    return load_jit(
        "hcu_rmsnorm_cast_before_weight_bitexact",
        cuda_files=[str(source / "rmsnorm_cast_before_weight_bitexact.cuh")],
        cuda_wrappers=[(name, f"sglang_hygon::{name}") for name in names],
        extra_cuda_cflags=["-ffp-contract=off"],
    )


@lru_cache
def _is_hcu(device):
    arch = torch.cuda.get_device_properties(device).gcnArchName
    return arch.startswith("gfx93")


def _valid_norm(x, weight, eps):
    return (
        torch.version.hip is not None
        and x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and x.device == weight.device
        and x.ndim >= 2
        and x.is_contiguous()
        and weight.shape == (x.shape[-1],)
        and weight.is_contiguous()
        and x.numel() > 0
        and eps in (1e-6, 1e-5)
        and _is_hcu(x.device)
    )


def _has_ordered_reduction(x):
    width = x.shape[-1]
    # ATen uses scalar reduction below 128 and vec4 reduction from 128 on.
    # At 8129, ceil(width / 64) reaches 128 and ATen splits across waves.
    return (
        (64 <= width < 128 or 128 <= width <= 8128 and width % 4 == 0)
        and 16 <= x.numel() // width
        and x.numel() < 2**29
    )


def can_use_rmsnorm_cast_before_weight(x, weight, eps):
    return _valid_norm(x, weight, eps) and x.numel() < 2**29


def _valid_scale(x, scale, residual):
    return (
        x.ndim == 3
        and scale.shape == (x.shape[0], 1, x.shape[-1])
        and scale.device == x.device
        and scale.dtype == x.dtype
        and scale.stride(-1) == 1
        and (
            residual is None
            or (
                residual.shape == x.shape
                and residual.device == x.device
                and residual.dtype == x.dtype
                and residual.is_contiguous()
            )
        )
    )


def can_use_rmsnorm_cast_before_weight_scale(x, weight, scale, residual=None, eps=1e-5):
    return (
        _valid_norm(x, weight, eps)
        and _has_ordered_reduction(x)
        and _valid_scale(x, scale, residual)
    )


def _eager_norm(x, weight, eps):
    fp32 = x.float()
    rstd = (fp32.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()
    return (fp32 * rstd).to(x.dtype) * weight


def rmsnorm_cast_before_weight_bitexact(x, weight, eps=1e-6):
    if not _valid_norm(x, weight, eps):
        raise ValueError("Unsupported HCU ordered RMSNorm input")
    if x.numel() >= 2**29:
        return _eager_norm(x, weight, eps)
    rows = x.flatten(0, -2)
    out = torch.empty_like(x)
    out_rows = out.flatten(0, -2)
    with torch.cuda.device(x.device):
        module = _module()
        if _has_ordered_reduction(x):
            module.rmsnorm_cast_before_weight_bitexact(rows, weight, out_rows, eps)
        else:
            squared = torch.empty_like(rows, dtype=torch.float32)
            module.rmsnorm_square(rows, squared)
            mean = squared.mean(dim=-1)
            module.rmsnorm_normalize(rows, weight, mean, out_rows, eps)
    return out


def rmsnorm_cast_before_weight_scale_bitexact(x, weight, scale, residual=None, eps=1e-5):
    if not _valid_norm(x, weight, eps) or not _valid_scale(x, scale, residual):
        raise ValueError("Unsupported HCU ordered RMSNorm scale input")
    if not _has_ordered_reduction(x):
        result = _eager_norm(x, weight, eps) * scale
        return result if residual is None else residual + result
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _module().rmsnorm_cast_before_weight_scale_bitexact(
            x.flatten(0, -2), weight, scale.squeeze(1),
            (residual if residual is not None else x).flatten(0, -2),
            out.flatten(0, -2), x.shape[1], residual is not None, eps,
        )
    return out
