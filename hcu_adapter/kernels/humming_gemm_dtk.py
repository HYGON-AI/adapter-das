# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in Humming N32 W8A8 provider. Pack once, before HIP graph capture."""

from functools import cache

from hcu_adapter.infra import kill_switch, registry


def enabled():
    return not kill_switch.op_disabled("humming_gemm")


@cache
def _kernels():
    from humming.ops.hip_w8a8 import hip_w8a8_gemm, pack_w8a8_n32

    registry.register(
        "humming_gemm", "humming", "hcu_adapter.kernels.humming_gemm_dtk", registry.MECH_SEAM
    )
    return pack_w8a8_n32, hip_w8a8_gemm


def _check_scale(weight, scale):
    import torch

    if (
        scale.shape != (*weight.shape[:-1], 1)
        or scale.dtype != torch.float32
        or scale.device != weight.device
    ):
        raise ValueError("Expected one FP32 weight scale per output channel on the weight device")
    if not enabled():
        raise RuntimeError("HCU_DISABLE_OPS disables humming_gemm before weight packing")


def pack_w8a8(weight, scale):
    """Pack contiguous, untransposed signed INT8 [N,K]."""
    import torch

    if weight.ndim != 2 or weight.dtype != torch.int8:
        raise ValueError("Expected signed INT8 weight [N,K]")
    _check_scale(weight, scale)
    return _kernels()[0](weight.contiguous()), scale.contiguous()


def dense_w8a8(x, packed, scale, channel_scale, out_dtype):
    """Use a graph-owned output and Humming's stream-local Split-K scratch."""
    import torch

    out = x.new_empty((*x.shape[:-1], channel_scale.numel()), dtype=out_dtype)
    if x.numel() == 0:
        return out
    return _kernels()[1](
        x.contiguous(), packed, scale.contiguous(), channel_scale,
        outputs=out, output_dtype=out_dtype, weight_format="mmac_n32",
        weight_dtype=torch.int8,
    )
