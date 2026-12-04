# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import sys


def apply_token_bitmask_inplace_triton(logits, bitmask, indices=None):
    import torch
    import triton
    from sglang.kernels.ops.grammar.bitmask_ops import (
        apply_token_bitmask_inplace_kernel,
    )
    from sglang.srt.utils import get_device_core_count

    assert bitmask.dtype == torch.int32, "bitmask must be of type int32"
    logits_rows, logits_width = (
        (1, logits.numel()) if logits.ndim == 1 else logits.shape
    )
    mask_rows, mask_width = (1, bitmask.numel()) if bitmask.ndim == 1 else bitmask.shape
    assert mask_width <= triton.cdiv(logits_width, 32), "Bitmask exceeds logits width"
    vocab_size = min(logits_width, mask_width * 32)
    if indices is None:
        assert logits_rows == mask_rows, "Bitmask and logits batch sizes must match"
        num_rows = logits_rows
    else:
        indices = torch.as_tensor(indices, dtype=torch.int32, device=logits.device)
        num_rows = indices.shape[0]
    if not num_rows or not vocab_size:
        return

    block_size = 4096
    num_sms = get_device_core_count()
    programs = (
        num_sms if num_sms > 0 else num_rows * triton.cdiv(vocab_size, block_size)
    )
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    apply_token_bitmask_inplace_kernel[(programs,)](
        logits,
        bitmask,
        indices,
        num_rows,
        vocab_size,
        logits_width,
        mask_width,
        num_sms if num_sms > 0 else triton.next_power_of_2(programs),
        block_size,
        num_warps=block_size // warp_size // (16 // logits.element_size()),
        num_stages=3,
    )


def apply_token_bitmask_inplace_cuda(logits, bitmask, indices=None):
    import torch

    if indices is not None:
        indices = torch.as_tensor(indices, dtype=torch.int32, device=logits.device)
    torch.ops.sgl_kernel.apply_token_bitmask_inplace_cuda(logits, bitmask, indices)


def install_apply_token_bitmask_inplace_cuda():
    from inspect import isbuiltin

    import torch
    import sgl_kernel
    from sglang.kernels.ops.grammar import bitmask_ops

    exported = getattr(sgl_kernel, "apply_token_bitmask_inplace_cuda", None)
    if isbuiltin(exported):
        implementation = exported
    elif (
        getattr(torch.ops.sgl_kernel, "apply_token_bitmask_inplace_cuda", None)
        is not None
    ):
        implementation = apply_token_bitmask_inplace_cuda
    else:
        implementation = apply_token_bitmask_inplace_triton

    sgl_kernel.apply_token_bitmask_inplace_cuda = implementation
    bitmask_ops.apply_token_bitmask_inplace_triton = implementation
    backend = sys.modules.get("sglang.srt.constrained.xgrammar_backend")
    if backend is not None:
        for name in (
            "apply_token_bitmask_inplace_cuda",
            "apply_token_bitmask_inplace_triton",
        ):
            if hasattr(backend, name):
                setattr(backend, name, implementation)
