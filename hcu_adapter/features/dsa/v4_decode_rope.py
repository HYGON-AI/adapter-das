# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Keep Core's standalone inverse RoPE on the V4 ragged fallback."""

from functools import wraps
from inspect import signature
import sys

from hcu_adapter.infra import hcu_env
from hcu_adapter.infra.kill_switch import op_disabled


def _bind(model, ops):
    original = getattr(ops, 'rocm_sparse_attn_decode', None)
    if not callable(original) or getattr(model, 'rocm_sparse_attn_decode', None) is not original:
        return False
    # These flags select Core's two tuned kernels. Its generic ragged store
    # receives no positions, but the launcher counts all requested rows as
    # already rotated. Request zero fused rows so forward_mqa rotates them.
    if not (getattr(ops, '_ON_GFX942', None) is False
            and getattr(ops, '_ON_GFX950', None) is False):
        return False
    sig = signature(original)
    if not {'inv_rope_positions', 'inv_rope_cos_sin_cache', 'output_mxfp8'} <= sig.parameters.keys():
        return False

    @wraps(original)
    def decode(*args, **kwargs):
        if args:
            bound = sig.bind(*args, **kwargs)
            kwargs = bound.arguments
        if kwargs.get('inv_rope_positions') is not None and kwargs.get('output_mxfp8') is None:
            kwargs['inv_rope_positions'] = None
            kwargs['inv_rope_cos_sin_cache'] = None
        return original(**kwargs)

    # Only the V4 caller settles the remaining rows. Do not replace the
    # shared attention operator or alter other callers' return contracts.
    model.rocm_sparse_attn_decode = decode
    return True


def install():
    if not hcu_env.vllm_custom_ops_allowed() or op_disabled('vllm_inverse_rope'):
        return False
    from hcu_adapter.bridges.vllm import detect_hcu

    if not detect_hcu().detected:
        return False
    # After load_model the active backend is already imported. Older Core
    # versions and other backends need no imports or changes here.
    return _bind(sys.modules.get('vllm.models.deepseek_v4.amd.rocm'),
                 sys.modules.get('vllm.v1.attention.ops.rocm_aiter_mla_sparse'))
