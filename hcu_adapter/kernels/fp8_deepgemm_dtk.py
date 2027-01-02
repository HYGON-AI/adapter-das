# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Graph-safe DeepGEMM FP8 E4M3FN channel/token scaled MM provider for gfx938."""
from __future__ import annotations

from functools import lru_cache
from importlib import import_module
import inspect
import logging
import os
import sys
import threading

import torch

_LOG = logging.getLogger('hcu.adapter')
_LOCK = threading.Lock()
_UNSET = object()
_PROVIDER: object = _UNSET
_WARMED_DEVICES: set[int] = set()
_WARMUP_FAILED_DEVICES: set[int] = set()


def _device_index(device: torch.device) -> int:
    idx = getattr(device, 'index', None)
    if idx is not None:
        return int(idx)
    if getattr(device, 'type', None) == 'cuda' and torch.cuda.is_available():
        return int(torch.cuda.current_device())
    return -1


def is_device_warmed(device: torch.device) -> bool:
    return _device_index(device) in _WARMED_DEVICES


def is_device_warmup_failed(device: torch.device) -> bool:
    return _device_index(device) in _WARMUP_FAILED_DEVICES


def _custom_ops_allowed() -> bool:
    from hcu_adapter.infra import hcu_env

    return hcu_env.vllm_custom_ops_allowed()


def _runtime_allowed() -> bool:
    return (
        _custom_ops_allowed()
        and not _op_disabled()
        and not _batch_invariant_enabled()
    )


def warmup_device(device: torch.device) -> bool:
    """Initialize DeepGEMM's per-device hipBLASLt handle outside capture.

    A single 16x16x16 eager call creates the vendor handle on ``device`` so
    subsequent HIP Graph captures for arbitrary FP8 shapes succeed without
    triggering ``hipErrorStreamCaptureUnsupported`` (error 900).
    """
    if not _runtime_allowed():
        return False
    if not torch.cuda.is_available():
        return False
    idx = _device_index(device)
    if idx in _WARMED_DEVICES:
        return True
    if idx in _WARMUP_FAILED_DEVICES:
        return False
    if not _device_supported(device):
        return False
    provider = _resolve_provider()
    if provider is None:
        return False
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return False
        with _LOCK:
            if idx in _WARMED_DEVICES:
                return True
            if idx in _WARMUP_FAILED_DEVICES:
                return False
            try:
                a0 = torch.zeros((16, 16), dtype=torch.float8_e4m3fn, device=device)
                b0 = torch.zeros((16, 16), dtype=torch.float8_e4m3fn, device=device)
                s0 = torch.ones((16, 1), dtype=torch.float32, device=device)
                d0 = torch.empty((16, 16), dtype=torch.bfloat16, device=device)
                provider((a0, s0), (b0, s0), d0)
            except Exception as exc:
                _LOG.warning(
                    'HCU FP8 DeepGEMM warmup failed on device %s; keeping stock fallback: %s',
                    device,
                    exc,
                )
                _WARMUP_FAILED_DEVICES.add(idx)
                return False
            _WARMED_DEVICES.add(idx)
            return True


def _scale_shape(scale: torch.Tensor, count: int) -> bool:
    return (
        scale.ndim <= 2
        and (
            scale.numel() == 1
            or scale.shape == (count,)
            or scale.shape == (count, 1)
        )
    )


def _batch_invariant_enabled() -> bool:
    envs = sys.modules.get('vllm.envs')
    if envs is not None and getattr(envs, 'VLLM_BATCH_INVARIANT', False):
        return True
    raw = os.getenv('VLLM_BATCH_INVARIANT', '0').strip().lower()
    return raw in ('1', 'true', 'yes', 'on')


def _op_disabled() -> bool:
    from hcu_adapter.infra.kill_switch import op_disabled

    return op_disabled('vllm_fp8_deepgemm')


@lru_cache(maxsize=16)
def _device_supported(device: torch.device) -> bool:
    if not torch.cuda.is_available():
        return False
    idx = _device_index(device)
    if idx < 0 or idx >= torch.cuda.device_count():
        return False
    properties = torch.cuda.get_device_properties(device)
    arch = str(getattr(properties, 'gcnArchName', '')).split(':', 1)[0]
    return arch == 'gfx938'


def _resolve_provider():
    """Import and ABI-validate ``deepgemm.fp8_gemm`` outside graph capture."""
    global _PROVIDER
    cached = _PROVIDER
    if cached is not _UNSET:
        return cached
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    if hasattr(torch, 'compiler') and torch.compiler.is_compiling():
        return None
    with _LOCK:
        if _PROVIDER is not _UNSET:
            return _PROVIDER
        try:
            module = import_module('deepgemm')
            fn = getattr(module, 'fp8_gemm', None)
            if not callable(fn):
                _PROVIDER = None
                return None
            inspect.signature(fn).bind((None, None), (None, None), None)
            _PROVIDER = fn
        except Exception as exc:
            _LOG.debug('HCU FP8 DeepGEMM unavailable: %s', exc)
            _PROVIDER = None
        return _PROVIDER


def warmup() -> bool:
    """Resolve and cache ``deepgemm.fp8_gemm`` before capture/tracing."""
    if not _runtime_allowed():
        return False
    return _resolve_provider() is not None


def supported(
    a: torch.Tensor,
    weight_nk: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> bool:
    """Metadata-only admission for gfx938 FP8 E4M3FN channel/token GEMM."""
    if not (
        isinstance(a, torch.Tensor)
        and isinstance(weight_nk, torch.Tensor)
        and isinstance(sa, torch.Tensor)
        and isinstance(sb, torch.Tensor)
    ):
        return False
    if not _runtime_allowed():
        return False
    if _device_index(a.device) in _WARMUP_FAILED_DEVICES:
        return False
    if (
        not a.is_cuda
        or a.dtype != torch.float8_e4m3fn
        or weight_nk.dtype != torch.float8_e4m3fn
        or a.ndim != 2
        or weight_nk.ndim != 2
        or not a.is_contiguous()
        or not weight_nk.is_contiguous()
        or weight_nk.device != a.device
    ):
        return False
    m, k = a.shape
    n, wk = weight_nk.shape
    if m <= 0 or n <= 0 or k <= 0 or wk != k or (n % 16) != 0 or (k % 16) != 0:
        return False
    if out_dtype not in (torch.bfloat16, torch.float16):
        return False
    if (
        sa.dtype != torch.float32
        or sb.dtype != torch.float32
        or sa.device != a.device
        or sb.device != a.device
        or not _scale_shape(sa, m)
        or not _scale_shape(sb, n)
    ):
        return False
    if bias is not None and not (
        isinstance(bias, torch.Tensor)
        and bias.dtype == out_dtype
        and bias.device == a.device
        and bias.shape == (n,)
        and bias.is_contiguous()
    ):
        return False
    return _device_supported(a.device)


def try_scaled_mm(
    a: torch.Tensor,
    weight_nk: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Compute FP8 E4M3FN GEMM via ``deepgemm.fp8_gemm`` (HIP-graph safe).

    ``a`` has shape ``[M, K]`` contiguous and ``weight_nk`` has shape ``[N, K]``
    contiguous. Returns ``None`` when unsupported or when the optional provider
    is unavailable. Execution failures propagate to the caller.
    """
    if not supported(a, weight_nk, sa, sb, out_dtype, bias):
        return None
    provider = _resolve_provider()
    if provider is None:
        return None
    m, k = a.shape
    n = weight_nk.shape[0]
    if m == 1 and a.stride(0) != k:
        a = a.as_strided((1, k), (k, 1))
    scale_a = sa.resolve_neg().reshape(-1, 1).expand(m, 1).contiguous()
    scale_b = sb.resolve_neg().reshape(-1, 1).expand(n, 1).contiguous()
    with torch.cuda.device(a.device):
        idx = _device_index(a.device)
        if idx not in _WARMED_DEVICES:
            if torch.cuda.is_current_stream_capturing():
                return None
            if not warmup_device(a.device):
                return None
        out = torch.empty((m, n), dtype=out_dtype, device=a.device)
        provider((a, scale_a), (weight_nk, scale_b), out)
        if bias is not None:
            out.add_(bias)
        return out
