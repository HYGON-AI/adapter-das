# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import functools
import inspect
import threading
import types

import torch

_LOCK = threading.RLock()
_MARKER = '_hcu_residual_gate_strict_factory'
_INSTALLED = False


def _install_factory(factory):
    with _LOCK:
        if not isinstance(factory, types.FunctionType):
            raise RuntimeError('residual_gate_add: expected cache_once factory')
        cells = dict(zip(factory.__code__.co_freevars, factory.__closure__ or ()))
        if set(cells) != {'fn', 'result_map'}:
            raise RuntimeError('residual_gate_add: cache_once layout changed')
        fn = cells['fn'].cell_contents
        cached = cells['result_map'].cell_contents
        marker = getattr(factory, _MARKER, None)
        if marker is not None:
            if marker[0] is not fn or marker[1] is not cached:
                raise RuntimeError('residual_gate_add: factory changed after installation')
            return factory
        if (not isinstance(cached, dict) or not isinstance(fn, types.FunctionType)
                or inspect.unwrap(factory) is not fn or fn.__closure__
                or tuple(inspect.signature(fn).parameters) != ('dtype',)
                or 'load_jit' not in fn.__code__.co_names):
            raise RuntimeError('residual_gate_add: upstream factory contract changed')
        original_load = fn.__globals__['load_jit']

        def strict_load(*args, **kwargs):
            flags = list(kwargs.get('extra_cuda_cflags') or ())
            flags.append('-ffp-contract=off')
            return original_load(*args, **dict(kwargs, extra_cuda_cflags=flags))

        strict_fn = types.FunctionType(
            fn.__code__, dict(fn.__globals__, load_jit=strict_load),
            fn.__name__, fn.__defaults__, fn.__closure__,
        )
        strict_fn.__kwdefaults__ = fn.__kwdefaults__

        @functools.wraps(fn)
        def load(dtype):
            return strict_fn(dtype) if dtype == torch.float16 else fn(dtype)

        signature = inspect.signature(fn)
        stale = [key for key in cached if signature.bind(*key[0], **dict(key[1])).arguments['dtype'] == torch.float16]
        cells['fn'].cell_contents = load
        for key in stale:
            del cached[key]
        setattr(factory, _MARKER, (load, cached))
        return factory


def _supported(residual, update, gate):
    if (torch.version.hip is None or torch.compiler.is_compiling()
            or residual.dtype not in (torch.float16, torch.bfloat16)
            or update.dtype != residual.dtype or gate.dtype != residual.dtype
            or not (residual.is_cuda and update.is_cuda and gate.is_cuda)
            or not (residual.device == update.device == gate.device)
            or residual.ndim < 2 or residual.numel() == 0
            or update.shape != residual.shape
            or not (residual.is_contiguous() and update.is_contiguous())):
        return False
    full = gate.shape == residual.shape
    row = (gate.ndim == residual.ndim and gate.shape[-1] == residual.shape[-1]
           and all(size == 1 for size in gate.shape[:-1]))
    token = (gate.ndim == residual.ndim and gate.shape[-1] == 1
             and gate.shape[:-1] == residual.shape[:-1])
    batch_row = (residual.ndim == 3 and 1 < residual.shape[0] <= 65535
                 and gate.shape == (residual.shape[0], 1, residual.shape[-1]))
    return (full or row or token or batch_row) and (gate.is_contiguous() or batch_row)


def install():
    global _INSTALLED
    with _LOCK:
        if torch.version.hip is None or _INSTALLED:
            return
        from importlib import import_module
        from sglang.srt.plugins.hook_registry import _propagate_patch
        from hcu_adapter import registry

        upstream = import_module('sglang.kernels.kda_kernels.residual_gate_add_jit')
        original = upstream.can_use_residual_gate_add_cuda
        if tuple(inspect.signature(original).parameters) != ('residual', 'update', 'gate'):
            raise RuntimeError('residual_gate_add: upstream capability signature changed')
        _install_factory(upstream._jit_residual_gate_add_module)

        @functools.wraps(original)
        def supported(residual, update, gate):
            return _supported(residual, update, gate) or original(residual, update, gate)

        upstream.can_use_residual_gate_add_cuda = supported
        _propagate_patch(original, supported, upstream)
        registry.register(
            'diffusion_residual_gate_add', upstream._jit_residual_gate_add_module,
            target=upstream.__name__ + '._jit_residual_gate_add_module',
            mechanism=registry.MECH_REBIND,
            detail='Upstream C++ HIP JIT; FP16 contraction disabled, aliases/cache retained; contiguous BF16/FP16 capability',
        )
        _INSTALLED = True
