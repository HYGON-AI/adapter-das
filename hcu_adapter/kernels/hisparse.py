# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Explicit target-only HiSparse provider seam; import performs no native work.

The companion plugin calls ensure_hisparse_ops only for an explicit HiSparse
request. No JIT, backend fallback, device probe, or vLLM import occurs here at
module import. Stable valid-index packing is implemented; DFly/owner/device
qualification is deliberately NOT implied.
"""

import importlib
import importlib.machinery
import os
from pathlib import Path
import sys
import threading

from ._hisparse_abi import CORE036_SCHEMAS, SCHEMAS

_NAMES = tuple(schema.split('(', 1)[0] for schema in SCHEMAS)
_LOCK = threading.Lock()
_PID = os.getpid()
_LOADED = False
_FAILURE = None
_LIBRARY = None


def _packaged_library(module='sgl_kernel.hisparse_ops'):
    # PathFinder avoids executing sgl_kernel.__init__ and its vendor bootstrap.
    package = importlib.machinery.PathFinder.find_spec('sgl_kernel', sys.path)
    locations = getattr(package, 'submodule_search_locations', None)
    spec = importlib.machinery.PathFinder.find_spec(module, locations) if locations else None
    if spec is None or not spec.origin:
        raise RuntimeError(
            f'HiSparse needs the optional native extension {module}. '
            'Use a matching HCU kernel wheel or build with '
            'python setup_hip.py --hisparse-only build_ext --inplace.'
        )
    return str(Path(spec.origin).resolve())


def _core036():
    from packaging.version import Version
    version = Version(sys.modules['vllm'].__version__)
    return version.release[:2] == (0, 36)


def _states(torch, schemas=SCHEMAS, namespace='_C_cache_ops'):
    states = []
    for expected in schemas:
        name = expected.partition("(")[0]
        qualified = namespace + '::' + name
        try:
            schema = torch._C._dispatch_find_schema_or_throw(qualified, '').schema()
        except RuntimeError:
            states.append(False)
            continue
        canonical = str(torch._C.parse_schema(qualified + expected[len(name):]))
        if str(schema) != canonical:
            raise RuntimeError('HiSparse Core schema drift: ' + name)
        if not torch._C._dispatch_has_kernel_for_dispatch_key(qualified, 'CUDA'):
            raise RuntimeError('HiSparse schema without HIP/CUDA implementation: ' + name)
        states.append(True)
    return states


def validate_hisparse_residency_capacity(device_index, device_buffer_size, max_union_rows):
    """Validate a requested geometry using the loaded HIP resolver's launch rules."""
    ensure_hisparse_ops()
    import torch

    validate = getattr(torch.ops._C_cache_ops, 'hcu_hisparse_validate_residency', None)
    if validate is None:
        raise RuntimeError('The loaded HiSparse provider cannot validate HIP residency capacity')
    validate(device_index, device_buffer_size, max_union_rows)


def ensure_hisparse_ops(library_path=None):
    """Validate Core036 native ops, or load missing ops on legacy Core033.

    library_path is an explicit staged artifact for isolated build qualification;
    the no-argument plugin API discovers the paired native wheel. Loading is
    process-local and irreversible. Failure latches; use a fresh process after
    correcting configuration/binaries. Must be called before capture, not from
    inside an active HIP Graph. Successful load is NOT GPU/model qualification.
    """
    global _LOADED, _FAILURE, _LIBRARY
    # Never acquire a lock inherited from another thread across fork.
    if os.getpid() != _PID:
        raise RuntimeError('HiSparse provider inherited across fork; use spawn/fresh process')
    from hcu_adapter.infra.kill_switch import op_disabled
    if op_disabled('vllm_hisparse'):
        raise RuntimeError('HiSparse explicitly disabled by HCU_DISABLE_OPS=vllm_hisparse')
    with _LOCK:
        if _FAILURE is not None:
            raise RuntimeError('HiSparse native initialization previously failed') from _FAILURE
        if _LOADED:
            if library_path is not None and str(Path(library_path).resolve()) != _LIBRARY:
                raise RuntimeError('HiSparse provider artifact cannot change after publication')
            return
        try:
            import torch
            if not torch.version.hip:
                raise RuntimeError('HiSparse adapter native provider requires HIP Torch')
            # Load Core first so a partial/incompatible native host fails before
            # a fragment can duplicate schemas. Does not select a GPU device.
            importlib.import_module('vllm._C')
            core_owned = _core036()
            states = _states(torch, CORE036_SCHEMAS if core_owned else SCHEMAS)
            if any(states) and not all(states):
                raise RuntimeError('Partial HiSparse Core registration; refusing mixed providers')
            if core_owned and not all(states):
                raise RuntimeError('Missing HiSparse Core036 ops; check the installed vLLM wheel')
            if not all(states):
                path = _packaged_library() if library_path is None else str(Path(library_path).resolve())
                if not Path(path).is_file():
                    raise FileNotFoundError('HiSparse native artifact is absent: ' + path)
                torch.ops.load_library(path)
                if not all(_states(torch)):
                    raise RuntimeError('HiSparse native artifact did not register all four ops')
                _LIBRARY = path
                from hcu_adapter.infra import registry
                registry.register('vllm_hisparse',
                                  'hcu_adapter.kernels.hisparse_cpp',
                                  'torch.ops._C_cache_ops.hisparse_*', 'seam')
            _LOADED = True
        except Exception as exc:
            _FAILURE = exc
            raise


def _private_resolve(*args, host_block_table, host_block_size, device_block_table,
                     device_block_size, **kwargs):
    """Translate the shared QSA subset only. Padding uses negative request IDs."""
    import torch
    torch.ops.hcu_hisparse.hisparse_resolve_residency(
        *args, source_block_table=host_block_table, source_block_size=host_block_size,
        resident_block_table=device_block_table, resident_block_size=device_block_size,
        **kwargs)


def _private_ops(torch):
    # A distinct library and namespace prevent double registration with Core.
    with _LOCK:
        states = _states(torch, SCHEMAS, 'hcu_hisparse')
        if not any(states):
            torch.ops.load_library(_packaged_library('sgl_kernel.hisparse_private'))
            states = _states(torch, SCHEMAS, 'hcu_hisparse')
        if not all(states):
            raise RuntimeError('Incomplete private HiSparse operator registration')
    return torch.ops.hcu_hisparse


def select_hisparse_resolver(device, capacity, topk, rows_per_request):
    """Select once before capture. Core owns every geometry it can launch."""
    ensure_hisparse_ops()
    import torch
    from vllm.v1.hisparse.runtime import (
        ResolvedHiSparseConfig, _check_residency_shared_memory,
    )

    device = torch.device(device)
    union = topk * rows_per_request
    if topk <= 0 or rows_per_request <= 0 or not union <= capacity <= 32768:
        raise ValueError('Invalid HiSparse residency geometry')
    config = ResolvedHiSparseConfig(topk, capacity, union)
    try:
        _check_residency_shared_memory(device, config)
    except ValueError as exc:
        if 'shared memory per block' not in str(exc):
            raise
        ops = _private_ops(torch)
        index = device.index if device.index is not None else torch.cuda.current_device()
        ops.hcu_hisparse_validate_residency(index, capacity, union)
        return _private_resolve
    return torch.ops._C_cache_ops.hisparse_resolve_residency
