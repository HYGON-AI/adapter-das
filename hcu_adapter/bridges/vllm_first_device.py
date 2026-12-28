# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Resolve a vLLM worker's visible device before its first HIP property query."""

from __future__ import annotations

from contextvars import ContextVar
from copy import copy
from functools import wraps
import os
import sys


_EXECUTOR = "vllm.v1.executor.multiproc_executor"
_import_device = ContextVar("vllm_import_device", default=None)


def _logical_device(args):
    if not isinstance(args, dict):
        return None
    local = args.get("local_rank")
    parallel = getattr(args.get("vllm_config"), "parallel_config", None)
    if type(local) is not int or local < 0 or parallel is None:
        return None
    # GPUWorker publishes explicit physical assignments later. The parent
    # platform's mapping may not yet describe this worker.
    if getattr(parallel, "assigned_physical_gpu_ids", None) is not None:
        return None
    device = parallel.get_local_gpu_index(local)
    return device if type(device) is int and device >= 0 else None


def _restore_worker_main(ordinal):
    # Resolving the target imports current_platform before spawn restores
    # process kwargs. Make the parent's ordinal visible only for that import.
    token = _import_device.set((os.getpid(), ordinal))
    try:
        from vllm.v1.executor.multiproc_executor import WorkerProc

        return WorkerProc.worker_main
    finally:
        _import_device.reset(token)


class _WorkerTarget:
    def __init__(self, ordinal):
        self.ordinal = ordinal

    def __reduce__(self):
        return _restore_worker_main, (self.ordinal,)


def _spawn_context(context, executor):
    if context.get_start_method() != "spawn":
        return context

    # The reducer restores the native entry point by name. A replacement
    # installed only in the parent must keep its own pickling behavior.
    worker_main = executor.WorkerProc.worker_main
    if (getattr(worker_main, "__module__", None) != _EXECUTOR
            or getattr(worker_main, "__qualname__", None) != "WorkerProc.worker_main"
            or hasattr(worker_main, "__wrapped__")):
        return context

    def process(*args, **options):
        if options.get("target") is worker_main:
            try:
                logical = _logical_device(options.get("kwargs"))
                if logical is not None:
                    platform = executor.current_platform
                    visible = platform.logical_device_id_to_visible_device_id(logical)
                    if type(visible) is int and visible >= 0:
                        options["target"] = _WorkerTarget(visible)
            except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
                # Defer unknown mappings to Core without changing the target.
                pass
        return context.Process(*args, **options)

    # The stdlib context is a shared singleton. Only the executor's copy
    # gets the worker factory, including for concurrent worker launches.
    scoped = copy(context)
    scoped.Process = process
    return scoped


def install():
    """EngineCore loads general plugins after resolving its executor class."""
    executor = sys.modules.get(_EXECUTOR)
    original = getattr(executor, "get_mp_context", None)
    if (getattr(original, "__module__", None) != "vllm.utils.system_utils"
            or hasattr(original, "__wrapped__")
            or not hasattr(getattr(executor, "WorkerProc", None), "worker_main")):
        return
    from hcu_adapter.infra import registry

    @wraps(original)
    def get_context(*args, **kwargs):
        return _spawn_context(original(*args, **kwargs), executor)

    registry.replace(executor, "get_mp_context", get_context,
                     namespace="hcu_vllm_first_device", expected=original)


def select_first_device(accelerator) -> int | None:
    """Bind only before initialization. Later probes follow the current device."""
    from multiprocessing import current_process

    try:
        initialized = accelerator.is_initialized()
        hint = _import_device.get()
        if initialized:
            device = accelerator.current_device()
        elif hint is not None and hint[0] == os.getpid():
            device = hint[1]
        else:
            device = _logical_device(getattr(current_process(), "_kwargs", None))
        if type(device) is not int or not 0 <= device < accelerator.device_count():
            return None
        if not initialized:
            accelerator.set_device(device)
        return device
    except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
        return None
