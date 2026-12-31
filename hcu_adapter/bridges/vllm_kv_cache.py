# SPDX-License-Identifier: Apache-2.0
"""Optional vendor KV placement callbacks at the official platform/worker seams.

Importing this registry is framework-free. Layout and ownership algorithms
belong to the registering extension. One owner supplies the matching engine
builder selector and worker pre-allocation transform atomically.
"""
from threading import RLock

_lock = RLock()
_provider = None


def register_kv_cache_layout(owner, select_builder, localize_config):
    global _provider
    if not isinstance(owner, str) or not owner or not callable(select_builder) or not callable(localize_config):
        raise TypeError('KV layout requires a named owner and two callbacks')
    entry = (owner, select_builder, localize_config)
    with _lock:
        if _provider is not None and _provider != entry:
            raise RuntimeError('KV cache layout already has a different owner')
        _provider = entry


def require_kv_cache_layout(owner, select_builder, localize_config):
    if _provider != (owner, select_builder, localize_config):
        raise RuntimeError('KV cache layout provider changed after activation')


def select_kv_cache_builder(config, default):
    if _provider is None:
        return default
    result = _provider[1](config)
    if result is None:
        return default
    if not isinstance(result, str) or not result:
        raise TypeError('KV cache builder selector must return a qualified class name or None')
    return result


def localize_kv_cache_config(config, cache_config):
    if _provider is None:
        return cache_config
    result = _provider[2](config, cache_config)
    if not isinstance(result, type(cache_config)):
        raise TypeError('KV cache localizer must preserve the config type')
    return result


def _probe_kv_address_space(worker):
    """Check an upper bound before profiling, without mapping physical pages."""
    from vllm.utils.vmm_driver import get_vmm_driver

    # Core has accounted for external weights in requested_memory. Local
    # weights are loaded but graph/activation peaks have not yet been profiled.
    remaining = worker.requested_memory - int(worker.model_runner.model_memory_usage)
    if remaining <= 0:
        return None
    driver = get_vmm_driver()
    granule = driver.granularity(worker.device.index)
    size = ((remaining + granule - 1) // granule) * granule
    try:
        ptr = driver.reserve(size)
    except RuntimeError as exc:
        # Only a capacity failure from address reservation is recoverable.
        # Use Core's driver so HIP's last error is cleared before continuing.
        if not str(exc).startswith("GPU driver error 2:"):
            raise
        return f"HCU could not reserve {size} virtual bytes for the KV budget ({exc})"
    driver.free_reserved(ptr, size)
    return None


def vmm_reservation_reason(worker):
    """Core probes one granule. Some HCU runtimes limit larger VA ranges."""
    from torch.distributed import ReduceOp
    from vllm.distributed import get_world_group
    from vllm.distributed.utils import all_reduce_int

    # External DP engines can agree on enabling VMM but differ in whether
    # they requested it explicitly. All must vote. Explicit intent keeps
    # Core in control on every rank, unless an unexpected driver error wins.
    available, insufficient, explicit, fatal = range(4)
    failure = reason = None
    status = explicit
    if getattr(worker.vllm_config, "_hcu_auto_extensible_kv", False):
        try:
            reason = _probe_kv_address_space(worker)
            status = insufficient if reason else available
        except Exception as exc:
            failure = exc
            status = fatal
    status = all_reduce_int(get_world_group().cpu_group, status, ReduceOp.MAX)
    if status == fatal:
        if failure is not None:
            raise failure
        raise RuntimeError("HCU KV address probe failed on another rank")
    if status == insufficient:
        return reason or "another rank cannot reserve its HCU KV address range"
    return None


def configure_extensible_allocator(worker):
    """Keep the native allocator for VMM KV when it is already active.

    After sizing the cache Core caps the torch pool. Switching to a separate
    expandable pool under this cap strands the free blocks from graph capture.
    This can fail during shared-expert projections on gfx928 or batched
    HIP radix sort during sampling on gfx936.
    Use Core's explicit-setting guard in the worker, preserving user choices.
    This protects allocations made by stock operators too. Only optional
    tuning (configure_vmm_budget) follows the custom operator switch.
    """
    if not getattr(worker.cache_config, "enable_extensible_kv_cache", False):
        return
    import os

    import torch
    from vllm.device_allocator import alloc_conf

    props = torch.cuda.get_device_properties(worker.device)
    if getattr(props, "gcnArchName", "").split(":")[0] not in {"gfx928", "gfx936", "gfx938"}:
        return
    conf = alloc_conf.alloc_conf_from_env()
    flag = alloc_conf.EXPANDABLE_SEGMENTS
    if flag in conf or alloc_conf.expandable_segments_enabled() is not False:
        return
    keys = alloc_conf.ALLOC_CONF_ENV_VARS
    target = next((key for key in keys if os.environ.get(key)), keys[0])
    os.environ[target] = alloc_conf.with_conf_flag(conf, flag, False)


def configure_vmm_budget(worker):
    """Limit an implicit VMM budget to physical free memory after communication.

    Core 0.36 allows virtual reservations up to 100% of total memory. On gfx938
    the later page commit and temporary prefill buffers can exhaust physical
    memory. Keep the measured 5% margin independent of model and driver builds.
    """
    cache = worker.cache_config
    if (not getattr(cache, "enable_extensible_kv_cache", False)
            or cache.gpu_memory_utilization is not None
            or cache.kv_cache_memory_bytes is not None):
        return
    from hcu_adapter.bridges.vllm import LOG, detect_hcu
    from hcu_adapter.infra import hcu_env

    if not hcu_env.vllm_custom_ops_allowed() or detect_hcu().architecture != "gfx938":
        return
    # Core subtracts IPC weight charges from the total cap once. Reuse its
    # resolver so a later IPC fallback can recompute the budget consistently.
    total = worker.init_snapshot.total_memory
    free = worker.init_free_memory
    external = worker._external_weight_charges.current_bytes
    if not 0 < free <= total:
        return
    fraction = min(0.95, (free * 0.95 + external) / total)
    if worker.requested_memory <= fraction * total - external:
        return
    cache.gpu_memory_utilization = fraction
    worker._hcu_vmm_utilization = fraction
    worker.requested_memory = worker._resolve_requested_memory()
    LOG.info("Reserved VMM headroom on gfx938 (free %d, total %d, utilization %.4f)",
             free, total, fraction)
