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


def configure_extensible_allocator(worker):
    """Keep the native allocator on gfx938/DTK 26.10 for vLLM 0.36 VMM KV.

    After sizing the cache Core caps the torch pool. Switching to a separate
    expandable pool under this cap strands the free blocks from graph capture.
    Use Core's explicit-setting guard in the worker, preserving user choices.
    """
    if not getattr(worker.cache_config, "enable_extensible_kv_cache", False):
        return
    import os
    from pathlib import Path

    import torch
    from vllm.device_allocator import alloc_conf

    props = torch.cuda.get_device_properties(worker.device)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        return
    try:
        version = Path("/opt/dtk/.info/version-dev").read_text().strip()
    except OSError:
        return
    if version != "26.10":
        return
    conf = alloc_conf.alloc_conf_from_env()
    flag = alloc_conf.EXPANDABLE_SEGMENTS
    if flag in conf or alloc_conf.expandable_segments_enabled() is not False:
        return
    keys = alloc_conf.ALLOC_CONF_ENV_VARS
    target = next((key for key in keys if os.environ.get(key)), keys[0])
    os.environ[target] = alloc_conf.with_conf_flag(conf, flag, False)


def configure_vmm_budget(cache):
    """The Core platform hook precedes resolution of extensible KV support."""
    if (getattr(cache, "enable_extensible_kv_cache", False)
            and getattr(cache, "gpu_memory_utilization", None) is None
            and getattr(cache, "kv_cache_memory_bytes", None) is None):
        from pathlib import Path

        from hcu_adapter.bridges.vllm import LOG, detect_hcu

        try:
            driver = Path("/sys/module/hycu/version").read_text().strip()
        except OSError:
            driver = ""
        if driver == "6.4.3-V2.1.2" and detect_hcu().architecture == "gfx938":
            # With both native and custom GEMM the driver can reject VMM
            # allocations that fit in the post-warmup free-memory estimate.
            cache.gpu_memory_utilization = 0.95
            LOG.info("Reserving VMM headroom for gfx938 driver %s", driver)
