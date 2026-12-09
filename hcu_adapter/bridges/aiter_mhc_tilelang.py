# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Isolate the DTK 26.10 COv5 JITs used by the native mHC hooks."""

import logging
import os
import shlex
from functools import cache
from threading import Lock
from types import FunctionType, SimpleNamespace

from hcu_adapter import hip_metadata


_AFFECTED_RUNTIME = ("libgalaxyhip.so.5.2.26365.2328-0599bcb4", 70226365)
_COV_FLAG_PREFIX = "-mcode-object-version="
_COV5_LOCK = Lock()
_NATIVE_COV5_FUNCTIONS = {}


@cache
def _architecture(device):
    return hip_metadata.device_properties(device).gcnArchName.split(":", 1)[0]


@cache
def _aicc_available(path_env):
    # get_hcu_compiler reads PATH internally. Its value is the cache key.
    from tilelang.contrib.hcu import get_hcu_compiler

    return get_hcu_compiler() == "aicc"


def _is_hcu_gfx938(target, target_get_mcpu):
    return target.kind.name == "hcu" and target_get_mcpu(target) == "gfx938"


@cache
def _auto_is_hcu_gfx938(determine_target, target_get_mcpu):
    return _is_hcu_gfx938(determine_target(return_object=True), target_get_mcpu)


def _uses_hcu_aicc():
    try:
        from tilelang.backend.target import determine_target
        from tilelang.env import env
        from tilelang.hcu.target import target_get_mcpu
        from tvm.target import Target
    except ModuleNotFoundError as exc:
        if exc.name not in {"tilelang.backend", "tilelang.backend.target", "tilelang.hcu", "tilelang.hcu.target"}:
            raise
        return False

    default = env.get_default_target()
    if default == "auto" and Target.current(allow_none=True) is None:
        is_hcu_gfx938 = _auto_is_hcu_gfx938(determine_target, target_get_mcpu)
    else:
        target = determine_target(default, return_object=True)
        is_hcu_gfx938 = _is_hcu_gfx938(target, target_get_mcpu)
    return is_hcu_gfx938 and _aicc_available(os.environ.get("PATH", ""))


def _cov5_pass_configs(pass_configs, compile_flags):
    from tilelang import PassConfigKey
    from tilelang.contrib.hcu import get_hcu_device_compile_flags

    key = PassConfigKey.TL_DEVICE_COMPILE_FLAGS
    configs = dict(pass_configs or {})
    flags = get_hcu_device_compile_flags(configs)
    flags.extend(get_hcu_device_compile_flags({key: compile_flags}))
    flags = [flag for flag in flags if not flag.startswith(_COV_FLAG_PREFIX)]
    configs[key] = [*(shlex.quote(flag) for flag in flags), _COV_FLAG_PREFIX + "5"]
    return configs


def _cov5_jit(func=None, *, pass_configs=None, compile_flags=None, **kwargs):
    import tilelang

    return tilelang.jit(
        func,
        pass_configs=_cov5_pass_configs(pass_configs, compile_flags),
        **kwargs,
    )


def _rebuild_jit(jit):
    return _cov5_jit(
        jit.func.orig_func,
        out_idx=jit.out_idx,
        target=jit.target,
        target_host=jit.target_host,
        execution_backend=jit.execution_backend,
        verbose=jit.verbose,
        pass_configs=jit.pass_configs,
        debug_root_path=jit.debug_root_path,
        compile_flags=jit.compile_flags,
    )


def _with_globals(fn, **overrides):
    clone = FunctionType(
        fn.__code__, {**fn.__globals__, **overrides}, fn.__name__, fn.__defaults__, fn.__closure__
    )
    clone.__kwdefaults__ = fn.__kwdefaults__
    return clone


def _cov5_splitk(factory):
    import tilelang

    # Both nested decorators run inside a private copy of the cached factory.
    local_tilelang = SimpleNamespace(jit=_cov5_jit, layout=tilelang.layout)
    return cache(_with_globals(factory.__wrapped__, tilelang=local_tilelang))


@cache
def _cov5_functions(pid, pre, post):
    # Rebuild the JITs so an earlier AITER call cannot reuse its in-memory kernel here.
    pre_symbols = pre.__globals__
    pre = _with_globals(
        pre,
        mhc_pre_gemm_sqrsum_splitk_kernel=_cov5_splitk(pre_symbols["mhc_pre_gemm_sqrsum_splitk_kernel"]),
        _mhc_pre_norm_fn_fwd_mul=_rebuild_jit(pre_symbols["_mhc_pre_norm_fn_fwd_mul"]),
        _mhc_pre_big_fuse=_rebuild_jit(pre_symbols["_mhc_pre_big_fuse"]),
    )
    post = _with_globals(post, **{
        name: _rebuild_jit(post.__globals__[name])
        for name in ("_mhc_post_fwd", "_mhc_post_fwd_split_h", "_mhc_post_fwd_wo_shmem")
    })
    logging.getLogger("hcu.adapter").warning(
        "AITER TileLang mHC COv5 fallback enabled: gfx938, %s (HIP runtime %d), worker PID %d",
        *_AFFECTED_RUNTIME, pid,
    )
    return pre, post


def native_mhc_functions(device, pre, post):
    """Select private JITs only for the affected CUDA tensor and HCU compiler path."""
    device_type = device.type
    if device_type != "cuda":
        return pre, post
    index = device.index
    if index is None:
        index = hip_metadata.current_device()
    if _architecture(index) != "gfx938":
        return pre, post
    if hip_metadata.runtime_identity() != _AFFECTED_RUNTIME or not _uses_hcu_aicc():
        return pre, post

    # Check the target before consulting the cache because it can be scoped.
    pid = os.getpid()
    key = (pid, device_type, index, pre, post)
    functions = _NATIVE_COV5_FUNCTIONS.get(key)
    if functions is None:
        with _COV5_LOCK:
            functions = _NATIVE_COV5_FUNCTIONS.get(key)
            if functions is None:
                functions = _cov5_functions(pid, pre, post)
                _NATIVE_COV5_FUNCTIONS[key] = functions
    return functions


def _reset_cov5_lock():
    global _COV5_LOCK
    _COV5_LOCK = Lock()
    _NATIVE_COV5_FUNCTIONS.clear()
    _architecture.cache_clear()
    _aicc_available.cache_clear()
    _auto_is_hcu_gfx938.cache_clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_cov5_lock)
