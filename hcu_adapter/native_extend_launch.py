# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache
import inspect
import logging
from types import FunctionType


LOG = logging.getLogger("hcu.adapter")
TARGET = "sglang.kernels.ops.attention.extend_attention.extend_attention_fwd"
_installed = False
_logged = False


def _clone(function, namespace):
    copied = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    copied.__kwdefaults__ = function.__kwdefaults__
    copied.__annotations__ = function.__annotations__
    return copied


@lru_cache(maxsize=4)
def hip_launcher(original):
    required = {"_get_block_sizes_for_extend_attention", "_is_hip", "_fwd_kernel"}
    if not required <= set(original.__code__.co_names):
        raise RuntimeError("Native extend launcher structure changed; revalidate the HIP bridge")
    namespace = dict(original.__globals__)
    namespace.update(_is_hip=True, _is_cuda=False)
    helper = namespace["_get_block_sizes_for_extend_attention"]
    namespace["_get_block_sizes_for_extend_attention"] = _clone(helper, namespace)
    return _clone(original, namespace)


@lru_cache(maxsize=4)
def _signature(function):
    return inspect.signature(function)


@lru_cache(maxsize=8)
def _gfx938(index):
    import torch

    return bool(torch.version.hip and
                torch.cuda.get_device_properties(index).gcnArchName.startswith("gfx938"))


def around_extend(original, *args, **kwargs):
    values = _signature(original).bind(*args, **kwargs)
    values.apply_defaults()
    values = values.arguments
    q = values["q_extend"]
    if not q.is_cuda:
        return original(*args, **kwargs)
    import torch

    tensors = [values[name] for name in ("q_extend", "k_extend", "v_extend", "o_extend", "k_buffer", "v_buffer")]
    if any(tensor.ndim != 3 or tensor.stride(-1) != 1 for tensor in tensors):
        return original(*args, **kwargs)
    if q.dtype != torch.bfloat16 or tuple(q.shape[1:]) != (64, 128):
        return original(*args, **kwargs)
    if any(tuple(values[name].shape[1:]) != (4, 128) for name in ("k_extend", "v_extend", "k_buffer", "v_buffer")):
        return original(*args, **kwargs)
    if any(values[name].dtype != torch.bfloat16 for name in ("k_extend", "v_extend", "o_extend")):
        return original(*args, **kwargs)
    if any(values[name].dtype != torch.float8_e4m3fn for name in ("k_buffer", "v_buffer")):
        return original(*args, **kwargs)
    if values.get("page_size", 1) != 64 or not values["is_causal"]:
        return original(*args, **kwargs)
    if any(values.get(name) is not None for name in ("custom_mask", "sinks", "score_mod", "aux_tensors")):
        return original(*args, **kwargs)
    if values.get("sliding_window_size", -1) > 0 or values.get("logit_cap", 0) > 0 or values.get("xai_temperature_len", -1) > 0:
        return original(*args, **kwargs)
    if not _gfx938(q.device.index):
        return original(*args, **kwargs)
    global _logged
    if not _logged:
        LOG.info("HCU native extend: gfx938 BF16 64/4 heads with FP8 KV uses the native HIP launcher")
        _logged = True
    return hip_launcher(original)(*args, **kwargs)


def install():
    global _installed
    from . import hcu_env, registry

    if _installed or not hcu_env.enabled("HCU_NATIVE_EXTEND_LAUNCH"):
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    registry.register("native_extend_launch", "native", target="hook:" + TARGET,
                      mechanism=registry.MECH_SEAM,
                      detail="gfx938 M3 BF16/FP8-KV uses private native HIP launch globals")
    HookRegistry.register(TARGET, around_extend, HookType.AROUND)
    _installed = True
