# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""vLLM-side DeepEP enablement on HCU.

vllm calls the upstream deep_ep API: ``low_latency_dispatch`` passes the routing
weights only at combine, and its dispatch frame (``deepep_ll.prepare_async``)
carries ``topk_weights`` as a local. The DTK deep_ep fork instead wants
``topk_weight`` as the 3rd positional plus ``quant_type``-based quantization.

This is the same upstream->DTK signature translation the sglang bridge performs,
and the ``deep_ep.Buffer.low_latency_dispatch`` patch it installs is
host-agnostic (it patches the DTK buffer, not any sglang module). Reuse it so
vllm's DeepEP MoE path (``fused_moe/prepare_finalize/deepep_ll.py``) runs
zero-modification. ``low_latency_combine`` already matches upstream
(x, topk_idx, topk_weights, handle), so only dispatch needs translation.

On DTK, check the native low-latency heap against the selected device's XDP
pool at buffer construction. Never reduce the requested token capacity.
Enabled via ``HCU_DEEPEP_BRIDGE`` (registry default 1).
"""
from functools import wraps
import importlib.util
import inspect
import logging
import os
import sys
from threading import RLock

from hcu_adapter.infra import hcu_env as _env

log = logging.getLogger("hcu.adapter")
_XDP_OVERRIDE = "ROCSHMEM_GDR_DISABLE_XDP"
_BUFFER_LOCK = RLock()


def _install_xdp_guard(buffer):
    """Let DTK use regular memory if its LL heap exceeds the hardware pool."""
    original = buffer.__init__
    if getattr(original, "_hcu_xdp_guard", False):
        return
    try:
        from deep_ep.utils import _get_rocshmem_heap_size

        signature = inspect.signature(original)
    except (ImportError, TypeError, ValueError):
        return
    if not {"low_latency_mode", "num_rdma_bytes"} <= signature.parameters.keys():
        return

    @wraps(original)
    def construct(*args, **kwargs):
        from hcu_adapter.infra import hip_metadata

        options = signature.bind(*args, **kwargs).arguments
        size = options.get("num_rdma_bytes", 0)
        # RocSHMEM consumes a process variable during initialization. Serialize
        # constructors so another buffer cannot inherit the temporary choice.
        with _BUFFER_LOCK:
            if (not options.get("low_latency_mode") or not size
                    or _XDP_OVERRIDE in os.environ or not _env.vllm_custom_ops_allowed()):
                return original(*args, **kwargs)
            try:
                capacity = hip_metadata.xdp_capacity()
            except (OSError, RuntimeError) as exc:
                log.warning("Cannot query XDP capacity, retaining DeepEP defaults: %s", exc)
                return original(*args, **kwargs)
            if not capacity:
                return original(*args, **kwargs)
            heap = _get_rocshmem_heap_size(size)
            if heap <= capacity:
                return original(*args, **kwargs)
            log.info("DeepEP LL heap %d exceeds XDP pool %d bytes, using regular memory",
                     heap, capacity)
            os.environ[_XDP_OVERRIDE] = "1"
            try:
                return original(*args, **kwargs)
            finally:
                os.environ.pop(_XDP_OVERRIDE, None)

    construct._hcu_xdp_guard = True
    buffer.__init__ = construct


def install() -> bool:
    """Install the DTK dispatch translation while preserving its public API."""
    # Explicit DeepEP LL still needs the DTK ABI when optional ops are off.
    if not _env.enabled("HCU_DEEPEP_BRIDGE"):
        return False
    try:
        if "deep_ep" not in sys.modules and importlib.util.find_spec("deep_ep") is None:
            return False
        import deep_ep

        original = deep_ep.Buffer.low_latency_dispatch
        native = getattr(original, "_hcu_quant_type_dispatch", original)
        native_signature = inspect.signature(native)
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        log.warning("Skipping optional DeepEP dispatch bridge: %s", exc)
        return False

    params = native_signature.parameters
    if "use_fp8" in params or not {"quant_type", "topk_weight"} <= params.keys():
        return False
    if not getattr(original, "_hcu_accepts_quant_type", False):
        from . import sglang_deep_ep

        sglang_deep_ep.install(_env)
    patched = deep_ep.Buffer.low_latency_dispatch
    if not getattr(patched, "_hcu_accepts_quant_type", False):
        return False
    # Channel-FP8/auto inspect the native wire fields on the bound method.
    patched.__signature__ = native_signature
    _install_xdp_guard(deep_ep.Buffer)
    log.info("HCU adapter: vllm DeepEP bridge installed (DTK deep_ep dispatch)")
    return True
