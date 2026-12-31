# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Process-independent hardware contracts shared with vLLM extensions.

These filters never load Torch or a vendor library. Passing a filter does not
establish that the installed wheel supports this shape, layout or topology.
"""

from types import MappingProxyType

FP8_KV_DTYPE = MappingProxyType({
    "gfx928": "fp8_e5m2",
    "gfx92a": "fp8_e4m3",
    "gfx936": "fp8_e5m2",
    "gfx938": "fp8_e4m3",
    "gfx946": "fp8_e4m3",
})
SUPPORTED_HCU_ARCHES = frozenset(FP8_KV_DTYPE)
AITER_MOE_ARCHES = frozenset({"gfx92a", "gfx936", "gfx938", "gfx946"})

# Recognize our registry owner without importing the DTK provider when disabled.
_DENSE_MLA = "hcu_adapter.kernels.vllm_dense_flashmla_dtk"
DENSE_FLASHMLA_BACKENDS = MappingProxyType({
    "auto": f"{_DENSE_MLA}.HcuDenseBF16FlashMLABackend",
    "bfloat16": f"{_DENSE_MLA}.HcuDenseBF16FlashMLABackend",
    "fp8_e5m2": f"{_DENSE_MLA}.HcuDenseFlashMLABackend",
    "fp8_e4m3": f"{_DENSE_MLA}.HcuDenseE4M3FlashMLABackend",
})


def use_local_aiter_moe(arch, backend, *, auto_enabled=False):
    """An explicit Core backend wins over the legacy auto-mode flags."""
    if arch not in AITER_MOE_ARCHES:
        return False
    if backend != "aiter" and not (backend == "auto" and auto_enabled):
        return False
    from hcu_adapter.infra.hcu_env import vllm_custom_ops_allowed

    return vllm_custom_ops_allowed()


def uses_gpu_model_runner(config):
    """Core 0.36 removed the V1/V2 choice. Honor explicit legacy flags."""
    explicit = getattr(config, "use_v2_model_runner", None)
    if explicit is not None:
        return bool(explicit)
    # Only infer the sole runner for a real Core configuration. Absent or
    # partial configs must not accidentally admit a vendor optimization.
    from vllm.config import VllmConfig

    return isinstance(config, VllmConfig)


def is_fp8_weight_dtype(weight_dtype) -> bool:
    """Return True when *weight_dtype* denotes an 8-bit floating-point weight."""
    if weight_dtype is None:
        return False
    name = str(weight_dtype).lower()
    return "float8" in name or "fp8" in name


def supports_humming_fp8_weights(arch: str | None) -> bool:
    """Return whether *arch* supports native FP8 weight MMAC in Humming.

    Never restricts by a static Humming-only architecture list: consults
    `humming.tune.hcu.hcu_heuristics_map` when already loaded, otherwise falls
    back to the hardware FP8 E4M3 capability table (`FP8_KV_DTYPE`).
    """
    if not isinstance(arch, str) or not arch.startswith("gfx"):
        return False
    import sys

    hcu_tune = sys.modules.get("humming.tune.hcu")
    humming_dtypes = sys.modules.get("humming.dtypes")
    if hcu_tune is not None and humming_dtypes is not None:
        heuristics = getattr(hcu_tune, "hcu_heuristics_map", None)
        policy = heuristics.get(arch) if isinstance(heuristics, dict) else None
        if policy is not None and hasattr(policy, "use_fp8_mmac"):
            e4m3 = getattr(humming_dtypes, "float8e4m3", None)
            if e4m3 is not None:
                return bool(policy.use_fp8_mmac(e4m3, e4m3))
    kv_dtype = FP8_KV_DTYPE.get(arch)
    if kv_dtype is not None:
        return kv_dtype == "fp8_e4m3"
    return True


def use_local_humming(arch, backend, *, weight_dtype=None) -> bool:
    """Architecture-agnostic eligibility check for explicit HCU Humming backends."""
    if not isinstance(arch, str) or not arch.startswith("gfx"):
        return False
    if backend != "humming":
        return False
    if is_fp8_weight_dtype(weight_dtype) and not supports_humming_fp8_weights(arch):
        return False
    from hcu_adapter.infra import hcu_env, kill_switch

    return (
        hcu_env.vllm_custom_ops_allowed()
        and not kill_switch.op_disabled("vllm_humming")
    )
