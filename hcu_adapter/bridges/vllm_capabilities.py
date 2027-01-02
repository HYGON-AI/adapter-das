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
