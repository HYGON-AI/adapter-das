# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in bridges used by GLM-5.3-Flash blockwise FP8 on HIP."""

import importlib.util
import logging
import os
import sys
import threading
from functools import wraps

from hcu_adapter import hcu_config, hcu_env

_RUNNER = "sglang.srt.model_executor.model_runner"
_BATCH_PACKAGE = "sglang.srt.batch_invariant_ops"
_BATCH_MODULE = f"{_BATCH_PACKAGE}.batch_invariant_ops"
_LOCK = threading.RLock()
_registered = False


def _field(config, key):
    return config.get(key) if isinstance(config, dict) else getattr(config, key, None)


def is_glm53_flash_block_fp8(hf_config):
    architectures = _field(hf_config, "architectures") or ()
    if (
        "Glm5NextForConditionalGeneration" not in architectures
        and "Glm5NextForConditionalGenerationNextN" not in architectures
        and _field(hf_config, "model_type") not in ("glm5_next_text", "glm5_next", "glm5v_next")
    ):
        return False
    for config in (hf_config, _field(hf_config, "text_config")):
        quant = _field(config, "quantization_config")
        if _field(quant, "quant_method") == "fp8" and _field(quant, "weight_block_size"):
            return True
    return False


def _set_default_env(key, value):
    if key in os.environ:
        return
    configured = hcu_config.lookup(key)
    if key in hcu_env.REGISTRY:
        if configured is None:
            os.environ[key] = value
        return

    # SGLang reads the process environment. Explicit host settings override the preset.
    hosts = hcu_config.load().get("hosts", {})
    settings = hosts.get("sglang", {}).get("env", {})
    configured = settings.get(key, configured)
    os.environ[key] = value if configured is None else str(configured)


def apply_glm53_deterministic_env():
    preset = hcu_config.BACKEND_CATALOG["glm53_block_fp8_determinism"]
    for key, value in preset["vars"]["fixed"].items():
        _set_default_env(key, value)
    _set_default_env("HCU_FUSED_MOE_IMPL", "triton")
    _set_default_env("SGLANG_OPT_USE_TILELANG_MHC_PRE", "false")
    _set_default_env("SGLANG_OPT_USE_TILELANG_MHC_POST", "false")


def activate_glm53_deterministic_worker(runner):
    from sglang.srt.arg_groups.overrides import resolved_view

    from hcu_adapter import sglang_tilelang_mhc

    apply_glm53_deterministic_env()
    # Ray can deliver resolved arguments without the driver's environment.
    os.environ.setdefault("SGLANG_ENABLE_DETERMINISTIC_INFERENCE", "1")
    os.environ.setdefault("SGLANG_FLASHINFER_MOE_FUSED_FINALIZE", "0")
    if getattr(resolved_view(runner.server_args), "tp_size", 1) > 1:
        try:
            from sglang.srt.runtime_context import get_platform

            is_hip = get_platform().is_hip
        except (ImportError, AttributeError, RuntimeError):
            is_hip = True  # This bridge is registered only on HIP.
        if not is_hip:
            try:
                from sglang.srt.environ import envs

                count = str(envs.SGLANG_DETERMINISTIC_NCCL_NCHANNELS.get())
            except (ImportError, AttributeError):
                count = "2"
            os.environ.setdefault("NCCL_ALGO", "allreduce:tree")
            os.environ.setdefault("NCCL_MIN_NCHANNELS", count)
            os.environ.setdefault("NCCL_MAX_NCHANNELS", count)

    install()
    sglang_tilelang_mhc.install()
    logging.getLogger("hcu.adapter").info(
        "HCU adapter: GLM-5.3-Flash block FP8 deterministic defaults applied",
        extra={"once_per_service": True},
    )


def _target_model(server_args, model_path):
    from sglang.srt.arg_groups import attention_hook as attention

    if attention.parse_connector_type(model_path) == attention.ConnectorType.INSTANCE:
        return False
    try:
        hf_config = attention.model_config_of(server_args).hf_config
    except Exception:  # noqa: BLE001 - Leave config lookup failures to SGLang validation.
        return False
    return is_glm53_flash_block_fp8(hf_config)


def _resolve(server_args, previous):
    from sglang.srt.arg_groups import attention_hook as attention

    cfg = attention.resolving_view(server_args)
    if not cfg.enable_deterministic_inference and cfg.rl_on_policy_target is None:
        return previous(server_args)

    target = _target_model(server_args, cfg.model_path)
    # Other deterministic resolutions must not observe the temporary DSA entries.
    with _LOCK:
        added = []
        try:
            if target and cfg.attention_backend == "dsa":
                from sglang.srt.server_args import (
                    DETERMINISTIC_ATTENTION_BACKEND_CHOICES,
                    RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND,
                )

                for choices in (
                    DETERMINISTIC_ATTENTION_BACKEND_CHOICES,
                    RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND,
                ):
                    if "dsa" not in choices:
                        choices.append("dsa")
                        added.append(choices)
            result = previous(server_args)
        finally:
            for choices in added:
                choices.remove("dsa")
    if target:
        apply_glm53_deterministic_env()
    return result


def _deterministic_runner(runner):
    from sglang.srt.arg_groups.overrides import resolved_view

    # rl_on_policy_target writes a declaration, leaving the raw input unchanged.
    cfg = resolved_view(runner.server_args)
    if not cfg.enable_deterministic_inference:
        return False
    if is_glm53_flash_block_fp8(runner.model_config.hf_config):
        return True
    return getattr(runner, "is_draft_worker", False) and _target_model(
        runner.server_args, cfg.model_path
    )


def _patch_runner(module):
    cls = module.ModelRunner
    if getattr(cls.initialize, "_hcu_glm53_deterministic", False):
        return
    batch_mode = cls.maybe_enable_batch_invariant_mode

    def with_defaults(method):
        @wraps(method)
        def wrapped(self, *args, **kwargs):
            if _deterministic_runner(self):
                activate_glm53_deterministic_worker(self)
            return method(self, *args, **kwargs)

        wrapped._hcu_glm53_deterministic = True
        return wrapped

    @wraps(batch_mode)
    def enable_batch_mode(self):
        if _deterministic_runner(self) and hcu_env.enabled("HCU_GLM53_FIXED_DSA_MATMUL"):
            import torch
            from sglang.srt.batch_invariant_ops import batch_invariant_ops

            if batch_invariant_ops.is_batch_invariant_mode_enabled() and torch.bmm is getattr(
                batch_invariant_ops, "bmm_batch_invariant", None
            ):
                raise RuntimeError(
                    "Batch invariant mode already replaced torch.bmm with bmm_batch_invariant. "
                    "Use enable_bmm=False to preserve GLM-5.3 MLA TorchFunctionMode."
                )
            return batch_invariant_ops.enable_batch_invariant_mode(enable_bmm=False)
        return batch_mode(self)

    cls.init_torch_distributed = with_defaults(cls.init_torch_distributed)
    cls.initialize = with_defaults(cls.initialize)
    cls.maybe_enable_batch_invariant_mode = enable_batch_mode


class _ModulePatchLoader:
    def __init__(self, inner, patcher):
        self._patcher = patcher
        self._inner = inner

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        self._patcher(module)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _ModulePatchFinder:
    def __init__(self, target, patcher):
        self.target = target
        self._patcher = patcher

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.target:
            return None
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is not None and spec.loader is not None:
            spec.loader = _ModulePatchLoader(spec.loader, self._patcher)
        return spec


def install_native_bridge():
    import torch

    global _registered
    if torch.version.hip is None:
        return
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook

    with _LOCK:
        if _registered:
            return
        from hcu_adapter.features.glm53_determinism import batch_invariant_mean

        for target, patcher in (
            (_RUNNER, _patch_runner),
            (_BATCH_MODULE, batch_invariant_mean.patch_module),
            (_BATCH_PACKAGE, batch_invariant_mean.patch_package),
        ):
            if target in sys.modules:
                patcher(sys.modules[target])
            else:
                sys.meta_path.insert(0, _ModulePatchFinder(target, patcher))
        register_resolution_hook("handle_deterministic_inference")(_resolve)
        _registered = True


def install(_he=None):
    env = _he or hcu_env

    if env.enabled("HCU_ORDERED_TP8_BF16_REDUCE"):
        from hcu_adapter.bridges import sglang_allreduce

        sglang_allreduce.install_ordered_tp_reduce()

    if env.enabled("HCU_GLM53_FIXED_KDA_PROJECTION"):
        from hcu_adapter.features.glm53_determinism import kda_invariant_projection

        kda_invariant_projection.install()

    if env.enabled("HCU_DSA_ORDERED_SHORT_TOPK"):
        from hcu_adapter import dsa_topk

        dsa_topk.install_ordered_short_kpool()

    if env.enabled("HCU_GLM53_FIXED_MHC_STATS"):
        from hcu_adapter.features.glm53_determinism import mhc_invariant_stats

        mhc_invariant_stats.install()

    if env.enabled("HCU_GLM53_FIXED_EAGLE_PROJECTIONS"):
        from hcu_adapter.features.glm53_determinism import glm53_invariant_eagle

        glm53_invariant_eagle.install()

    if env.enabled("HCU_GLM53_FIXED_DSA_MATMUL"):
        from hcu_adapter.features.glm53_determinism import glm53_invariant_mla

        glm53_invariant_mla.install()

    if env.enabled("HCU_GLM53_LIGHTOP_BLOCK_FP8_MOE"):
        from hcu_adapter.features.glm53_determinism import lightop_block_fp8_moe

        lightop_block_fp8_moe.install()
