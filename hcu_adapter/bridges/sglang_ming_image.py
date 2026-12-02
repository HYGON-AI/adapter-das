# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
import sys

from hcu_adapter import registry as adapter_registry

_REGISTRY_MODULE = "sglang.multimodal_gen.registry"
_DIT_MODULE = "sglang.multimodal_gen.runtime.models.dits.ming_image"
_MODEL_ID = "inclusionAI/Ming-Image-0.2-Design"
_PIPELINE_NAME = "MingImagePipeline"


def _register(registry):
    pipeline_name = registry.get_non_diffusers_pipeline_name(_MODEL_ID)
    has_config = _MODEL_ID in registry._MODEL_HF_PATH_TO_NAME
    if pipeline_name is not None and (has_config or pipeline_name != _PIPELINE_NAME):
        return

    if not has_config:
        from sglang.multimodal_gen.configs.pipeline_configs.ming_image import (
            MingImagePipelineConfig,
        )
        from sglang.multimodal_gen.configs.sample.ming_image import MingImageSamplingParams

        registry.register_configs(
            sampling_param_cls=MingImageSamplingParams,
            pipeline_config_cls=MingImagePipelineConfig,
            hf_model_paths=[_MODEL_ID],
        )
    if pipeline_name is None:
        registry.KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS[_MODEL_ID.lower()] = (
            _PIPELINE_NAME
        )
    registry._get_config_info.cache_clear()
    registry.get_model_info.cache_clear()
    adapter_registry.register(
        "ming_image_02_registration",
        "upstream",
        target=f"{_REGISTRY_MODULE}:{_MODEL_ID}",
        mechanism=adapter_registry.MECH_SEAM,
        detail=f"reuse the native {_PIPELINE_NAME} and its sampling configuration",
    )


class _MingLoader:
    def __init__(self, loader, finder, callback):
        self._loader = loader
        self._finder = finder
        self._callback = callback

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._finder.callbacks.pop(module.__name__)
        if not self._finder.callbacks:
            sys.meta_path.remove(self._finder)
        try:
            self._callback(module)
        except (AttributeError, ImportError):
            logging.getLogger("hcu.adapter").warning(
                "HCU adapter: Ming-Image integration unavailable for %s",
                module.__name__,
                exc_info=True,
            )

    def __getattr__(self, name):
        return getattr(self._loader, name)


class _MingFinder:
    def __init__(self, callbacks):
        self.callbacks = callbacks

    def find_spec(self, fullname, path=None, target=None):
        callback = self.callbacks.get(fullname)
        if callback is None:
            return None
        for finder in tuple(sys.meta_path):
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is not None:
                    spec.loader = _MingLoader(spec.loader, self, callback)
                return spec
        return None


def install():
    import torch

    callbacks = {_REGISTRY_MODULE: _register}
    if torch.version.hip is not None:
        from hcu_adapter.bridges import sglang_ming_rmsnorm

        callbacks[_DIT_MODULE] = sglang_ming_rmsnorm.install
    pending = {}
    for name, callback in callbacks.items():
        module = sys.modules.get(name)
        if module is None:
            pending[name] = callback
        else:
            callback(module)
    if pending and not any(isinstance(finder, _MingFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _MingFinder(pending))
