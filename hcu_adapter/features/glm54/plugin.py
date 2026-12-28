# SPDX-License-Identifier: Apache-2.0
"""Register the model and the serving modes before vLLM parses its CLI."""
from functools import cache
import os

from transformers import AutoConfig, PreTrainedConfig
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, VerifyAndUpdateConfig

from . import ifb_config
from .ipc_loader import serving_mode

_ARCH = "GlmLoopForConditionalGeneration"


class GlmLoopConfig(PreTrainedConfig):
    model_type = "glm_loop"

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        # Only the text branch is served. Each execution slot needs its own KV pages.
        text = dict(text_config or {})
        text["glm54_predictors"] = text.get("num_nextn_predict_layers", 0)
        for key in ("model_type", "layer_types", "mlp_layer_types", "indexer_types",
                    "rope_parameters", "num_nextn_predict_layers"):
            text.pop(key, None)
        # vLLM includes max_position_embeddings in the IPC RoPE fingerprint.
        # Keep the producer's 8K value and expose the real limit separately
        # for explicit --max-model-len requests. LoopText computes RoPE on demand.
        limit = text.get("max_position_embeddings")
        text.update(kwargs)
        if limit is not None:
            if type(limit) is not int or limit <= 0:
                raise ValueError("Invalid GLM54 text context length")
            text["model_max_length"] = limit
        text.update(num_hidden_layers=106, head_dim=256, max_position_embeddings=8192,
                    rope_parameters={"rope_type": "default", "rope_theta": 8000000.0})
        super().__init__(**text)


class GlmServingConfig(VerifyAndUpdateConfig):
    """Select the runner before vLLM validates the graph and spawns workers."""

    @staticmethod
    def verify_and_update_config(config):
        if config.load_config.load_format not in ("glm54_ipc", ifb_config.FORMAT):
            return
        mode = serving_mode(config.parallel_config)
        if config.load_config.load_format == ifb_config.FORMAT:
            from . import ifb_chat
            ifb_config.configure(config, mode)
            config.model_config._glm54_ifb = True
            ifb_chat.install()
            # Spawned workers must see this before initializing HIP graphs.
            os.environ.setdefault("HIP_GRAPH_ACCUMULATE_DISPATCH", "0")
        v2 = mode == "pcp"
        # The vLLM 0.33 runner switch is process-wide. The CLI starts one
        # service per process and its spawned workers inherit this choice.
        os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1" if v2 else "0")
        if config.use_v2_model_runner != v2:
            raise ValueError(f"GLM54 {mode} requires Model Runner V{2 if v2 else 1}. "
                             "Unset VLLM_USE_V2_MODEL_RUNNER and restart the service.")
        os.environ.setdefault("LIGHTOP_MQA_LOGITS_BETA", "1")


@cache
def register():
    from vllm import ModelRegistry
    from . import ifb_runner, ipc_loader, pcp

    from vllm.config.speculative import SpeculativeConfig

    original = SpeculativeConfig.hf_config_override

    def draft(hf_config, transformers_mtp_overrides=None):
        if isinstance(hf_config, GlmLoopConfig) and transformers_mtp_overrides is None:
            return ifb_config.draft_config(hf_config)
        return original(hf_config, transformers_mtp_overrides)

    SpeculativeConfig.hf_config_override = staticmethod(draft)
    ModelRegistry.register_model(ifb_config.DRAFT_ARCH, "hcu_adapter.features.glm54.ifb_mtp:Glm54MTPModel")
    ipc_loader.install()
    pcp.install()
    ifb_runner.install()
    AutoConfig.register("glm_loop", GlmLoopConfig, exist_ok=True)
    if MODELS_CONFIG_MAP.setdefault(_ARCH, GlmServingConfig) is not GlmServingConfig:
        raise RuntimeError("GLM54 model configuration already registered")
    ModelRegistry.register_model(_ARCH, "hcu_adapter.features.glm54.engine:GlmLoopForConditionalGeneration")
