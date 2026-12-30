# SPDX-License-Identifier: Apache-2.0
"""Register the model and the serving modes before vLLM parses its CLI."""
from functools import cache
import os

from transformers import AutoConfig, PreTrainedConfig
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, VerifyAndUpdateConfig

from . import ifb_config
from .hs_profile import LIMITS
from .ipc_loader import serving_mode
from .serving import configure_decode_mtp, configure_serving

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
        fmt = config.load_config.load_format
        ifb = fmt in ifb_config.IFB_FORMATS
        if not ifb and fmt not in ifb_config.PHASE_FORMATS:
            return
        mode = serving_mode(config.parallel_config)
        if not ifb:
            # C4 and Decode pack different row strides into the same backing
            # allocation. Neither registered block includes the DSA index.
            if getattr(config.cache_config, "kv_offloading_size", None) is not None:
                raise ValueError("GLM54 cannot offload packed KV and its separate DSA index")
            if getattr(config, "kv_transfer_config", None) is not None and not (
                    fmt == "glm54_ipc" and mode == "dp" and ifb_config.fake_decode(config)):
                raise ValueError("GLM54 KV transfer cannot restore packed KV and its DSA index. "
                                 "Only Glm54DecodeBenchConnector is supported for zero-history DP benchmarks.")
            if mode == "dp":
                configure_decode_mtp(config)
        if ifb_config.hisparse(config):
            if config.additional_config.get("glm54_hs_radix") and not (
                    ifb_config.fast_hisparse(config) and config.additional_config.get("glm54_hs_wide")
                    and config.scheduler_config.max_num_seqs in (8, 12, 16)
                    and getattr(config.speculative_config, "num_speculative_tokens", None) == 3):
                raise ValueError("GLM54 radix profile requires wide HiSparse MTP3 and 8 owners by default (12 for 64K host, 16 for 4K device history)")
            smoke = config.additional_config.get("glm54_real_prompt_smoke", False)
            if smoke and (config.kv_transfer_config is not None or
                          getattr(config.speculative_config, "rejection_sample_method", None) == "synthetic"):
                raise ValueError("Real prompt smoke disallows synthetic speculation and KV transfer")
            if ((not smoke and not ifb_config.fake_decode(config)) or config.load_config.load_format != "glm54_ipc"
                    or config.speculative_config is None or config.model_config.max_model_len not in LIMITS
                    or config.cache_config.enable_prefix_caching
                    or config.scheduler_config.max_num_seqs not in (4, 8, 12, 16)
                    or (config.scheduler_config.max_num_seqs == 12 and
                        (config.model_config.max_model_len != 66560 or smoke or
                         not config.additional_config.get("glm54_hs_radix")))
                    or (config.scheduler_config.max_num_seqs == 16 and
                        (config.model_config.max_model_len != 5120 or smoke or
                         not config.additional_config.get("glm54_hs_radix")))):
                raise ValueError("GLM54 HiSparse needs a supported DecodeBench length with MTP, 4, 8, 12 or 16 sequences and no APC")
        if not ifb and getattr(config, "speculative_config", None) is not None:
            if mode != "dp" or config.parallel_config.use_ubatching:
                raise ValueError("GLM54 MTP needs DP8 EP8 without microbatching")
            ifb_config.check_spec(config.speculative_config, config)
        if ifb:
            from . import ifb_chat
            ifb_config.configure(config, mode)
            config.model_config._glm54_ifb = True
            ifb_chat.install()
        v2 = mode == "pcp"
        # The vLLM 0.33 runner switch is process-wide. The CLI starts one
        # service per process and its spawned workers inherit this choice.
        os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1" if v2 else "0")
        if config.use_v2_model_runner != v2:
            raise ValueError(f"GLM54 {mode} requires Model Runner V{2 if v2 else 1}. "
                             "Unset VLLM_USE_V2_MODEL_RUNNER and restart the service.")
        configure_serving(config, pcp=v2, ifb=ifb)
        if fmt in (ifb_config.DIRECT, ifb_config.IFB_DIRECT):
            from .shutdown import configure_shutdown
            configure_shutdown()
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
