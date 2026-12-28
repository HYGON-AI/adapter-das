# SPDX-License-Identifier: Apache-2.0
"""Opt-in registration, scoped to processes using this plugin."""
import os

from transformers import AutoConfig, PreTrainedConfig


class GlmLoopConfig(PreTrainedConfig):
    model_type = "glm_loop"

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        # Only the text branch is served. Each execution slot needs its own KV pages.
        text = dict(text_config or {})
        for key in ("model_type", "layer_types", "mlp_layer_types", "indexer_types",
                    "rope_parameters", "num_nextn_predict_layers"):
            text.pop(key, None)
        text.update(kwargs)
        text.update(num_hidden_layers=106, head_dim=256, max_position_embeddings=8192,
                    rope_parameters={"rope_type": "default", "rope_theta": 8000000.0})
        super().__init__(**text)


def register():
    from vllm import ModelRegistry
    if os.getenv("GLM54_PCP") == "1":
        # The public PCP profile includes the packaged 08 path. Explicit
        # reference settings in the qualification scripts take precedence.
        os.environ.setdefault("GLM54_HOST_KV", "1")
        os.environ.setdefault("GLM54_FP8_WIRE", "1")
        os.environ.setdefault("GLM54_C4", "1")
        from .pcp import install
        install()
    from .ipc_loader import install as install_dp
    install_dp()
    AutoConfig.register("glm_loop", GlmLoopConfig, exist_ok=True)
    ModelRegistry.register_model("GlmLoopForConditionalGeneration", "hcu_adapter.features.glm54.engine:GlmLoopForConditionalGeneration")
