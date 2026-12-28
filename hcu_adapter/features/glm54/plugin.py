# SPDX-License-Identifier: Apache-2.0
"""Register the model and both serving modes before vLLM parses its CLI."""
from functools import cache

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


@cache
def register():
    from vllm import ModelRegistry
    from . import ipc_loader, pcp

    ipc_loader.install()
    pcp.install()
    AutoConfig.register("glm_loop", GlmLoopConfig, exist_ok=True)
    ModelRegistry.register_model("GlmLoopForConditionalGeneration", "hcu_adapter.features.glm54.engine:GlmLoopForConditionalGeneration")
