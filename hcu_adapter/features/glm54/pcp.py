# SPDX-License-Identifier: Apache-2.0
"""vLLM 0.33 PCP8 runner and explicit bridge to the immutable TP8 producer."""
from contextvars import ContextVar
import os

from .ifb_config import PHASE_FORMATS

CURRENT = ContextVar("glm54_pcp_manager", default=None)
_installed = False


def matches(cfg):
    return (cfg.model_config.hf_config.model_type == "glm_loop"
            and cfg.load_config.load_format in PHASE_FORMATS
            and cfg.parallel_config.prefill_context_parallel_size == 8)


def check(cfg):
    import json
    from pathlib import Path
    pc = cfg.parallel_config
    text = json.loads((Path(cfg.model_config.model) / "config.json").read_text())["text_config"]
    # The producer's IPC key retains the 8K serving cap. LoopText computes
    # RoPE angles directly from absolute positions and the original inv_freq.
    if cfg.model_config.max_model_len > text["max_position_embeddings"]:
        raise ValueError("request exceeds GLM54 checkpoint context")
    if cfg.model_config.max_model_len > 8192 and os.getenv("GLM54_HOST_KV", "1") != "1":
        raise ValueError("long GLM54 PCP requires tiered pages")
    if not (matches(cfg) and pc.enable_expert_parallel and pc.pcp_shard_decode_requests
            and pc.tensor_parallel_size == pc.pipeline_parallel_size == pc.data_parallel_size == 1
            and cfg.model_config.enforce_eager and cfg.speculative_config is None
            and cfg.lora_config is None and not pc.enable_eplb):
        raise ValueError("GLM54 PCP needs TP1, PCP8, EP8, eager, a single scheduler and no draft")


def create_runner(vllm_config, device):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    class Manager(PCPManager):
        @staticmethod
        def validate_config(vllm_config, supports_mm_inputs):
            check(vllm_config)
            if supports_mm_inputs:
                raise ValueError("GLM54 PCP only supports text")

        def partition_batch(self, input_batch, batch_desc):
            self.glm_restore = None
            local = super().partition_batch(input_batch, batch_desc)
            CURRENT.set(self)
            return local

        def restore_for_sampling(self, hidden_states, aux_hidden_states):
            args = getattr(self, "glm_restore", None)
            self.glm_restore = None
            if args is None or aux_hidden_states is not None:
                return super().restore_for_sampling(hidden_states, aux_hidden_states)
            from hcu_vllm_das.parallel.glm54_c4 import restore
            return restore(hidden_states, *args), None, self.global_batch

        def prepare_inputs_for_capture_or_profile(self, input_batch):
            CURRENT.set(None)
            return super().prepare_inputs_for_capture_or_profile(input_batch)

    class Runner(GPUModelRunner):
        @property
        def pcp_manager_cls(self):
            return Manager

        def execute_model(self, *args, **kwargs):
            token = CURRENT.set(None)
            try:
                return super().execute_model(*args, **kwargs)
            finally:
                CURRENT.reset(token)

    return Runner(vllm_config, device)


def install():
    global _installed
    if _installed:
        return
    from hcu_adapter.bridges.vllm_model_runner import register_model_runner_factory

    register_model_runner_factory("glm54_native_pcp", matches=matches, create=create_runner)
    _installed = True
