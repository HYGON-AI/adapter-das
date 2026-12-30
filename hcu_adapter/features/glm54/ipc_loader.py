# SPDX-License-Identifier: Apache-2.0
"""Load GLM54 shards from a local checkpoint or an existing IPC owner."""
from dataclasses import replace
from functools import cache

from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.weight_cache.ipc_loader import IpcModelLoader

from .ifb_config import DIRECT, DRAFT_ARCH, FORMAT, IFB_DIRECT, IFB_FORMATS, check_spec


def serving_mode(pc):
    """Resolve the topology before loading weights."""
    if (pc.enable_expert_parallel and pc.tensor_parallel_size == pc.pipeline_parallel_size == 1
            and not pc.enable_eplb and pc.decode_context_parallel_size == 1):
        sizes = (pc.prefill_context_parallel_size, pc.data_parallel_size)
        if sizes == (8, 1):
            return "pcp"
        if sizes == (1, 8):
            return "dp"
    raise ValueError("GLM54 requires CP8EP8 or DP8EP8 with TP1, PP1 and no EPLB")


def producer_key(key, rank, *, pcp=False):
    """Only translate the storage coordinates. Preserve the weight identity."""
    dp = (1, 0) if pcp else (8, rank)
    if (not 0 <= rank < 8 or key.tp_size != 1 or key.tp_rank != 0
            or key.pp_size != 1 or key.pp_rank != 0 or (key.dp_size, key.dp_rank) != dp
            or key.is_draft or not key.enable_expert_parallel
            or key.model_arch != "GlmLoopForConditionalGeneration"):
        raise ValueError("GLM54 producer layout mismatch")
    return replace(key, tp_size=8, tp_rank=rank, dp_size=1, dp_rank=0)


class _ServingLoaderMixin:
    """Share topology, MTP and IFB setup across both weight sources."""

    def load_model(self, vllm_config, model_config, prefix=""):
        from vllm.distributed.parallel_state import get_dp_group, get_pcp_group

        self.pcp = serving_mode(vllm_config.parallel_config) == "pcp"
        group = get_pcp_group() if self.pcp else get_dp_group()
        if self.load_config.load_format in IFB_FORMATS or vllm_config.speculative_config is not None:
            if self.pcp or group.world_size != 8:
                raise ValueError("GLM54 IFB requires DP8 EP8")
            spec = vllm_config.speculative_config
            check_spec(spec, vllm_config)
            if spec is not None and model_config is spec.draft_model_config:
                from vllm.model_executor.model_loader.utils import initialize_model
                if (model_config.hf_config.architectures != [DRAFT_ARCH]
                        or model_config.model != spec.target_model_config.model):
                    raise ValueError("GLM54 MTP must match the target checkpoint")
                import torch
                with torch.device(vllm_config.device_config.device):
                    model = initialize_model(vllm_config=vllm_config, model_config=model_config,
                                             prefix=prefix)
                model.read_prediction_layer(vllm_config, model_config.model)
                return model.eval()
            self.consumer_rank = group.rank_in_group
            model = super().load_model(vllm_config, model_config, prefix)
            if self.load_config.load_format in IFB_FORMATS:
                from .ifb import bind
                bind(model)
            else:
                # The proposer borrows embeddings and a full vocabulary projection.
                # Keep the target on NativeDP, with its original weight and KV layout.
                from torch import nn
                from hcu_vllm_das.parallel.glm54_parallel import gather
                from .preload import bind_weights
                bind_weights(model.text)
                model.model = nn.Module()
                model.model.embed_tokens = nn.Embedding.from_pretrained(model.text.emb)
                model.dp_head = gather(model.text.head, model.text.tp)
                model.lm_head = nn.Linear(model.dp_head.shape[1], model.dp_head.shape[0],
                                          bias=False, device="meta")
                model.lm_head.weight = nn.Parameter(model.dp_head, requires_grad=False)
                from .hs_profile import enabled
                if model.hs_fast and enabled("GLM54_HS_OVER", model.tuned_bench):
                    from .hs_words import PackedHead
                    model.lm_head = PackedHead(model.dp_head)
                    model.dp_head = model.lm_head.weight.detach()
                    print(f"GLM54 tiled vocabulary rank={self.consumer_rank}", flush=True)
            return model
        if group.world_size != 8 or vllm_config.speculative_config is not None:
            raise ValueError("GLM54 requires eight ranks without speculative decoding")
        self.consumer_rank = group.rank_in_group
        return super().load_model(vllm_config, model_config, prefix)


class GlmDirectLoader(_ServingLoaderMixin, BaseModelLoader):
    """Read the local rank through LoopText's sharded reader, never via IPC."""

    def __init__(self, load_config):
        super().__init__(load_config)
        if load_config.model_loader_extra_config:
            raise ValueError("GLM54 direct loading takes no model loader options")

    def download_model(self, model_config):
        # The sharded reader opens a local safetensors index on each rank.
        pass

    def load_weights(self, model, model_config):
        from .engine import GlmLoopForConditionalGeneration
        if not isinstance(model, GlmLoopForConditionalGeneration):
            raise ValueError("GLM54 direct loading requires a GLM Loop model")
        model.load_weights(())


class GlmIpcLoader(_ServingLoaderMixin, IpcModelLoader):
    """The main model is IPC-only. IFB explicitly loads just the prediction layer."""
    def __init__(self, load_config):
        super().__init__(load_config)
        if (load_config.model_loader_extra_config or {}).get("fallback", False) is not False:
            raise ValueError("GLM54 consumers require fallback=false")
        if self.mode != "zero_copy" or self.is_draft:
            raise ValueError("GLM54 requires zero-copy IPC without a draft model")
        if self.socket_dir is None and self.socket_path is None:
            from .runtime import ipc_directory
            self.socket_dir = ipc_directory()
        self.fallback = False

    def _state_for_key(self, cache_key, *, is_reload=False):
        if self.fallback or is_reload:
            raise ValueError("GLM54 IPC does not support fallback or reload")
        key = producer_key(cache_key, self.consumer_rank, pcp=self.pcp)
        self._cache_key = key
        return super()._state_for_key(key, is_reload=False)


@cache
def install():
    from vllm.model_executor.model_loader import register_model_loader

    register_model_loader("glm54_ipc")(GlmIpcLoader)
    register_model_loader(FORMAT)(GlmIpcLoader)
    register_model_loader(DIRECT)(GlmDirectLoader)
    register_model_loader(IFB_DIRECT)(GlmDirectLoader)
