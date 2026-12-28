# SPDX-License-Identifier: Apache-2.0
"""Map CP8 or DP8 consumers to the same immutable eight-shard 08 owner."""
from dataclasses import replace
from functools import cache

from vllm.model_executor.model_loader.weight_cache.ipc_loader import IpcModelLoader


def serving_mode(pc):
    """Resolve the topology before requesting any IPC weights."""
    if (pc.enable_expert_parallel and pc.tensor_parallel_size == pc.pipeline_parallel_size == 1
            and not pc.enable_eplb and pc.decode_context_parallel_size == 1):
        sizes = (pc.prefill_context_parallel_size, pc.data_parallel_size)
        if sizes == (8, 1):
            return "pcp"
        if sizes == (1, 8):
            return "dp"
    raise ValueError("glm54_ipc requires CP8EP8 or DP8EP8 with TP1, PP1 and no EPLB")


def producer_key(key, rank, *, pcp=False):
    """Only translate the storage coordinates. Preserve the weight identity."""
    dp = (1, 0) if pcp else (8, rank)
    if (not 0 <= rank < 8 or key.tp_size != 1 or key.tp_rank != 0
            or key.pp_size != 1 or key.pp_rank != 0 or (key.dp_size, key.dp_rank) != dp
            or key.is_draft or not key.enable_expert_parallel
            or key.model_arch != "GlmLoopForConditionalGeneration"):
        raise ValueError("GLM54 producer layout mismatch")
    return replace(key, tp_size=8, tp_rank=rank, dp_size=1, dp_rank=0)


class GlmIpcLoader(IpcModelLoader):
    """Never fall back to reading the W4A8 checkpoint in a serving worker."""
    def __init__(self, load_config):
        super().__init__(load_config)
        if (load_config.model_loader_extra_config or {}).get("fallback", False) is not False:
            raise ValueError("GLM54 consumers require fallback=false")
        if self.mode != "zero_copy" or self.is_draft:
            raise ValueError("GLM54 requires zero-copy IPC without a draft model")
        self.fallback = False

    def load_model(self, vllm_config, model_config, prefix=""):
        from vllm.distributed.parallel_state import get_dp_group, get_pcp_group

        self.pcp = serving_mode(vllm_config.parallel_config) == "pcp"
        group = get_pcp_group() if self.pcp else get_dp_group()
        if group.world_size != 8 or vllm_config.speculative_config is not None:
            raise ValueError("GLM54 requires eight IPC consumers without speculative decoding")
        self.consumer_rank = group.rank_in_group
        return super().load_model(vllm_config, model_config, prefix)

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
