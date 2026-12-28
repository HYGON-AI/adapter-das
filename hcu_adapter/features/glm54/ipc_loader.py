# SPDX-License-Identifier: Apache-2.0
"""Map native DP ranks to the existing immutable eight-shard 08 owner."""
from dataclasses import replace
from functools import cache

from vllm.model_executor.model_loader.weight_cache.ipc_loader import IpcModelLoader


class GlmIpcLoader(IpcModelLoader):
    """Never fall back to reading the W4A8 checkpoint in a serving worker."""
    def __init__(self, load_config):
        super().__init__(load_config)
        if (load_config.model_loader_extra_config or {}).get("fallback", False) is not False:
            raise ValueError("GLM54 consumers require fallback=false")
        self.fallback = False


def producer_key(key, rank):
    if (key.tp_size != 1 or key.tp_rank != 0 or key.pp_size != 1 or key.pp_rank != 0
            or key.dp_size != 8 or key.dp_rank != rank or not 0 <= rank < 8
            or not key.enable_expert_parallel or key.is_draft
            or key.model_arch != "GlmLoopForConditionalGeneration"):
        raise ValueError("GLM54 requires one aligned DP8 + EP8 consumer group")
    return replace(key, tp_size=8, tp_rank=rank, dp_size=1, dp_rank=0)


@cache
def install():
    from vllm.distributed.parallel_state import get_dp_group
    from vllm.model_executor.model_loader import register_model_loader

    @register_model_loader("glm54_dp_ipc")
    class GlmDpLoader(GlmIpcLoader):
        def _state_for_key(self, cache_key, *, is_reload=False):
            group = get_dp_group()
            if (group.world_size != 8 or self.mode != "zero_copy" or self.fallback
                    or self.is_draft or is_reload):
                raise ValueError("GLM54 DP8 requires zero-copy IPC with fallback disabled")
            self._cache_key = producer_key(cache_key, group.rank_in_group)
            return super()._state_for_key(self._cache_key, is_reload=False)
