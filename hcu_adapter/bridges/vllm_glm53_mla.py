# SPDX-License-Identifier: Apache-2.0
"""Initialize the existing rope-free ROCm Triton sparse MLA route on gfx938."""

import torch

from hcu_adapter.infra.hcu_env import resolve

from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonMetadataBuilder,
)
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
    ROCMAiterMLASparseBackend,
    ROCMAiterMLASparseImpl,
    ROCMAiterMLASparseMetadataBuilder,
)


class Glm53SparseMLAMetadataBuilder(ROCMAiterMLASparseMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        model = vllm_config.model_config
        text = model.hf_text_config
        cache_dtype = vllm_config.cache_config.cache_dtype
        if (text.model_type != "glm5_next_text" or text.qk_rope_head_dim != 0
                or text.kv_lora_rank != 512 or model.dtype != torch.bfloat16
                or cache_dtype not in ("auto", "bfloat16")):
            raise ValueError("GLM-5.3 sparse MLA requires the rope-free BF16 route")
        context = vllm_config.compilation_config.static_forward_context
        if any(getattr(context[name].impl, "use_aiter_sparse_mla", False)
               for name in layer_names):
            raise ValueError("GLM-5.3 sparse MLA requires the in-tree Triton implementation")

        SparseMLACommonMetadataBuilder.__init__(
            self, kv_cache_spec, layer_names, vllm_config, device,
        )
        self.model_dtype = model.dtype
        self.kv_cache_dtype = cache_dtype
        self._mla_kv_dtype = torch.bfloat16
        self._use_persistent_metadata = False
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        if resolve("HCU_GLM53_FUSED_DRAFT_GRAPH")[0] == "1":
            parallel = vllm_config.parallel_config
            speculative = vllm_config.speculative_config
            if (parallel.data_parallel_size != 8 or parallel.tensor_parallel_size != 1
                    or self.use_pcp or self.dcp_world_size != 1
                    or vllm_config.scheduler_config.max_num_seqs != 1
                    or speculative is None or speculative.method != "mtp"):
                raise ValueError("GLM-5.3 fused draft graph requires DP8, TP1 and one request per rank")
            self.supports_draft_decode_metadata_update = True

        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.req_id_per_token_buffer = torch.zeros(max_tokens, dtype=torch.int32, device=device)
        self.qo_indptr = torch.arange(max_tokens + 1, dtype=torch.int32, device=device)
        self.paged_kv_last_page_len = torch.ones(max_tokens, dtype=torch.int32, device=device)
        self.paged_kv_indices = torch.zeros(
            max_tokens * self.topk_tokens, dtype=torch.int32, device=device,
        )
        self.paged_kv_indptr = torch.zeros(max_tokens + 1, dtype=torch.int32, device=device)
        self._prev_req_extent = 0
        self._prev_indices_extent = 0

    def update_draft_decode_metadata(self, metadata):
        if metadata.num_actual_tokens == 0:
            return
        seq_lens = metadata.seq_lens
        indptr = metadata.paged_kv_indptr
        if (metadata.num_reqs != 1 or metadata.num_decode_tokens != 1
                or metadata.num_prefills or metadata.max_query_len != 1
                or seq_lens is None or seq_lens.shape != (1,)
                or indptr is None or indptr.shape != (2,)):
            raise ValueError("GLM-5.3 fused draft graph requires one decode token")
        # The request ID and row start stay at zero. Only the row length changes
        # as the speculator advances positions and writes the draft KV.
        torch.clamp(seq_lens, max=metadata.topk_tokens, out=indptr[1:])
        # Each draft step can publish a different logical top-k list.
        metadata.remapped_buf = None
        metadata.remapped_epoch = -1


_prefill_impl = ROCMAiterMLASparseImpl


def register_prefill_implementation(implementation):
    global _prefill_impl
    if not issubclass(implementation, ROCMAiterMLASparseImpl):
        raise TypeError("GLM sparse MLA implementation must keep the official ROCm interface")
    if _prefill_impl not in (ROCMAiterMLASparseImpl, implementation):
        raise RuntimeError("GLM sparse MLA already has a different prefill owner")
    _prefill_impl = implementation


class Glm53SparseMLABackend(ROCMAiterMLASparseBackend):
    @staticmethod
    def get_impl_cls():
        return _prefill_impl

    @staticmethod
    def get_builder_cls():
        return Glm53SparseMLAMetadataBuilder
