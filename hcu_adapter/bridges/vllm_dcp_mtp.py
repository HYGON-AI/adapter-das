# SPDX-License-Identifier: Apache-2.0
"""Causal MTP verification with sharded DCP KV on Core 0.36 Triton MLA."""

from dataclasses import replace

import torch
from vllm.distributed import get_dcp_group
from vllm.model_executor.layers.attention.mla_attention import QueryLenSupport
from vllm.v1.attention.backends.mla.triton_mla import (
    TritonMLABackend,
    TritonMLAMetadataBuilder,
)
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

from hcu_adapter.bridges.vllm import _use_dcp_mtp_rows
from hcu_adapter.infra import hcu_env


def _verification_rows(metadata, world_size, rank, interleave):
    """Expose each verification query as one row to both Triton and DCP."""
    decode = metadata.decode
    n = metadata.num_decodes
    count = metadata.num_decode_tokens
    if not count or not metadata.causal or metadata.max_query_len == 1:
        return metadata
    assert decode is not None and decode.dcp_tot_seq_lens is not None
    starts = metadata.query_start_loc
    ends = starts[1 : n + 1]
    rows = torch.arange(count, dtype=starts.dtype, device=starts.device)
    owner = torch.searchsorted(ends, rows, right=True).clamp_max_(n - 1)
    # Truncate in global coordinates before mapping to each rank. The CPU
    # length upper bound may still count rejected drafts under async scheduling.
    visible = (decode.dcp_tot_seq_lens[owner] + rows + 1 - ends[owner]).clamp_min_(0)
    visible.masked_fill_(rows >= ends[-1], 0)
    local = get_dcp_local_seq_lens(visible, world_size, rank, interleave)
    decode = replace(
        decode,
        block_table=decode.block_table.index_select(0, owner),
        seq_lens=local,
        dcp_tot_seq_lens=visible,
    )
    boundaries = torch.arange(count + 1, dtype=starts.dtype, device=starts.device)
    if metadata.num_prefills:
        boundaries = torch.cat((boundaries, starts[n + 1 :]))
    return replace(
        metadata,
        decode=decode,
        num_decodes=count,
        num_reqs=count + metadata.num_prefills,
        query_start_loc=boundaries,
        max_query_len=metadata.max_query_len if metadata.num_prefills else 1,
    )


class HcuTritonMLAMetadataBuilder(TritonMLAMetadataBuilder):
    def _init_reorder_batch_threshold(
        self,
        reorder_batch_threshold=1,
        supports_spec_as_decode=False,
        supports_dcp_with_varlen=False,
    ):
        self._dcp_mtp = (
            self.dcp_world_size > 1
            and self.kv_cache_spec.dcp_sharded
            and not self.use_pcp
            and not self.non_causal_multi_token_decode
            and not supports_dcp_with_varlen
            and supports_spec_as_decode
            and _use_dcp_mtp_rows(self.vllm_config)
        )
        if self._dcp_mtp:
            self._dcp_rank = get_dcp_group().rank_in_group
            self.query_len_support = QueryLenSupport.VARLEN
        # Core sizes the logits workspace from this threshold during __init__.
        super()._init_reorder_batch_threshold(
            reorder_batch_threshold,
            supports_spec_as_decode,
            supports_dcp_with_varlen or self._dcp_mtp,
        )

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if not self._dcp_mtp:
            return metadata
        return _verification_rows(
            metadata, self.dcp_world_size, self._dcp_rank, self.cp_kv_cache_interleave_size
        )


class HcuTritonMLABackend(TritonMLABackend):
    @staticmethod
    def get_builder_cls():
        if not hcu_env.vllm_custom_ops_allowed():
            return TritonMLABackend.get_builder_cls()
        return HcuTritonMLAMetadataBuilder
