# SPDX-License-Identifier: Apache-2.0
"""Causal MTP verification with sharded DCP KV on Core 0.36 dense MLA."""

from dataclasses import replace

import torch
from vllm.distributed import get_dcp_group
from vllm.model_executor.layers.attention.mla_attention import QueryLenSupport
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.mla.triton_mla import (
    TritonMLABackend,
    TritonMLAMetadataBuilder,
)
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

from hcu_adapter.bridges.vllm import _use_dcp_mtp_rows


def _verification_rows(metadata, world_size, rank, interleave):
    """Expose each verification query as one row to both the kernel and DCP."""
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


class DCPVerificationRows:
    """Share the row transformation across dense MLA implementations."""

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        # Report the real sharded decode limit. Core owns the graph mode and
        # can combine it with the other KV groups, including automatic selection.
        spec = vllm_config.speculative_config
        if (kv_cache_spec.dcp_sharded
                and vllm_config.parallel_config.decode_context_parallel_size > 1
                and getattr(spec, "method", None) == "mtp"
                and spec.num_speculative_tokens
                and not _use_dcp_mtp_rows(vllm_config)):
            return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)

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
            self._row_buffers = None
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
        rows = _verification_rows(
            metadata, self.dcp_world_size, self._dcp_rank, self.cp_kv_cache_interleave_size
        )
        if (rows is metadata or rows.num_prefills
                or not self.vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()):
            return rows
        # Core builds the metadata outside the captured forward. The attention
        # kernel and the DCP empty-shard mask must read the same live buffers
        # even when replay alternates between different batch sizes.
        decode = rows.decode
        fields = (decode.block_table, decode.seq_lens, decode.dcp_tot_seq_lens,
                  rows.query_start_loc)
        if self._row_buffers is None:
            scheduler = self.vllm_config.scheduler_config
            size = min(scheduler.max_num_seqs * self.reorder_batch_threshold,
                       scheduler.max_num_batched_tokens)
            self._row_buffers = tuple(
                t.new_empty((n, *t.shape[1:]))
                for t, n in zip(fields, (size, size, size, size + 1), strict=True)
            )
        stable = []
        for buf, src in zip(self._row_buffers, fields, strict=True):
            if src.size(0) > buf.size(0) or src.shape[1:] != buf.shape[1:]:
                raise RuntimeError("DCP verification metadata exceeds the reserved graph shape")
            stable.append(buf[:src.size(0)].copy_(src))
        blocks, local, total, starts = stable
        return replace(rows, query_start_loc=starts, decode=replace(
            decode, block_table=blocks, seq_lens=local, dcp_tot_seq_lens=total,
        ))


class HcuTritonMLAMetadataBuilder(DCPVerificationRows, TritonMLAMetadataBuilder):
    pass


class HcuTritonMLABackend(TritonMLABackend):
    @staticmethod
    def get_builder_cls():
        # Even with custom ops disabled Core needs the single-token limit.
        # In that case build() returns the unmodified native metadata.
        return HcuTritonMLAMetadataBuilder
