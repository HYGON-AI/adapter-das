# SPDX-License-Identifier: Apache-2.0
"""PCP CR2 history for eager V41 DSpark verification and rejection rollback."""
from __future__ import annotations

from dataclasses import replace

import torch
from vllm.models.deepseek_v41 import compressor

from ..bridges.vllm_dsv41.constructors import bind_constructor as _constructor
from .pcp_fork import build_classes
from ..dspark_capacity import token_capacity

def validate_dspark_config(cfg):
    spec = cfg.speculative_config
    if getattr(spec, 'method', None) != 'dspark':
        raise ValueError('owned PCP supports DSpark speculative decoding only')
    if getattr(spec, 'enable_adaptive_verification', False):
        raise ValueError('PCP DSpark requires nonadaptive verification')
    draft = getattr(spec, 'draft_model_config', None)
    if draft is None or not getattr(draft, 'enforce_eager', False):
        raise ValueError('PCP DSpark requires an eager draft model')
    if cfg.parallel_config.tensor_parallel_size != 1:
        raise ValueError('PCP DSpark requires TP1')
    if getattr(draft.hf_config, 'model_type', None) not in (
        'deepseek_v41', 'deepseek_v41_text',
    ):
        raise ValueError('PCP DSpark requires the V41 draft model')
    token_capacity(cfg)


class HcuPcpDSparkCompressorMetadataBuilder(compressor.CompressorMetadataBuilder):
    """Use the upstream rollback algorithm even when some chunks are empty."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        validate_dspark_config(self.vllm_config)
        required = self.vllm_config.speculative_config.num_speculative_tokens + 2
        if self.capacity < required or self.tail_size != self.capacity:
            raise ValueError('PCP DSpark ring cannot retain the verification window')

    def _link_pcp_chunks(self, metadata, num_reqs, positions):
        n = metadata.slot_mapping.numel()
        bound = 2 * self.vllm_config.scheduler_config.max_num_seqs
        if not 0 <= num_reqs <= min(bound, metadata.query_start_loc.numel() - 1):
            raise ValueError('PCP DSpark request chunks exceed the metadata bound')
        if n >= num_reqs:
            return super()._link_pcp_chunks(metadata, num_reqs, positions)
        if n == 0:
            metadata.gather_tokens = positions.new_empty(0, dtype=torch.long)
            metadata.ring_write_slots = positions.new_empty(0, dtype=torch.long)
            metadata.prev_row_indices = positions.new_full((num_reqs,), -1, dtype=torch.long)
            return

        # Core bounds the request count by the local token array length.
        # Empty chunks can precede a live chunk beyond that bound. Pad only
        # the planning inputs. All ranks keep the same collective shape.
        pad = (0, num_reqs - n)
        padded = replace(metadata, slot_mapping=torch.nn.functional.pad(
            metadata.slot_mapping, pad, value=-1))
        super()._link_pcp_chunks(padded, num_reqs, torch.nn.functional.pad(positions, pad))
        metadata.gather_tokens = padded.gather_tokens
        metadata.ring_write_slots = padded.ring_write_slots
        metadata.prev_row_indices = padded.prev_row_indices


class HcuPcpDSparkCompressorBackend(compressor.CompressorBackend):
    @staticmethod
    def get_name():
        return 'HcuPcpDSparkCompressorBackend'

    @staticmethod
    def get_builder_cls():
        return HcuPcpDSparkCompressorMetadataBuilder


class HcuPcpDSparkStateCache(compressor.CompressorStateCache):
    def get_attn_backend(self):
        return HcuPcpDSparkCompressorBackend


class HcuPcpDSparkCompressor(compressor.DeepseekCompressor):
    __init__ = _constructor(
        compressor.DeepseekCompressor.__init__,
        '7d276b8e57ba856dc95444847fdfb6968a1a0292b95ae8a47f16884d1883c386',
        {'CompressorStateCache': HcuPcpDSparkStateCache})


class HcuV41PcpDSparkAttention(build_classes()["attention"]):
    compressor_cls = HcuPcpDSparkCompressor
