# SPDX-License-Identifier: Apache-2.0
"""Preserve the requested E5M2 storage without quantizing the query to E4M3."""

import torch
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
)


class HcuTritonAttentionImpl(TritonAttentionImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.kv_cache_dtype == "fp8_e5m2":
            # Core uses the platform default for both cache views and Q.
            # Its unified Triton kernel accepts unquantized Q with FP8 KV.
            self.fp8_dtype = torch.float8_e5m2
            self.supports_quant_query_input = False

    def fused_rope_kvcache_supported(self):
        # The fused writer does not take the requested FP8 storage dtype.
        return self.kv_cache_dtype != "fp8_e5m2" and super().fused_rope_kvcache_supported()


class HcuTritonAttentionBackend(TritonAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return HcuTritonAttentionImpl
