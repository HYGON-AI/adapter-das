# SPDX-License-Identifier: Apache-2.0
"""Preserve the requested E5M2 storage without quantizing the query to E4M3."""

import torch
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.utils import set_triton_ptr_range
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    reshape_and_cache_kernel_flash,
)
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

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if self.kv_cache_dtype != "fp8_e5m2" or self.attn_type in (
            AttentionType.ENCODER, AttentionType.ENCODER_ONLY,
        ):
            return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)

        # The 0.36 wrapper reinterprets every FP8 destination as the platform's
        # E4M3. Use its kernel directly with the actual E5M2 storage type.
        k, v = kv_cache.transpose(1, 2).view(self.fp8_dtype).split(self.head_size, dim=-1)
        if self._set_kv_ptr_range:
            set_triton_ptr_range(kv_cache, k, v)
        heads, width = key.shape[1:]
        tile = min(2048, next_power_of_2(heads * width))
        grid = (slot_mapping.shape[0], cdiv(heads * width, tile))
        reshape_and_cache_kernel_flash[grid](
            key_ptr=key, value_ptr=value, key_cache_ptr=k, value_cache_ptr=v,
            slot_mapping_ptr=slot_mapping, k_scale=layer._k_scale, v_scale=layer._v_scale,
            key_stride=key.stride(0), value_stride=value.stride(0),
            block_stride=k.stride(0), head_stride=k.stride(2), page_stride=k.stride(1),
            dim_stride_k=0, dim_stride_v=0, num_heads=heads, head_size=width,
            block_size=k.shape[1], x=1, USE_HEAD_MAJOR_LAYOUT=False,
            INTERLEAVED_V_PACK_FACTOR=0, FP8_KV_CACHE=True, TILE_SIZE=tile,
            num_warps=8, num_stages=4,
        )

    def fused_rope_kvcache_supported(self):
        # The fused writer does not take the requested FP8 storage dtype.
        return self.kv_cache_dtype != "fp8_e5m2" and super().fused_rope_kvcache_supported()


class HcuTritonAttentionBackend(TritonAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return HcuTritonAttentionImpl
