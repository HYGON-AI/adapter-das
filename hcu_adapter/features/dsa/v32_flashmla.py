# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Delegate eligible V3.2 DSA layers to Core's per-layer attention selector."""
from functools import wraps

from hcu_adapter.infra.native_namespace import bind_native


def _selected(config, *, packed_banks=False, native_owner=False):
    attention = config.attention_config
    backend = getattr(attention.backend, "name", attention.backend)
    dtype = config.cache_config.cache_dtype
    from hcu_adapter.bridges import vllm_sparse_flashmla as provider

    if provider.using_boltops():
        # Delegate only the native single-bank reader. Multi-bank plugins
        # require their own reader even with unquantized KV.
        if (not native_owner or backend not in (None, "FLASHMLA_SPARSE")
                or dtype not in ("auto", "bfloat16") or provider.op_disabled(provider.OP)
                or attention.hisparse_config is not None
                or config.parallel_config.decode_context_parallel_size != 1
                or config.parallel_config.prefill_context_parallel_size != 1):
            return False
        hf = config.model_config.hf_text_config
        return (getattr(hf, "kv_lora_rank", None) == 512
                and getattr(hf, "qk_rope_head_dim", None) in (0, 64))
    # Only a bank-aware owner can delegate an unresolved backend or unquantized
    # KV to Core. Plain V32 retains its explicit packed-only contract.
    explicit_packed = backend == "FLASHMLA_SPARSE" and dtype == "fp8_ds_mla"
    if not explicit_packed and not (
        packed_banks and backend in (None, "FLASHMLA_SPARSE")
        and dtype in ("auto", "bfloat16", "fp8_ds_mla")
    ):
        return False
    model = config.model_config
    hf = model.hf_text_config
    target_hf = hf
    if hf.model_type == "deepseek_mtp":
        target = getattr(config.speculative_config, "target_model_config", None)
        target_hf = getattr(target, "hf_text_config", None)
    # Core identifies V3.2 by its indexer even for older checkpoint metadata.
    # Only the exact Core layer owns the single-bank writer by construction.
    native_indexer = native_owner and hasattr(target_hf, "index_topk")
    # Recurrent layers must opt in to the same packed contract for *both*
    # banks. Older plugins have only the per-tensor window reader.
    if not (native_indexer or packed_banks
            or getattr(target_hf, "model_type", None) in ("glm_moe_dsa", "deepseek_v32")):
        return False
    from hcu_adapter.infra.hcu_env import vllm_custom_ops_allowed

    if not vllm_custom_ops_allowed() or provider.op_disabled(provider.OP):
        return False

    # Core's V32 fused writer stores 512 FP8 values, four FP32 scales and
    # 64 BF16 RoPE values. A plain per-tensor FP8 reader is incompatible.
    if ((getattr(hf, "kv_lora_rank", None), getattr(hf, "qk_rope_head_dim", None))
            != (512, 64) or attention.hisparse_config is not None
            or config.parallel_config.decode_context_parallel_size != 1):
        if explicit_packed:
            raise ValueError("V32 packed FLASHMLA_SPARSE requires D576, DCP1 and no HiSparse")
        return False
    if backend is not None:
        provider.require_available()
    return True


def _bind_indexer(module, attention, config):
    # Core's cache tensor is still a placeholder here. Identify its writer
    # from the cache class, not uses_shuffled_layout or expert quantization.
    op = getattr(attention, "indexer_op", None)
    if (getattr(op, "_hcu_glm_flashmla", None) is not False
            or type(op.k_cache) is not getattr(module, "DeepseekV32ROCmIndexerCache", None)
            or op.cache_layout not in (None, "SHUFFLE")
            or op.use_pcp or not op.skip_k_cache_insert):
        return
    heads = attention.indexer.n_head
    if heads not in (32, 64):
        return
    from . import glm_sparse_indexer

    glm_sparse_indexer.prepare(op, config)
    op._hcu_index_heads = heads
    op._hcu_glm_flashmla = True


def install(module):
    """Keep Core's writer, indexer, PCP gather, weight loader and MTP owner."""
    owner = module.DeepseekV32MLAAttention
    original = owner.__init__
    if getattr(original, "_hcu_v32_selector", False):
        return
    if original.__globals__.get("ROCMAiterMLASparseBackend") is not module.ROCMAiterMLASparseBackend:
        raise RuntimeError("V32 platform attention constructor changed owner")
    # None asks MLAAttention to use its official per-config selector. Never
    # change the platform module's imported backend or its capability checks.
    select = bind_native(original, {"ROCMAiterMLASparseBackend": None})

    @wraps(original)
    def initialize(self, vllm_config, *args, **kwargs):
        if not _selected(
            vllm_config, native_owner=type(self) is owner,
            packed_banks=getattr(type(self), "supports_packed_sparse_banks", False),
        ):
            return original(self, vllm_config, *args, **kwargs)
        select(self, vllm_config, *args, **kwargs)
        from hcu_adapter.bridges import vllm_sparse_flashmla as provider

        if provider.using_boltops():
            return
        _bind_indexer(module, self, vllm_config)
        # MLAAttention resolves kv_cache_dtype_skip_layers to "auto" before
        # selecting the reader. Leave its unquantized query flags untouched.
        if self.kv_cache_dtype == "auto" or (
            self.kv_cache_dtype == "bfloat16"
            and vllm_config.cache_config.cache_dtype == "bfloat16"
        ):
            return
        if (self.attn_backend.get_name() != "FLASHMLA_SPARSE"
                or self.kv_cache_dtype != "fp8_ds_mla" or self._fp8_kv_needs_view):
            raise RuntimeError("V32 FLASHMLA_SPARSE did not select the packed KV reader")
        # This platform flag controls only fused_q and _build_q_for_attn.
        # The packed writer uses kv_cache_dtype, independently of Q precision.
        self._fp8_kv = self._fp8_query

    initialize._hcu_v32_selector = True
    owner.__init__ = initialize
