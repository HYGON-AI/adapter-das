# SPDX-License-Identifier: Apache-2.0
"""FP8 DSA scoring for Core's shuffled indexer cache."""
import inspect
import logging

from hcu_adapter.infra.native_namespace import bind_native

from .glm_flashmla import ARCH, OP_NAME, SUPPORTED_ARCHES, add_indexer_split

logger = logging.getLogger("hcu.adapter")
_registered = None


def _pcp_options(use_pcp, shard_decode):
    # Keep the old Core call shape when no context gather is needed.
    if not use_pcp:
        return {}
    return dict(use_pcp=True, pcp_shard_decode_requests=shard_decode)


def _register(dispatch_key):
    global _registered
    if _registered is not None:
        return _registered

    import torch
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import (
        LayerNameType, _encode_layer_name, _resolve_layer_name, direct_register_custom_op,
    )
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core
    from hcu_adapter.kernels.shuffle_mqa_logits_triton import paged_logits

    if hasattr(torch.ops.vllm, OP_NAME):
        raise RuntimeError("GLM DSA Torch operator already has an owner")
    for name in ("top_k_per_row_prefill", "top_k_per_row_decode"):
        if not hasattr(torch.ops._C, name):
            raise RuntimeError(f"GLM DSA requires vLLM native {name}")

    def prefill_logits(q, kv, weights, starts, ends, *, provider_path=''):
        if provider_path:
            raise RuntimeError('GLM DSA cannot use a C4 prefill provider')
        from hcu_adapter.bridges.vllm_prefill_mqa import fp8_mqa_logits

        return fp8_mqa_logits(q, kv, weights, starts, ends)

    has_layout = "cache_layout" in inspect.signature(core.rocm_fp8_paged_mqa_logits_triton).parameters

    def decode_logits(q, cache, weights, lengths, tables, schedule, max_model_len, *,
                      compress_ratio=1, cache_layout=None, dcp_world_size=1):
        if dcp_world_size != 1 or cache_layout not in (None, "SHUFFLE"):
            raise RuntimeError("GLM DSA requires local SHUFFLE indexer cache")
        if compress_ratio != 1:
            raise RuntimeError("GLM DSA requires compress_ratio=1")
        if has_layout and q.shape[1] != 1:
            from hcu_adapter.kernels.vllm_paged_mqa_triton import paged_decode

            return paged_decode(core.rocm_fp8_paged_mqa_logits_triton, q, cache,
                                weights, lengths, tables, max_model_len,
                                cache_layout="SHUFFLE")
        # Core 0.36's direct Triton entry only reads block-flat keys.
        # Reduce heads inside the SHUFFLE scorer for both decode and MTP.
        workspace = core._decode_logits_workspace(q.shape[0] * q.shape[1], max_model_len)
        return paged_logits(q, cache, weights, lengths, tables, max_model_len, out=workspace)

    source = inspect.unwrap(core.rocm_aiter_sparse_attn_indexer)
    from hcu_adapter.features.dsa.sparse_indexer_abi import require_indexer_abi, require_prefill_abi

    require_indexer_abi(source, allow_parallel_defaults=True)
    require_prefill_abi(core.rocm_fp8_mqa_logits)
    scorer_names = {"rocm_fp8_mqa_logits", "rocm_fp8_paged_mqa_logits"}
    if not scorer_names.issubset(source.__code__.co_names):
        raise RuntimeError("GLM DSA ROCm indexer scoring calls changed")
    # The private callable keeps official K insertion, gather, profiling and
    # top-k. Its scorer substitutions belong only to this Adapter op.
    substitutions = {
        "rocm_fp8_mqa_logits": prefill_logits,
        "rocm_fp8_paged_mqa_logits": decode_logits,
    }
    # Match Core's profile to this scorer only. Other indexers may still
    # require a [heads, rows, width] intermediate for a two-stage reduction.
    if "_USE_FUSED_PAGED_MQA_LOGITS" in source.__code__.co_names:
        substitutions["_USE_FUSED_PAGED_MQA_LOGITS"] = True
    native = bind_native(source, substitutions)

    @eager_break_during_capture
    def indexer(
        hidden: torch.Tensor, prefix: LayerNameType, cache: torch.Tensor,
        q: torch.Tensor, k: torch.Tensor | None, weights: torch.Tensor,
        output: torch.Tensor, max_len: int, max_total: int, skip_insert: bool,
        use_pcp: bool, shard_decode: bool,
    ) -> None:
        metadata_map = get_forward_context().attn_metadata
        if isinstance(metadata_map, dict):
            index_metadata = metadata_map[_resolve_layer_name(prefix)]
            decode = index_metadata.decode
            if (
                cache.dtype != torch.uint8 or cache.ndim != 3 or cache.shape[-1] != 132
                or (cache.shape[1] != 1 and cache.shape[1] % 16 != 0)
                or cache.stride(1) != 132 or cache.stride(2) != 1
                or cache.stride(0) < cache.shape[1] * 132 or cache.stride(0) % 4
                or cache.storage_offset() % 4
            ):
                raise RuntimeError("GLM DSA indexer cache has incompatible packed strides")
        native(
            hidden, prefix, cache, q, None if k is None else k.contiguous(), weights,
            128, "ue8m0", 2048, 128, max_len, max_total, output,
            skip_k_cache_insert=skip_insert, **_pcp_options(use_pcp, shard_decode),
        )

    def fake(hidden, prefix, cache, q, k, weights, output, max_len, max_total,
             skip_insert, use_pcp, shard_decode):
        core.rocm_aiter_sparse_attn_indexer_fake(
            hidden, prefix, cache, q, k, weights, 128, "ue8m0", 2048, 128,
            max_len, max_total, output, skip_k_cache_insert=skip_insert, **_pcp_options(use_pcp, shard_decode),
        )

    def forward(layer, hidden_states, q_quant, k, weights):
        if (
            not isinstance(q_quant, torch.Tensor)
            or q_quant.shape != (hidden_states.shape[0], getattr(layer, "_hcu_index_heads", 32), 128)
            or q_quant.dtype != core.FP8_DTYPE or q_quant.stride(-1) != 1
            or layer.skip_k_cache_insert != (k is None)
            or (k is not None and k.shape != (hidden_states.shape[0], 128))
            or weights.shape != q_quant.shape[:2] or weights.dtype != torch.float32
        ):
            raise RuntimeError("GLM DSA indexer received incompatible Q, K or weights")
        torch.ops.vllm.hcu_glm52_gfx936_dsa_indexer(
            hidden_states, _encode_layer_name(layer.k_cache.prefix),
            layer.k_cache.kv_cache, q_quant, k, weights, layer.topk_indices_buffer,
            layer.max_model_len, layer.max_total_seq_len, layer.skip_k_cache_insert,
            layer.use_pcp, bool(getattr(layer, "pcp_shard_decode_requests", False)),
        )
        return layer.topk_indices_buffer

    direct_register_custom_op(
        OP_NAME, indexer, mutates_args=["cache", "output"],
        fake_impl=fake, dispatch_key=dispatch_key,
    )
    _registered = forward
    logger.debug("DSA uses the shared FP8 prefill scorer and SHUFFLE decode")
    return _registered


def _core_shuffled_indexer(config):
    """Core V32 uses the same shuffled index keys for W4 and INT8 experts."""
    quantization = getattr(config.model_config, "quantization", None)
    if quantization == "hcu_channel_w4a8":
        return True
    # SlimQuant keeps its checkpoint name but resolves to the same dynamic
    # INT8 linear format as channel CT. Both require the packed V32 reader.
    if quantization not in ("compressed-tensors", "slimquant_w4a8"):
        return False
    # Do not claim the separate channel-FP8 model or a different KV reader.
    attention = getattr(config, "attention_config", None)
    backend = getattr(attention, "backend", None)
    return (
        getattr(getattr(config, "quant_config", None), "quant_format", None) == "int-quantized"
        and getattr(backend, "name", backend) == "FLASHMLA_SPARSE"
        and getattr(attention, "hisparse_config", None) is None
        and getattr(getattr(config, "cache_config", None), "cache_dtype", None) == "fp8_ds_mla"
    )


def matches(config):
    model = config.model_config
    if ARCH in (getattr(model.hf_config, "architectures", None) or ()):
        return True
    text = getattr(model, "hf_text_config", None)
    family = getattr(text, "model_type", None)
    explicit_int4 = (family == "glm_moe_dsa"
                     and getattr(model, "quantization", None) == "glm53-channel-int4")
    if family not in ("glm_loop_text", "glm_loop_mtp"):
        # Core's platform DSA reader consumes the same shuffled FP8 indexer
        # cache for the packed backbone and its separately built MTP draft.
        if family == "deepseek_mtp":
            target = getattr(getattr(config, "speculative_config", None),
                             "target_model_config", None)
            family = getattr(getattr(target, "hf_config", None), "model_type", None)
        if (family != "glm_moe_dsa"
                or (not explicit_int4 and not _core_shuffled_indexer(config))
                or config.parallel_config.decode_context_parallel_size != 1):
            return False
    if (getattr(text, "index_n_heads", None), getattr(text, "index_head_dim", None),
            getattr(text, "index_topk", None)) != (32, 128, 2048):
        return False
    from hcu_adapter.infra.hcu_env import vllm_custom_ops_allowed

    if not vllm_custom_ops_allowed():
        return False
    from hcu_adapter.bridges.vllm import detect_hcu

    detected = detect_hcu()
    if not detected.detected or detected.architecture not in SUPPORTED_ARCHES:
        return False
    if explicit_int4:
        # Core 0.36 keeps its V32 owner. Reuse the explicit provider's
        # admission checks without rewriting the model or enabling ROCm AITER.
        from .glm_flashmla import _channel_int4

        attention = config.attention_config
        parallel = config.parallel_config
        return (
            _channel_int4(config, detected.architecture, text)
            and parallel.prefill_context_parallel_size == parallel.data_parallel_size == 1
            and getattr(attention.backend, "name", attention.backend) == "FLASHMLA_SPARSE"
            and attention.hisparse_config is None
            and config.cache_config.cache_dtype == "fp8_ds_mla"
        )
    return True


def prepare(layer, config):
    from vllm.platforms import current_platform

    if (
        layer.compress_ratio != 1 or layer.topk_tokens != 2048 or layer.head_dim != 128
        or layer.use_fp4_cache or layer.quant_block_size != 128 or layer.scale_fmt != "ue8m0"
        or layer.candidate_blocks is not None or layer.candidate_block_size
        or layer.candidate_write or layer.dcp_world_size != 1
        or (layer.use_pcp and (layer.skip_k_cache_insert or not _core_shuffled_indexer(config)))
    ):
        raise ValueError("GLM DSA requires FP8 cache, ratio=1, top-k=2048, head_dim=128, quant_block_size=128, scale_fmt=ue8m0, DCP=1, no candidate blocks or writes and Core K insertion for packed PCP")
    if layer.use_pcp:
        from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core
        params = inspect.signature(core.rocm_aiter_sparse_attn_indexer).parameters
        if not {"use_pcp", "pcp_shard_decode_requests"} <= params.keys():
            raise ValueError("GLM DSA PCP requires the Core parallel indexer ABI")
    add_indexer_split(config.compilation_config)
    _register(current_platform.dispatch_key)


def forward(layer, hidden_states, q_quant, k, weights):
    return _registered(layer, hidden_states, q_quant, k, weights)
