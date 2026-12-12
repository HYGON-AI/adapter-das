"""Admit the target HCU C4 indexer to Core's existing native FP8 operator."""

from threading import Lock

from hcu_adapter.infra.kill_switch import op_disabled

_registration_lock = Lock()


def ensure_native_operator():
    import torch

    with _registration_lock:
        if hasattr(torch.ops.vllm, 'rocm_aiter_sparse_attn_indexer'):
            return
        from vllm.platforms import current_platform
        from vllm.utils.torch_utils import direct_register_custom_op
        from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
            rocm_aiter_sparse_attn_indexer,
            rocm_aiter_sparse_attn_indexer_fake,
        )

        direct_register_custom_op(
            op_name='rocm_aiter_sparse_attn_indexer',
            op_func=rocm_aiter_sparse_attn_indexer,
            mutates_args=['topk_indices_buffer', 'candidate_blocks'],
            fake_impl=rocm_aiter_sparse_attn_indexer_fake,
            dispatch_key=current_platform.dispatch_key,
        )


def matches(config):
    model = config.model_config.hf_config
    return (
        not op_disabled('vllm_sparse_indexer')
        and getattr(model, 'model_type', None) == 'deepseek_v4'
        and getattr(model, 'hidden_size', None) == 4096
        and getattr(model, 'index_n_heads', None) == 64
        and getattr(model, 'index_head_dim', None) == 128
        and getattr(model, 'index_topk', None) == 512
    )


def prefill_provider_path(config):
    if config is None:
        return None
    from hcu_adapter.bridges.vllm import detect_hcu

    detected = detect_hcu()
    parallel = config.parallel_config
    if (
        not matches(config) or not detected.detected or detected.architecture != 'gfx938'
        or parallel.tensor_parallel_size != 8 or not parallel.enable_expert_parallel
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or config.cache_config.cache_dtype != 'fp8_ds_mla'
    ):
        return None
    return 'hcu_adapter.kernels.vllm_prefill_mqa_lightop.fp8_mqa_logits'


def prepare(layer, config):
    from hcu_adapter.bridges.vllm import detect_hcu

    detected = detect_hcu()
    parallel = config.parallel_config
    if not detected.detected or detected.architecture not in ('gfx936', 'gfx938'):
        raise ValueError('DeepSeek-V4 C4 indexer requires genuine gfx936 or gfx938')
    if (
        layer.compress_ratio != 4 or layer.use_fp4_cache
        or not layer.skip_k_cache_insert or layer.head_dim != 128
        or layer.topk_tokens != 512 or layer.quant_block_size != 128
        or layer.scale_fmt != 'ue8m0' or layer.candidate_blocks is not None
        or layer.candidate_block_size or layer.candidate_write
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.tensor_parallel_size != 8 or not parallel.enable_expert_parallel
    ):
        raise ValueError('DeepSeek-V4 C4 indexer requires FP8 source-owned K, TP8/EP, PCP1/DCP1 and no candidates')
    provider = prefill_provider_path(config)
    if provider:
        import inspect
        from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_aiter_sparse_attn_indexer

        if 'prefill_logits_provider' not in inspect.signature(rocm_aiter_sparse_attn_indexer).parameters:
            raise RuntimeError('C4 native prefill requires the explicit Core prefill_logits_provider seam')
    layer._hcu_prefill_logits_provider = provider or ''
    ensure_native_operator()
    from vllm.logger import init_logger

    init_logger('vllm.hcu.deepseek_v4_indexer').info_once(
        'HCU DeepSeek-V4 C4 indexer: Core native FP8 operator on %s, '
        'original cache/gather/top-k/Graph ownership; no AITER architecture spoofing',
        detected.architecture,
    )


def forward(layer, hidden_states, q_quant, k, weights):
    import torch
    from vllm.utils.torch_utils import _encode_layer_name

    if op_disabled('vllm_sparse_indexer'):
        raise RuntimeError('DeepSeek-V4 C4 indexer was disabled; restart the process')
    if (
        k is not None or not isinstance(q_quant, torch.Tensor)
        or q_quant.ndim != 3 or q_quant.shape[1:] != (64, 128)
        or q_quant.dtype != torch.float8_e4m3fn
        or weights.shape != q_quant.shape[:2] or weights.dtype != torch.float32
        or hidden_states.shape[0] != q_quant.shape[0]
    ):
        raise ValueError('DeepSeek-V4 C4 indexer requires source-owned K, FP8 Q and FP32 per-head weights')
    options = dict(skip_k_cache_insert=True, compress_ratio=4)
    provider = getattr(layer, '_hcu_prefill_logits_provider', '')
    if provider:
        options['prefill_logits_provider'] = provider
    return torch.ops.vllm.rocm_aiter_sparse_attn_indexer(
        hidden_states, _encode_layer_name(layer.k_cache.prefix),
        layer.k_cache.kv_cache, q_quant, None, weights,
        layer.quant_block_size, layer.scale_fmt, layer.topk_tokens, layer.head_dim,
        layer.max_model_len, layer.max_total_seq_len, layer.topk_indices_buffer,
        **options,
    )
