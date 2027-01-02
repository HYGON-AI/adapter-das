"""Core contracts shared by sparse indexers and their workspace profiles."""

import inspect


def reduced_decode_bindings(indexer):
    """Select Core's rows-by-width profile only for head-reducing scorers."""
    names = indexer.__code__.co_names
    flag = '_USE_FUSED_PAGED_MQA_LOGITS'
    if flag not in names:  # Older Core: keep the caller's legacy reservation.
        return {}
    if ('_decode_logits_workspace' not in names
            or not callable(indexer.__globals__.get('_decode_logits_workspace'))):
        raise RuntimeError('Core sparse indexer reduced workspace ABI changed')
    return {flag: True}

PARAMETERS = (
    'hidden_states', 'k_cache_prefix', 'kv_cache', 'q_fp8', 'k', 'weights',
    'quant_block_size', 'scale_fmt', 'topk_tokens', 'head_dim', 'max_model_len',
    'total_seq_lens', 'topk_indices_buffer', 'skip_k_cache_insert', 'compress_ratio',
    'candidate_blocks', 'candidate_block_size', 'candidate_write',
)
DEFAULTS = dict(skip_k_cache_insert=False, compress_ratio=1, candidate_blocks=None,
                candidate_block_size=0, candidate_write=False)


_PARALLEL_DEFAULTS = dict(use_pcp=False, pcp_shard_decode_requests=False,
                          cache_layout=None, dcp_rank=0, dcp_world_size=1,
                          cp_interleave=1)


def require_indexer_abi(function, *, require_provider=False, allow_parallel_defaults=False):
    parameters = inspect.signature(function).parameters
    extended = PARAMETERS + ('prefill_logits_provider',)
    accepted = (PARAMETERS, extended)
    if allow_parallel_defaults:
        local = PARAMETERS + tuple(_PARALLEL_DEFAULTS)
        accepted += (local, local + ('prefill_logits_provider',))
    if tuple(parameters) not in accepted:
        raise RuntimeError('Core sparse indexer ABI changed')
    for name, parameter in parameters.items():
        expected = DEFAULTS.get(name, _PARALLEL_DEFAULTS.get(name, inspect.Parameter.empty))
        if name == 'prefill_logits_provider':
            expected = ''
        if (parameter.default != expected
                or parameter.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD):
            raise RuntimeError('Core sparse indexer ABI changed')
    if require_provider and 'prefill_logits_provider' not in parameters:
        raise RuntimeError('C4 native prefill requires the explicit Core prefill_logits_provider seam')


def require_prefill_abi(function):
    parameters = inspect.signature(function).parameters
    names = ('q', 'kv', 'weights', 'cu_seqlen_ks', 'cu_seqlen_ke')
    if tuple(parameters) not in (names, names + ('provider_path',)):
        raise RuntimeError('Core sparse indexer prefill ABI changed')
    for name, parameter in parameters.items():
        default = '' if name == 'provider_path' else inspect.Parameter.empty
        kind = (inspect.Parameter.KEYWORD_ONLY if name == 'provider_path'
                else inspect.Parameter.POSITIONAL_OR_KEYWORD)
        if parameter.default != default or parameter.kind != kind:
            raise RuntimeError('Core sparse indexer prefill ABI changed')


def require_paged_abi(function):
    parameters = inspect.signature(function).parameters
    names = ('q_fp8', 'kv_cache_fp8', 'weights', 'context_lens', 'block_tables', 'max_model_len')
    if tuple(parameters) not in (names, names + ('cache_layout',)):
        raise RuntimeError('Core sparse indexer paged scorer ABI changed')
    for name, parameter in parameters.items():
        default = 'NORMAL' if name == 'cache_layout' else inspect.Parameter.empty
        kind = (inspect.Parameter.KEYWORD_ONLY if name == 'cache_layout'
                else inspect.Parameter.POSITIONAL_OR_KEYWORD)
        if parameter.default != default or parameter.kind != kind:
            raise RuntimeError('Core sparse indexer paged scorer ABI changed')
