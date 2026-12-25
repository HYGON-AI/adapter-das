"""Both inspected Core contracts remain usable by all indexer owners."""

import inspect

import pytest

from hcu_adapter.features.dsa.sparse_indexer_abi import (
    DEFAULTS, PARAMETERS, require_indexer_abi, require_paged_abi, require_prefill_abi,
)


def core_function(provider=False):
    signature = inspect.Signature([
        inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                          default=DEFAULTS.get(name, inspect.Parameter.empty))
        for name in PARAMETERS
    ] + ([inspect.Parameter('prefill_logits_provider',
                            inspect.Parameter.POSITIONAL_OR_KEYWORD, default='')]
         if provider else []))

    def function():
        pass

    function.__signature__ = signature
    return function


@pytest.mark.parametrize('provider', [False, True])
def test_known_core_contracts(provider):
    function = core_function(provider)
    require_indexer_abi(function)
    if provider:
        require_indexer_abi(function, require_provider=True)
    else:
        with pytest.raises(RuntimeError, match='explicit Core'):
            require_indexer_abi(function, require_provider=True)


@pytest.mark.parametrize('change', ['unknown', 'default', 'kind', 'required'])
def test_uninspected_signatures_fail_closed(change):
    function = core_function(True)
    parameters = list(inspect.signature(function).parameters.values())
    if change == 'unknown':
        parameters[-1] = parameters[-1].replace(name='another_provider')
    elif change == 'default':
        parameters[-1] = parameters[-1].replace(default=None)
    elif change == 'required':
        parameters[0] = parameters[0].replace(kind=inspect.Parameter.POSITIONAL_ONLY)
    else:
        parameters[-1] = parameters[-1].replace(kind=inspect.Parameter.KEYWORD_ONLY)
    function.__signature__ = inspect.Signature(parameters)
    with pytest.raises(RuntimeError, match='ABI changed'):
        require_indexer_abi(function)


@pytest.mark.parametrize('provider', [False, True])
def test_prefill_scorer_accepts_only_known_keyword_extension(provider):
    def scorer(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke):
        pass

    signature = inspect.signature(scorer)
    if provider:
        scorer.__signature__ = signature.replace(parameters=[
            *signature.parameters.values(),
            inspect.Parameter('provider_path', inspect.Parameter.KEYWORD_ONLY, default=''),
        ])
    require_prefill_abi(scorer)
    scorer.__signature__ = signature.replace(parameters=[
        *signature.parameters.values(),
        inspect.Parameter('provider_path', inspect.Parameter.KEYWORD_ONLY, default=None),
    ])
    with pytest.raises(RuntimeError, match='prefill ABI changed'):
        require_prefill_abi(scorer)


@pytest.mark.parametrize('layout', [False, True])
def test_paged_scorer_accepts_only_known_layout_extension(layout):
    def scorer(q_fp8, kv_cache_fp8, weights, context_lens, block_tables, max_model_len):
        pass

    signature = inspect.signature(scorer)
    if layout:
        scorer.__signature__ = signature.replace(parameters=[
            *signature.parameters.values(),
            inspect.Parameter('cache_layout', inspect.Parameter.KEYWORD_ONLY, default='NORMAL'),
        ])
    require_paged_abi(scorer)
    scorer.__signature__ = signature.replace(parameters=[
        *signature.parameters.values(),
        inspect.Parameter('cache_layout', inspect.Parameter.KEYWORD_ONLY, default='SHUFFLE'),
    ])
    with pytest.raises(RuntimeError, match='paged scorer ABI changed'):
        require_paged_abi(scorer)
