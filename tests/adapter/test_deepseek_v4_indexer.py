"""C4 owner admission and unchanged Core arguments; GPU numerics are separate."""

from types import SimpleNamespace as Namespace

import pytest
import torch

from hcu_adapter.features.dsa import deepseek_v4_indexer as owner


def config():
    return Namespace(
        model_config=Namespace(hf_config=Namespace(
            model_type='deepseek_v4', hidden_size=4096, index_n_heads=64,
            index_head_dim=128, index_topk=512,
        )),
        parallel_config=Namespace(
            tensor_parallel_size=1, data_parallel_size=8,
            enable_expert_parallel=True, prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )


def layer():
    return Namespace(
        compress_ratio=4, use_fp4_cache=False, skip_k_cache_insert=True,
        head_dim=128, topk_tokens=512, quant_block_size=128, scale_fmt='ue8m0',
        candidate_blocks=None, candidate_block_size=0, candidate_write=False,
        k_cache=Namespace(prefix='probe', kv_cache=torch.empty(0)),
        max_model_len=1048576, max_total_seq_len=8192,
        topk_indices_buffer=torch.empty((2, 512), dtype=torch.int32),
    )


@pytest.mark.parametrize('field,value', [
    ('model_type', 'deepseek_v41'), ('hidden_size', 5120),
    ('index_n_heads', 32), ('index_head_dim', 64), ('index_topk', 2048),
])
def test_foreign_profiles_are_not_admitted(field, value):
    candidate = config()
    assert owner.matches(candidate)
    setattr(candidate.model_config.hf_config, field, value)
    assert not owner.matches(candidate)


def test_prepare_preserves_configuration_and_publishes_only_native_op(monkeypatch):
    from hcu_adapter.bridges import vllm
    from vllm import envs

    monkeypatch.setattr(envs, 'environment_variables', dict(envs.environment_variables))
    monkeypatch.setattr(vllm, 'detect_hcu', lambda: Namespace(detected=True, architecture='gfx938'))
    calls = []
    monkeypatch.setattr(owner, 'ensure_native_operator', lambda: calls.append('register'))
    candidate = config()
    owner.prepare(layer(), candidate)
    assert calls == ['register']
    assert candidate.parallel_config.data_parallel_size == 8
    assert candidate.parallel_config.tensor_parallel_size == 1
    assert envs.compile_factors()[owner._FACTOR] == owner.implementation_identity()


@pytest.mark.parametrize('field,value', [
    ('tensor_parallel_size', 8), ('data_parallel_size', 4),
    ('enable_expert_parallel', False), ('prefill_context_parallel_size', 2),
    ('decode_context_parallel_size', 2),
])
def test_parallel_qualification_is_narrow(monkeypatch, field, value):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: Namespace(detected=True, architecture='gfx938'))
    candidate = config()
    setattr(candidate.parallel_config, field, value)
    with pytest.raises(ValueError, match='TP1/DP8/EP'):
        owner.prepare(layer(), candidate)


def test_forward_preserves_core_cache_and_output_ownership(monkeypatch):
    candidate = layer()
    calls = []
    monkeypatch.setattr(torch.ops.vllm, 'hcu_dsv4_c4_sparse_indexer',
                        lambda *args, **kwargs: calls.append((args, kwargs)) or candidate.topk_indices_buffer,
                        raising=False)
    query = torch.zeros((2, 64, 128), dtype=torch.float8_e4m3fn)
    weights = torch.ones((2, 64))
    hidden = torch.empty((2, 4096))
    result = owner.forward(candidate, hidden, query, None, weights)
    assert result is candidate.topk_indices_buffer
    arguments, keywords = calls[0]
    assert arguments[0] is hidden and arguments[2] is candidate.k_cache.kv_cache
    assert arguments[3] is query and arguments[4] is None and arguments[5] is weights
    assert arguments[10:12] == (1048576, 8192)
    assert arguments[12] is candidate.topk_indices_buffer
    assert keywords == {'skip_k_cache_insert': True, 'compress_ratio': 4}


def test_existing_core_native_operator_is_not_replaced(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(torch.ops.vllm, 'rocm_aiter_sparse_attn_indexer', sentinel, raising=False)
    owner.ensure_native_operator()
    assert torch.ops.vllm.rocm_aiter_sparse_attn_indexer is sentinel


def test_profile_workspace_reserves_reduced_logits_without_architecture_spoofing():
    calls = []
    manager = Namespace(get_simultaneous=lambda *requests: calls.append(requests))
    owner._C4Workspace(manager).get_simultaneous(((64, 8, 1048576), torch.float32))
    assert calls == [(((8, 1048576), torch.float32),)]
    owner._C4Workspace(manager).get_simultaneous(((8192, 128), torch.uint8))
    assert calls[-1] == (((8192, 128), torch.uint8),)


def test_private_operator_preserves_core_function_and_platform_flags():
    import inspect
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core

    original = core.rocm_aiter_sparse_attn_indexer
    flags = core._ON_GFX942, core._ON_GFX950
    implementation = inspect.unwrap(owner._native_operator())
    assert core.rocm_aiter_sparse_attn_indexer is original
    assert (core._ON_GFX942, core._ON_GFX950) == flags
    assert implementation.__code__ is inspect.unwrap(original).__code__
    assert implementation.__globals__ is not inspect.unwrap(original).__globals__
