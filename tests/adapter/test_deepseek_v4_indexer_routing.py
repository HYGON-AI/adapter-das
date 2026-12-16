"""C4 topologies are mutually exclusive and foreign models remain untouched."""

from types import SimpleNamespace as Namespace

import pytest

from hcu_adapter.features.dsa import deepseek_v4_dp_indexer as dp
from hcu_adapter.features.dsa import deepseek_v4_indexer as owner


def config(tensor=8, data=1):
    return Namespace(
        model_config=Namespace(hf_config=Namespace(
            model_type='deepseek_v4', hidden_size=4096, index_n_heads=64,
            index_head_dim=128, index_topk=512)),
        cache_config=Namespace(cache_dtype='fp8_ds_mla'),
        parallel_config=Namespace(
            tensor_parallel_size=tensor, data_parallel_size=data,
            enable_expert_parallel=True, prefill_context_parallel_size=1,
            decode_context_parallel_size=1))


@pytest.mark.parametrize('architecture', ['gfx936', 'gfx938', 'gfx950', None])
@pytest.mark.parametrize('tensor,data', [(8, 1), (1, 8), (4, 2), (8, 8)])
def test_exclusive_topology_dispatch(monkeypatch, architecture, tensor, data):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: Namespace(
        detected=architecture is not None, architecture=architecture))
    settings = config(tensor, data)
    expect_tp = (tensor, data) == (8, 1) and architecture in ('gfx936', 'gfx938')
    expect_dp = (tensor, data) == (1, 8) and architecture == 'gfx938'
    assert owner._matches_tp(settings) == expect_tp
    assert dp.matches(settings) == expect_dp
    assert owner.matches(settings) == (expect_tp or expect_dp)


@pytest.mark.parametrize('module', [owner, dp])
def test_early_non_target_and_disabled_gate(module, monkeypatch):
    foreign = Namespace(model_config=Namespace(hf_config=Namespace(model_type='hy_v3')))
    assert not module.matches(foreign)
    monkeypatch.setenv('HCU_DISABLE_OPS', 'vllm_sparse_indexer')
    del foreign.model_config.hf_config.model_type
    assert not module.matches(foreign)


@pytest.mark.parametrize('field,value', [
    ('cache_dtype', 'bfloat16'), ('enable_expert_parallel', False),
    ('prefill_context_parallel_size', 2), ('decode_context_parallel_size', 2),
])
@pytest.mark.parametrize('tensor,data', [(8, 1), (1, 8)])
def test_unqualified_cache_or_parallel_returns_to_original_route(monkeypatch, field, value, tensor, data):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: Namespace(detected=True, architecture='gfx938'))
    settings = config(tensor, data)
    setattr(settings.cache_config if field == 'cache_dtype' else settings.parallel_config, field, value)
    assert not owner.matches(settings)


def test_dp_layer_retains_its_operator_and_no_tp_provider(monkeypatch):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: Namespace(detected=True, architecture='gfx938'))
    calls = []
    monkeypatch.setattr(dp, 'prepare', lambda layer, settings: calls.append('prepare'))
    monkeypatch.setattr(dp, 'forward', lambda *args: calls.append('forward') or 'dp')
    layer = Namespace()
    owner.prepare(layer, config(1, 8))
    assert owner.forward(layer, None, None, None, None) == 'dp'
    assert calls == ['prepare', 'forward']
    assert owner.prefill_provider_path(config(1, 8)) is None
