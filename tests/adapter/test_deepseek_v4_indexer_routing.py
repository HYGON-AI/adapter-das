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
@pytest.mark.parametrize('tensor,data,route', [
    (8, 1, 'tp'), (1, 8, 'dp'), (4, 1, 'tp'), (4, 2, 'tp'), (8, 8, 'tp'),
    (1, 1, None), (1, 4, None), (0, 1, None), (4, 0, None),
])
def test_exclusive_topology_dispatch(monkeypatch, architecture, tensor, data, route):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: Namespace(
        detected=architecture is not None, architecture=architecture))
    settings = config(tensor, data)
    expect_tp = route == 'tp' and architecture in ('gfx936', 'gfx938')
    expect_dp = route == 'dp' and architecture == 'gfx938'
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
@pytest.mark.parametrize('tensor,data', [(8, 1), (1, 8), (4, 1), (4, 2)])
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


@pytest.fixture
def flash_dp8(monkeypatch):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: Namespace(detected=True, architecture='gfx936'))
    monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS', raising=False)
    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    cfg = config(1, 8)
    cfg.model_config.quantization = 'hcu_dsv4_slimquant_w4a8'
    cfg.parallel_config.pipeline_parallel_size = 1
    model = cfg.model_config.hf_config
    model.n_routed_experts = 256
    model.num_experts_per_tok = 6
    model.moe_intermediate_size = 2048
    return cfg


def test_gfx936_flash_dp8_uses_dp_operator(flash_dp8, monkeypatch):
    calls = []
    monkeypatch.setattr(dp, 'ensure_native_operator', lambda *, tp=False: calls.append(tp))
    monkeypatch.setattr(dp, 'publish_compile_factor', lambda: calls.append('factor'))
    layer = Namespace(compress_ratio=4, use_fp4_cache=False, skip_k_cache_insert=True,
                      head_dim=128, topk_tokens=512, quant_block_size=128,
                      scale_fmt='ue8m0', candidate_blocks=None, candidate_block_size=0,
                      candidate_write=False)
    assert owner.matches(flash_dp8) and not owner._matches_tp(flash_dp8)
    owner.prepare(layer, flash_dp8)
    assert layer._hcu_c4_dp and calls == [False, 'factor']
    assert owner.prefill_provider_path(flash_dp8) is None
    layer.candidate_write = True
    with pytest.raises(ValueError, match='no candidates'):
        dp.prepare(layer, flash_dp8)
    assert calls == [False, 'factor']


@pytest.mark.parametrize('field,value', [
    ('n_routed_experts', 384), ('num_experts_per_tok', 8),
    ('moe_intermediate_size', 2304), ('quantization', 'fp8'),
    ('pipeline_parallel_size', 2), ('data_parallel_size', 4),
    ('enable_expert_parallel', False), ('prefill_context_parallel_size', 2),
    ('decode_context_parallel_size', 2), ('cache_dtype', 'bfloat16'),
])
def test_gfx936_flash_dp8_rejects_other_profiles(flash_dp8, field, value):
    assert dp.matches(flash_dp8)
    target, = [obj for obj in (flash_dp8.model_config, flash_dp8.model_config.hf_config,
                              flash_dp8.parallel_config, flash_dp8.cache_config)
               if hasattr(obj, field)]
    setattr(target, field, value)
    assert not owner.matches(flash_dp8)


@pytest.mark.parametrize('name,value', [
    ('VLLM_HCU_USE_CUSTOM_OPS', '0'), ('HCU_DISABLE_OPS', 'vllm_sparse_indexer'),
])
def test_gfx936_flash_dp8_respects_switches(flash_dp8, monkeypatch, name, value):
    assert dp.matches(flash_dp8)
    monkeypatch.setenv(name, value)
    assert not owner.matches(flash_dp8)
