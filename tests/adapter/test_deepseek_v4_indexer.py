"""C4 admission and native argument ownership; device numerics are separate."""

from types import SimpleNamespace as NS

import pytest
import torch

from hcu_adapter.features.dsa import deepseek_v4_indexer as owner


@pytest.fixture(autouse=True)
def target_hardware(monkeypatch):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: NS(detected=True, architecture='gfx938'))


def config():
    return NS(
        cache_config=NS(cache_dtype='fp8_ds_mla'),
        model_config=NS(hf_config=NS(
            model_type='deepseek_v4', hidden_size=4096, index_n_heads=64,
            index_head_dim=128, index_topk=512,
        )),
        parallel_config=NS(
            tensor_parallel_size=8, enable_expert_parallel=True,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
        ),
    )


def layer():
    return NS(
        compress_ratio=4, use_fp4_cache=False, skip_k_cache_insert=True,
        head_dim=128, topk_tokens=512, quant_block_size=128, scale_fmt='ue8m0',
        candidate_blocks=None, candidate_block_size=0, candidate_write=False,
        k_cache=NS(prefix='model.layers.2.indexer.k_cache', kv_cache=torch.empty(0)),
        max_model_len=1048576, max_total_seq_len=16384,
        topk_indices_buffer=torch.empty((2, 512), dtype=torch.int32),
    )


def test_exact_model_matches_without_a_global_aiter_toggle(monkeypatch):
    monkeypatch.delenv('VLLM_ROCM_USE_AITER', raising=False)
    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    assert owner.matches(config())


@pytest.mark.parametrize('field,value', [
    ('model_type', 'deepseek_v41'), ('hidden_size', 7168),
    ('index_n_heads', 32), ('index_head_dim', 64), ('index_topk', 2048),
])
def test_other_profiles_do_not_change_routing(field, value):
    candidate = config()
    setattr(candidate.model_config.hf_config, field, value)
    assert not owner.matches(candidate)


def test_existing_kill_switch_disables_admission_and_active_calls(monkeypatch):
    monkeypatch.setenv('HCU_DISABLE_OPS', 'vllm_sparse_indexer')
    assert not owner.matches(config())
    with pytest.raises(RuntimeError, match='disabled'):
        owner.forward(layer(), None, None, None, None)


@pytest.mark.parametrize('architecture', ['gfx928', 'gfx942', None])
def test_other_architectures_are_not_spoofed(monkeypatch, architecture):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: NS(detected=True, architecture=architecture))
    with pytest.raises(ValueError, match='genuine gfx936 or gfx938'):
        owner.prepare(layer(), config())


@pytest.mark.parametrize('architecture', ['gfx936', 'gfx938'])
@pytest.mark.parametrize('extended', [False, True])
def test_tp_prefill_uses_provider_only_when_supported(monkeypatch, architecture, extended):
    import inspect
    from hcu_adapter.bridges import vllm
    from hcu_adapter.features.dsa import deepseek_v4_dp_indexer as private
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core

    function = core.rocm_aiter_sparse_attn_indexer
    signature = inspect.signature(function)
    parameters = [param for param in signature.parameters.values()
                  if param.name != 'prefill_logits_provider']
    if extended:
        parameters.append(inspect.Parameter('prefill_logits_provider',
                                            inspect.Parameter.POSITIONAL_OR_KEYWORD, default=''))
    monkeypatch.setattr(function, '__signature__', signature.replace(parameters=parameters), raising=False)
    calls = []
    monkeypatch.setattr(vllm, 'detect_hcu', lambda: NS(detected=True, architecture=architecture))
    monkeypatch.setattr(owner, 'ensure_native_operator', lambda: calls.append('provider'))
    monkeypatch.setattr(private, 'ensure_native_operator', lambda *, tp: calls.append(('private', tp)))
    candidate = layer()
    owner.prepare(candidate, config())
    use_provider = architecture == 'gfx938' and extended
    assert calls == (['provider'] if use_provider else [('private', True)])
    assert bool(candidate._hcu_prefill_logits_provider) == use_provider
    assert candidate._hcu_c4_dp is False


@pytest.mark.parametrize('field,value', [
    ('compress_ratio', 1), ('use_fp4_cache', True), ('skip_k_cache_insert', False),
    ('candidate_blocks', torch.empty(1)), ('head_dim', 64), ('topk_tokens', 2048),
])
def test_unsupported_layer_fails_before_native_execution(monkeypatch, field, value):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: NS(detected=True, architecture='gfx938'))
    candidate = layer()
    setattr(candidate, field, value)
    with pytest.raises(ValueError, match='FP8 source-owned K'):
        owner.prepare(candidate, config())


@pytest.mark.parametrize('tp,dp', [(2, 1), (4, 1), (4, 2), (8, 2)])
def test_replicated_c4_packed_tp_is_independent_of_batch_sharding(monkeypatch, tp, dp):
    candidate = config()
    candidate.parallel_config.tensor_parallel_size = tp
    candidate.parallel_config.data_parallel_size = dp
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    assert owner.matches(candidate)
    assert owner.prefill_provider_path(candidate) is None
    candidate.cache_config.cache_dtype = 'fp8_e4m3'
    assert not owner.matches(candidate)
    candidate.cache_config.cache_dtype = 'fp8_ds_mla'
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '0')
    assert not owner.matches(candidate)


@pytest.mark.parametrize('field,value', [
    ('tensor_parallel_size', 1), ('data_parallel_size', 0), ('enable_expert_parallel', False),
    ('prefill_context_parallel_size', 2), ('decode_context_parallel_size', 2),
])
def test_unsupported_parallelism_is_not_silently_admitted(monkeypatch, field, value):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: NS(detected=True, architecture='gfx938'))
    candidate = config()
    setattr(candidate.parallel_config, field, value)
    with pytest.raises(ValueError, match='supported TP layout'):
        owner.prepare(layer(), candidate)


@pytest.mark.parametrize('provider', ['', 'hcu_adapter.kernels.vllm_prefill_mqa_lightop.fp8_mqa_logits'])
def test_forward_preserves_native_cache_output_and_original_limits(monkeypatch, provider):
    calls = []
    candidate = layer()
    candidate._hcu_prefill_logits_provider = provider
    query = torch.zeros((2, 64, 128), dtype=torch.float8_e4m3fn)
    weights = torch.ones((2, 64))
    hidden = torch.empty((2, 4096))
    operator = 'rocm_aiter_sparse_attn_indexer' if provider else 'hcu_dsv4_c4_tp_sparse_indexer'
    monkeypatch.setattr(torch.ops.vllm, operator,
        lambda *args, **kwargs: calls.append((args, kwargs)) or candidate.topk_indices_buffer,
        raising=False)
    result = owner.forward(candidate, hidden, query, None, weights)
    assert result is candidate.topk_indices_buffer
    arguments, keywords = calls[0]
    assert arguments[0] is hidden and arguments[2] is candidate.k_cache.kv_cache
    assert arguments[3] is query and arguments[4] is None and arguments[5] is weights
    assert arguments[10:12] == (1048576, 16384)
    assert arguments[12] is candidate.topk_indices_buffer
    expected = dict(skip_k_cache_insert=True, compress_ratio=4)
    if provider:
        expected['prefill_logits_provider'] = provider
    assert keywords == expected


def test_native_prefill_refuses_unknown_core_schema(monkeypatch):
    from hcu_adapter.bridges import vllm
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as official

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: NS(detected=True, architecture='gfx938'))
    monkeypatch.setattr(official, 'rocm_aiter_sparse_attn_indexer', lambda *args: None)
    with pytest.raises(RuntimeError, match='Core sparse indexer ABI changed'):
        owner.prepare(layer(), config())


def test_unexpected_second_k_write_is_refused_before_dispatch():
    with pytest.raises(ValueError, match='source-owned K'):
        owner.forward(layer(), torch.empty((2, 4096)),
            torch.zeros((2, 64, 128), dtype=torch.float8_e4m3fn),
            torch.empty(1), torch.ones((2, 64)))


def test_existing_core_operator_is_not_replaced(monkeypatch):
    existing = object()
    monkeypatch.setattr(torch.ops.vllm, 'rocm_aiter_sparse_attn_indexer', existing,
                        raising=False)
    owner.ensure_native_operator()
    assert torch.ops.vllm.rocm_aiter_sparse_attn_indexer is existing


def test_glm_and_c4_accept_the_same_core(monkeypatch):
    from hcu_adapter.features.dsa import deepseek_v4_dp_indexer as private, glm_sparse_indexer
    from vllm.utils import torch_utils
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as official

    original = official.rocm_aiter_sparse_attn_indexer
    original_profile = official._USE_FUSED_PAGED_MQA_LOGITS
    registrations = []
    scorers = {}
    bind_native = glm_sparse_indexer.bind_native

    def capture_native(source, overrides):
        scorers.update(overrides)
        return bind_native(source, overrides)

    monkeypatch.setattr(glm_sparse_indexer, 'bind_native', capture_native)
    monkeypatch.setattr(glm_sparse_indexer, '_registered', None)
    monkeypatch.setattr(torch_utils, 'direct_register_custom_op',
                        lambda *args, **kwargs: registrations.append((args, kwargs)))
    monkeypatch.setattr(owner, 'ensure_native_operator', lambda: None)
    for name in ('top_k_per_row_prefill', 'top_k_per_row_decode'):
        monkeypatch.setattr(torch.ops._C, name, lambda *args: None, raising=False)
    monkeypatch.setattr(private, '_registered_impl', {})
    monkeypatch.delattr(torch.ops.vllm, private._TP_OPERATOR, raising=False)
    candidate = layer()
    owner.prepare(candidate, config())
    expected = [] if candidate._hcu_prefill_logits_provider else [private._TP_OPERATOR]
    assert [kwargs['op_name'] for _, kwargs in registrations] == expected
    assert callable(glm_sparse_indexer._register('CUDA'))
    assert len(registrations) == len(expected) + 1
    assert registrations[-1][0][0] == glm_sparse_indexer.OP_NAME
    assert official.rocm_aiter_sparse_attn_indexer is original
    assert official._USE_FUSED_PAGED_MQA_LOGITS is original_profile
    assert scorers["_USE_FUSED_PAGED_MQA_LOGITS"] is True
    monkeypatch.setattr(official, 'fp8_mqa_logits_torch', lambda *args: 'glm-prefill')
    query = NS(shape=(2, 32, 128))
    keys = NS(shape=(2, 128))
    assert scorers['rocm_fp8_mqa_logits'](
        query, (keys, None), None, None, None, provider_path='') == 'glm-prefill'
    with pytest.raises(RuntimeError, match='cannot use a C4 prefill provider'):
        scorers['rocm_fp8_mqa_logits'](
            query, (keys, None), None, None, None, provider_path='foreign.provider')


def test_bridge_registers_against_the_real_core_without_device_execution():
    import os
    import subprocess
    import sys

    script = '''
from unittest.mock import patch
from hcu_adapter.bridges import vllm as host, vllm_sparse_indexer as bridge
with patch.object(host, 'detect_hcu', return_value=host.HcuDetection(True, 'gfx936', 'CPU ABI probe')):
    assert bridge.install()
    bridge.require_healthy()
'''
    environment = dict(os.environ, HCU_ADAPTER_HOST='none',
                       HCU_VLLM_SPARSE_INDEXER_IMPL='native', HCU_DISABLE_OPS='',
                       HIP_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
    result = subprocess.run([sys.executable, '-c', script], env=environment,
                            text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('architecture', ['gfx936', 'gfx938', 'gfx950'])
def test_prefill_scorer_is_separately_admitted_on_gfx938(monkeypatch, architecture):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: NS(
        detected=True, architecture=architecture))
    selected = owner.prefill_provider_path(config())
    expected = 'hcu_adapter.kernels.vllm_prefill_mqa_lightop.fp8_mqa_logits'
    assert selected == (expected if architecture == 'gfx938' else None)


@pytest.mark.parametrize('field,value', [
    ('tensor_parallel_size', 4), ('enable_expert_parallel', False),
    ('prefill_context_parallel_size', 2), ('decode_context_parallel_size', 2),
])
def test_prefill_scorer_refuses_other_parallel_contracts(monkeypatch, field, value):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: NS(
        detected=True, architecture='gfx938'))
    settings = config()
    setattr(settings.parallel_config, field, value)
    assert owner.prefill_provider_path(settings) is None


def test_prefill_scorer_respects_model_kv_and_kill_switch(monkeypatch):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: NS(
        detected=True, architecture='gfx938'))
    settings = config()
    settings.model_config.hf_config.model_type = 'deepseek_v3'
    assert owner.prefill_provider_path(settings) is None
    settings = config()
    settings.cache_config.cache_dtype = 'bfloat16'
    assert owner.prefill_provider_path(settings) is None
    monkeypatch.setattr(owner, 'op_disabled', lambda name: name == 'vllm_sparse_indexer')
    assert owner.prefill_provider_path(config()) is None


def test_prefill_scorer_does_not_require_a_model_context():
    assert owner.prefill_provider_path(None) is None


def test_missing_core_operator_uses_unchanged_core_implementation(monkeypatch):
    from vllm.platforms import current_platform
    from vllm.utils import torch_utils
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as official

    monkeypatch.delattr(torch.ops.vllm, 'rocm_aiter_sparse_attn_indexer', raising=False)
    calls = []
    monkeypatch.setattr(torch_utils, 'direct_register_custom_op',
                        lambda **kwargs: calls.append(kwargs))
    owner.ensure_native_operator()
    assert calls == [dict(
        op_name='rocm_aiter_sparse_attn_indexer',
        op_func=official.rocm_aiter_sparse_attn_indexer,
        mutates_args=['topk_indices_buffer', 'candidate_blocks'],
        fake_impl=official.rocm_aiter_sparse_attn_indexer_fake,
        dispatch_key=current_platform.dispatch_key,
    )]


@pytest.mark.parametrize("tp,dp,ep,hidden,topk,dtype", [
    (4, 4, True, 4096, 512, "fp8_e4m3"),
    (4, 4, True, 4096, 512, "fp8_ds_mla"),
    (16, 1, False, 7168, 1024, "fp8_ds_mla"),
])
def test_dual_node_c4_routes(tp, dp, ep, hidden, topk, dtype, monkeypatch):
    from hcu_adapter.bridges import vllm
    monkeypatch.setattr(vllm, "detect_hcu", lambda: NS(detected=True, architecture="gfx936"))
    cfg = config()
    cfg.model_config.hf_config.hidden_size = hidden
    cfg.model_config.hf_config.index_topk = topk
    cfg.cache_config.cache_dtype = dtype
    cfg.parallel_config.tensor_parallel_size = tp
    cfg.parallel_config.data_parallel_size = dp
    cfg.parallel_config.enable_expert_parallel = ep
    assert owner.matches(cfg)
    cfg.parallel_config.enable_expert_parallel = not ep
    assert not owner.matches(cfg)
