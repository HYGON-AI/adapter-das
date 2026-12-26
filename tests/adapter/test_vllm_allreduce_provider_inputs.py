# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Execute installed provider getter source, without importing/booting AITER.

Only the two real getter definitions and the real SMALL_MESSAGE RHS execute.
This proves Python input consumption, not a constructor/native/GPU execution.
"""
import ast
from importlib import metadata
import os
from pathlib import Path

import pytest

from test_vllm_allreduce import isolated, provider, enable, compat, envs, adapter_registry

INPUTS = [('AITER_AR_MAX_SIZE_MB', '96', 96 * 1024**2),
          ('AITER_AR_TRANSPORT', 'fabric', 'fabric'),
          ('AITER_AR_SMALL_MESSAGE', 'll', 'll')]


@pytest.fixture
def provider_read():
    path = Path(metadata.distribution('aiter').locate_file(
        'aiter/dist/device_communicators/custom_all_reduce.py'))
    tree = ast.parse(path.read_text(), filename=str(path))
    names = {'_requested_ar_max_size', '_requested_ar_transport'}
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in definitions} == names
    namespace = {'os': os, '_DEFAULT_AR_MAX_SIZE_MB': 64}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)
    small = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == 'requested_small_ar' for target in node.targets)]
    assert len(small) == 1
    expression = compile(ast.Expression(body=small[0]), str(path), 'eval')
    return lambda name: (namespace['_requested_ar_max_size']() if name == INPUTS[0][0]
                         else namespace['_requested_ar_transport']() if name == INPUTS[1][0]
                         else eval(expression, {'os': os}))


def configured(monkeypatch, tmp_path, name, value):
    from hcu_adapter.infra import hcu_config
    # Current catalog exposes enable, not these provider controls. A test-only
    # compound catalog row exercises real HCU_CONFIG parsing/resolution without
    # adding a production configuration surface or monkeypatching resolve.
    spec = dict(hcu_config.BACKEND_CATALOG['vllm_allreduce'])
    spec['vars'] = {'official-aiter': {'HCU_AITER_AR': '1', name: value}}
    monkeypatch.setitem(hcu_config.BACKEND_CATALOG, 'vllm_allreduce', spec)
    path = tmp_path / 'provider-input.json'
    path.write_text('{"version":1,"ops":{"vllm_allreduce":"official-aiter"}}')
    monkeypatch.setenv('HCU_CONFIG', str(path))
    monkeypatch.setattr(hcu_config, '_STATE', dict(loaded=False, path=None, ops={}, overrides={}, hosts={}))


@pytest.mark.parametrize('name,value,expected', INPUTS)
def test_config_only_provider_input_refused_before_mutation(monkeypatch, tmp_path, provider, provider_read, name, value, expected):
    from hcu_adapter.infra import hcu_env
    enable(monkeypatch)
    configured(monkeypatch, tmp_path, name, value)
    assert hcu_env.resolve(name, host='vllm') == (value, 'config')
    assert provider_read(name) != expected  # Actual installed provider source ignores config.
    before = dict(envs.environment_variables)
    with pytest.raises(compat.AllReduceCompatibilityError, match='provider environment'):
        compat.install()
    assert compat._installed is None and compat._commit_failure is None
    assert dict(envs.environment_variables) == before and adapter_registry.records() == {}
    assert provider[0] == []


@pytest.mark.parametrize('name,value,expected', INPUTS)
def test_explicit_environment_wins_config_and_reaches_provider_getter(monkeypatch, tmp_path, provider, provider_read, name, value, expected):
    from hcu_adapter.features.aiter import allreduce
    from hcu_adapter.infra import hcu_env
    enable(monkeypatch)
    configured(monkeypatch, tmp_path, name, '128' if name == INPUTS[0][0] else 'auto')
    monkeypatch.setenv(name, value)
    assert hcu_env.resolve(name, host='vllm') == (value, 'explicit')
    assert provider_read(name) == expected
    policy = allreduce.requested_policy()
    field = {'AITER_AR_MAX_SIZE_MB': 'admission_bytes', 'AITER_AR_TRANSPORT': 'transport', 'AITER_AR_SMALL_MESSAGE': 'small_message'}[name]
    assert getattr(policy, field) == expected
    if name == 'AITER_AR_TRANSPORT':
        provider[1]['fabric'] = True
    compat.install()


@pytest.mark.parametrize('name,value,expected', INPUTS)
def test_empty_provider_environment_refused_before_mutation(monkeypatch, provider, name, value, expected):
    enable(monkeypatch)
    monkeypatch.setenv(name, '')  # resolve treats empty as unset; provider does not.
    with pytest.raises(compat.AllReduceCompatibilityError, match='provider environment'):
        compat.install()
    assert compat._installed is None and compat._commit_failure is None


@pytest.mark.parametrize('explicit,expected', [(None, 8), ('4', 4), ('64', 64), ('96', 96)])
def test_vllm_ordinary_limit_reaches_provider_at_construction(
        monkeypatch, provider, provider_read, explicit, expected):
    from vllm.distributed.device_communicators.aiter_custom_all_reduce import AiterCustomAllreduce
    from hcu_adapter.features.aiter import allreduce
    from hcu_adapter.infra import hcu_env

    name = 'AITER_AR_MAX_SIZE_MB'
    enable(monkeypatch)
    if explicit is not None:
        monkeypatch.setenv(name, explicit)
    base = provider[2].CustomAllreduce

    class ReadAtInit(base):
        def __init__(self, *args, **kwargs):
            self.admission = provider_read(name)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(provider[2], 'CustomAllreduce', ReadAtInit)
    assert hcu_env.resolve(name, host='vllm') == (str(expected), 'explicit' if explicit else 'default')
    assert allreduce.requested_policy().admission_bytes == expected * 1024**2
    assert compat.install().selected
    factor = compat.effective_compile_factor()
    assert os.getenv(name) == explicit
    assert provider_read(name) == int(explicit or '64') * 1024**2
    ar = AiterCustomAllreduce('group', 'cuda:0')
    assert ar.aiter_ca.admission == expected * 1024**2
    assert ar.aiter_ca.max_size == max(128, 2 * expected) * 1024**2
    assert ar.effective_max_size() == 64 * 1024**2
    assert compat.effective_compile_factor() == factor


def test_unselected_leaves_provider_default_untouched(monkeypatch, provider, provider_read):
    monkeypatch.setenv('HCU_AITER_AR', '0')
    assert not compat.install().selected
    assert 'AITER_AR_MAX_SIZE_MB' not in os.environ
    assert provider_read('AITER_AR_MAX_SIZE_MB') == 64 * 1024**2


def test_other_provider_defaults_match_policy_without_importing_provider(provider_read):
    from hcu_adapter.features.aiter import allreduce
    assert provider_read('AITER_AR_TRANSPORT') == allreduce.Policy(True).transport
    assert provider_read('AITER_AR_SMALL_MESSAGE') == allreduce.Policy(True).small_message


@pytest.mark.parametrize('name,value,expected', [
    ('AITER_AR_MAX_SIZE_MB', '8', 8 * 1024**2),
    ('AITER_AR_TRANSPORT', 'ipc', 'ipc'),
    ('AITER_AR_SMALL_MESSAGE', 'off', 'off'),
])
def test_config_matching_provider_default_is_safe(monkeypatch, tmp_path, provider, provider_read, name, value, expected):
    enable(monkeypatch)
    configured(monkeypatch, tmp_path, name, value)
    assert compat.install().selected
    from vllm.distributed.device_communicators.aiter_custom_all_reduce import AiterCustomAllreduce
    AiterCustomAllreduce('group', 'cuda:0')
    assert provider_read(name) == expected


def test_kill_ignores_unconsumable_provider_config(monkeypatch, tmp_path, provider):
    enable(monkeypatch)
    configured(monkeypatch, tmp_path, 'AITER_AR_TRANSPORT', 'fabric')
    monkeypatch.setenv('HCU_DISABLE_OPS', 'aiter_ar')
    result = compat.install(require_available=True)
    assert result.available and not result.selected and not result.fused_ops_registered
    assert provider[0] == []


def test_late_config_drift_refuses_selection_and_stays_hashed(monkeypatch, tmp_path, provider):
    import json
    enable(monkeypatch)
    compat.install()
    configured(monkeypatch, tmp_path, 'AITER_AR_SMALL_MESSAGE', 'll')
    with pytest.raises(compat.AllReduceCompatibilityError, match='provider environment'):
        compat.state()
    assert 'provider environment' in json.loads(compat.effective_compile_factor())['implementation']['invalid']
    assert envs.compile_factors()[compat.FACTOR] == compat.effective_compile_factor()
