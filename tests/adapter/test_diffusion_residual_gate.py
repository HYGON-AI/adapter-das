# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import functools
import types

import pytest
import torch

from hcu_adapter import diffusion_residual_gate as bridge


def cache_once(fn):
    result_map = {}

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        key = (args, tuple(sorted(kwargs.items())))
        if key not in result_map:
            result_map[key] = fn(*args, **kwargs)
        return result_map[key]

    return wrapper


def make_factory():
    calls = []

    def recorder(*args, **kwargs):
        result = object()
        calls.append((args, kwargs, result))
        return result

    namespace = {'cache_once': cache_once, 'load_jit': recorder}
    exec('''@cache_once
def factory(dtype):
    return load_jit("residual", dtype, extra_cuda_cflags=["-O3"])
''', namespace)
    return namespace['factory'], calls, namespace


def test_factory_retains_alias_and_dtypes_and_rebuilds_warm_fp16():
    factory, calls, namespace = make_factory()
    alias = factory
    bf16 = factory(torch.bfloat16)
    fp16_old = factory(torch.float16)
    fp16_kw_old = factory(dtype=torch.float16)
    count = len(calls)
    assert bridge._install_factory(factory) is alias
    assert factory(torch.bfloat16) is bf16
    fp16_new = alias(torch.float16)
    fp16_kw_new = alias(dtype=torch.float16)
    assert fp16_new is not fp16_old and fp16_kw_new is not fp16_kw_old
    assert len(calls) == count + 2
    assert calls[-1][1]['extra_cuda_cflags'] == ['-O3', '-ffp-contract=off']
    assert alias(torch.float16) is fp16_new
    assert bridge._install_factory(factory) is alias
    assert alias(torch.float16) is fp16_new
    factory(torch.float32)
    assert calls[-1][1]['extra_cuda_cflags'] == ['-O3']
    assert namespace['load_jit'] is factory.__wrapped__.__globals__['load_jit']


def test_factory_rejects_changed_cache_contract():
    with pytest.raises(RuntimeError, match='cache_once layout'):
        bridge._install_factory(lambda dtype: None)


def test_cpu_and_compile_inputs_do_not_enable_cpp(monkeypatch):
    x = torch.ones(1, 17, 64, dtype=torch.bfloat16)
    gate = torch.ones(1, 1, 64, dtype=x.dtype)
    assert not bridge._supported(x, x, gate)
    monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: True)
    assert not bridge._supported(x, x, gate)


def test_no_install_on_non_hip(monkeypatch):
    monkeypatch.setattr(bridge, '_INSTALLED', False)
    monkeypatch.setattr(torch.version, 'hip', None)
    bridge.install()
    assert not bridge._INSTALLED
