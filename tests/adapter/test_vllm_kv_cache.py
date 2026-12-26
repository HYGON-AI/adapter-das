"""Framework-free registry ownership and neutral-path contracts."""
import importlib
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hcu_adapter.bridges import vllm_kv_cache as registry


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(registry, '_provider', None)


def test_empty_registry_preserves_default_and_config_identity():
    config, cache = object(), SimpleNamespace()
    assert registry.select_kv_cache_builder(config, 'native.Builder') == 'native.Builder'
    assert registry.localize_kv_cache_config(config, cache) is cache


def test_owner_registration_is_atomic_and_idempotent():
    pick = lambda config: 'extension.Builder'
    transform = lambda config, cache: cache
    registry.register_kv_cache_layout('extension', pick, transform)
    registry.register_kv_cache_layout('extension', pick, transform)
    registry.require_kv_cache_layout('extension', pick, transform)
    with pytest.raises(RuntimeError):
        registry.register_kv_cache_layout('foreign', pick, transform)
    with pytest.raises(RuntimeError):
        registry.require_kv_cache_layout('extension', pick, lambda config, cache: cache)
    assert registry.select_kv_cache_builder(object(), 'native.Builder') == 'extension.Builder'


def test_inactive_provider_falls_through():
    registry.register_kv_cache_layout('extension', lambda config: None, lambda config, cache: cache)
    assert registry.select_kv_cache_builder(object(), 'native.Builder') == 'native.Builder'


def test_invalid_callback_contracts_are_rejected():
    with pytest.raises(TypeError):
        registry.register_kv_cache_layout('extension', None, lambda config, cache: cache)
    assert registry._provider is None
    registry.register_kv_cache_layout('extension', lambda config: 42, lambda config, cache: None)
    with pytest.raises(TypeError):
        registry.select_kv_cache_builder(object(), 'native.Builder')
    with pytest.raises(TypeError):
        registry.localize_kv_cache_config(object(), SimpleNamespace())


def test_registry_import_and_dispatch_are_framework_free():
    code = '''
import sys
from importlib.abc import MetaPathFinder
class BlockFrameworks(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'vllm', 'sglang'):
            raise AssertionError('framework import: ' + fullname)
sys.meta_path.insert(0, BlockFrameworks())
from hcu_adapter.bridges import vllm_kv_cache as r
cache = object()
r.register_kv_cache_layout('test', lambda cfg: 'plugin.Builder', lambda cfg, c: c)
r.require_kv_cache_layout('test', r._provider[1], r._provider[2])
assert r.select_kv_cache_builder(None, 'default') == 'plugin.Builder'
assert r.localize_kv_cache_config(None, cache) is cache
'''
    env = dict(os.environ, HCU_ADAPTER_HOST='none', VLLM_PLUGINS='__disabled__')
    subprocess.run([sys.executable, '-c', code], env=env, check=True,
                   capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("arch,version,explicit,live,enabled,should_set", [
    ("gfx938", "26.10", "", False, True, True),
    ("gfx938", "26.10", "expandable_segments:True", False, True, False),
    ("gfx938", "26.10", "expandable_segments:False", False, True, False),
    ("gfx936", "26.10", "", False, True, False),
    ("gfx938", "26.11", "", False, True, False),
    ("gfx938", "26.10", "", True, True, False),
    ("gfx938", "26.10", "", None, True, False),
    ("gfx938", "26.10", "", False, False, False),
])
def test_extensible_allocator_guard(monkeypatch, arch, version, explicit, live, enabled, should_set):
    from pathlib import Path

    keys = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    original = explicit or "max_split_size_mb:256"
    monkeypatch.setenv(keys[-1], original)
    allocator = SimpleNamespace(
        ALLOC_CONF_ENV_VARS=keys, EXPANDABLE_SEGMENTS="expandable_segments",
        alloc_conf_from_env=lambda: os.environ[keys[-1]],
        expandable_segments_enabled=lambda: live,
        with_conf_flag=lambda cfg, key, enabled: f"{cfg},{key}:{enabled}",
    )
    monkeypatch.setitem(sys.modules, "vllm.device_allocator", SimpleNamespace(alloc_conf=allocator))
    props = SimpleNamespace(gcnArchName=arch + ":sramecc+")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(get_device_properties=lambda device: props)))
    monkeypatch.setattr(Path, "read_text", lambda self: version)
    worker = SimpleNamespace(
        cache_config=SimpleNamespace(enable_extensible_kv_cache=enabled), device=0)
    registry.configure_extensible_allocator(worker)
    registry.configure_extensible_allocator(worker)
    assert os.environ[keys[-1]] == original + (",expandable_segments:False" if should_set else "")
    assert all(key not in os.environ for key in keys[:-1])


@pytest.mark.parametrize("driver,arch,enabled,util,size,expected", [
    ("6.4.3-V2.1.2", "gfx938", True, None, None, 0.95),
    ("6.4.2-V2.1.0", "gfx938", True, None, None, None),
    ("6.4.3-V2.1.2", "gfx936", True, None, None, None),
    ("6.4.3-V2.1.2", "gfx938", False, None, None, None),
    ("6.4.3-V2.1.2", "gfx938", True, 0.85, None, 0.85),
    ("6.4.3-V2.1.2", "gfx938", True, None, 8192, None),
])
def test_driver_specific_headroom(monkeypatch, driver, arch, enabled, util, size, expected):
    from pathlib import Path
    from hcu_adapter.bridges import vllm as bridge

    cache = SimpleNamespace(enable_extensible_kv_cache=enabled, gpu_memory_utilization=util,
                            kv_cache_memory_bytes=size)
    monkeypatch.setattr(bridge, "detect_hcu", lambda: SimpleNamespace(architecture=arch))
    monkeypatch.setattr(Path, "read_text", lambda _: driver + "\n")
    registry.configure_vmm_budget(cache)
    assert cache.gpu_memory_utilization == expected
