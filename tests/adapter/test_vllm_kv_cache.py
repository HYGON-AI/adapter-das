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


def _sampling_worker():
    return SimpleNamespace(
        cache_config=SimpleNamespace(enable_extensible_kv_cache=True, kv_cache_memory_bytes=None),
        vllm_config=SimpleNamespace(num_scheduled_spec_tokens=3),
        peak_activation_memory=4 << 30,
        model_runner=SimpleNamespace(
            is_last_pp_rank=True, is_pooling_model=False, vocab_size=248320,
            max_num_reqs=256, max_num_tokens=2048,
        ),
    )


@pytest.mark.parametrize("triton,supported,limit", [
    (True, True, 0), (True, False, 1081), (False, False, 1081),
])
def test_sort_budget_follows_core_dispatch(monkeypatch, triton, supported, limit):
    from hcu_adapter.bridges import vllm_sampling as sampling

    calls = []

    def supported_vocab(vocab):
        calls.append(("triton", vocab))
        return supported

    def chunk_rows(vocab):
        calls.append(("chunk", vocab))
        return 1081

    sampler = SimpleNamespace(HAS_TRITON=triton)
    if triton:
        sampler.topk_topp_triton = SimpleNamespace(is_supported=supported_vocab)
    monkeypatch.setitem(sys.modules, "vllm.v1.sample.ops", SimpleNamespace(topk_topp_sampler=sampler))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.spec_decode.rejection_sampler",
                        SimpleNamespace(get_max_chunk_logits=chunk_rows))
    assert sampling._sort_chunk_limit(248320) == limit
    expected = [("triton", 248320)] if triton else []
    if limit:
        expected.append(("chunk", 248320))
    assert calls == expected


@pytest.mark.parametrize("custom_ops", ["0", "1"])
def test_sampling_budget_bounds_warmup_without_changing_sampler(monkeypatch, custom_ops):
    from hcu_adapter.bridges import vllm_sampling as sampling

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", custom_ops)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    worker = _sampling_worker()
    runner = worker.model_runner
    monkeypatch.setattr(sampling, "_sort_chunk_limit", lambda vocab: 1081)
    sampling.reserve_sampling_workspace(worker)
    assert worker.peak_activation_memory == 1024 * runner.vocab_size * 40
    assert runner.max_num_reqs == 256 and runner.max_num_tokens == 2048
    assert worker.cache_config.kv_cache_memory_bytes is None
    worker.peak_activation_memory = 0
    runner.max_num_tokens = 512
    sampling.reserve_sampling_workspace(worker)
    assert worker.peak_activation_memory == 512 * runner.vocab_size * 40
    worker.peak_activation_memory = 0
    monkeypatch.setattr(sampling, "_sort_chunk_limit", lambda vocab: 300)
    sampling.reserve_sampling_workspace(worker)
    assert worker.peak_activation_memory == 300 * runner.vocab_size * 40


@pytest.mark.parametrize("custom_ops", ["0", "1"])
@pytest.mark.parametrize("case", ["disabled", "fixed", "legacy", "pooling", "pp",
                                 "no_draft", "triton", "small", "larger_profile"])
def test_sampling_budget_preserves_upstream_paths(monkeypatch, case, custom_ops):
    from hcu_adapter.bridges import vllm_sampling as sampling

    worker = _sampling_worker()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", custom_ops)
    monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_sampling" if case == "disabled" else "")
    if case == "fixed":
        worker.cache_config.kv_cache_memory_bytes = 1 << 30
    if case == "legacy":
        worker.cache_config.enable_extensible_kv_cache = False
    if case == "pooling":
        worker.model_runner.is_pooling_model = True
    if case == "pp":
        worker.model_runner.is_last_pp_rank = False
    if case == "no_draft":
        worker.vllm_config.num_scheduled_spec_tokens = 0
    if case == "small":
        worker.model_runner.max_num_reqs = 64
    if case == "larger_profile":
        worker.peak_activation_memory = 12 << 30
    old = worker.peak_activation_memory

    def limit(vocab):
        assert case in ("small", "larger_profile", "triton")
        return 0 if case == "triton" else 1081

    monkeypatch.setattr(sampling, "_sort_chunk_limit", limit)
    sampling.reserve_sampling_workspace(worker)
    assert worker.peak_activation_memory == old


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


@pytest.mark.parametrize("master", ["0", "1"])
@pytest.mark.parametrize("arch,conf,live,enabled,should_set", [
    *((arch, *case) for arch in ("gfx928", "gfx936", "gfx938") for case in (
        ("", False, True, True),
        ("max_split_size_mb:256", False, True, True),
        ("expandable_segments:True", False, True, False),
        ("expandable_segments:False", False, True, False),
        ("", True, True, False),
        ("", None, True, False),
        ("", False, False, False),
    )),
    ("gfx92a", "", False, True, False),
    ("gfx946", "", False, True, False),
    ("unknown", "", False, True, False),
])
def test_extensible_allocator_guard(monkeypatch, arch, conf, live, enabled, master, should_set):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    keys = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    if conf:
        monkeypatch.setenv(keys[-1], conf)
    else:
        # Track the fallback key for teardown even when it started absent.
        monkeypatch.setenv(keys[0], "")
        monkeypatch.delenv(keys[0])
    allocator = SimpleNamespace(
        ALLOC_CONF_ENV_VARS=keys, EXPANDABLE_SEGMENTS="expandable_segments",
        alloc_conf_from_env=lambda: next((os.environ[k] for k in keys if os.environ.get(k)), ""),
        expandable_segments_enabled=lambda: live,
        with_conf_flag=lambda cfg, key, enabled: f"{cfg},{key}:{enabled}".lstrip(","),
    )
    monkeypatch.setitem(sys.modules, "vllm.device_allocator", SimpleNamespace(alloc_conf=allocator))
    props = SimpleNamespace(gcnArchName=arch + ":sramecc+")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(get_device_properties=lambda device: props)))
    worker = SimpleNamespace(
        cache_config=SimpleNamespace(enable_extensible_kv_cache=enabled), device=0)
    registry.configure_extensible_allocator(worker)
    registry.configure_extensible_allocator(worker)
    target = keys[-1] if conf else keys[0]
    expected = ",".join(filter(None, [conf, "expandable_segments:False" if should_set else ""]))
    assert os.environ.get(target, "") == expected
    assert all(key not in os.environ for key in keys if key != target)


@pytest.mark.parametrize("arch,enabled,master,util,size,free,requested,apply", [
    ("gfx938", True, "1", None, None, 100, 100, True),
    ("gfx938", True, "1", None, None, 100, 90, False),
    ("gfx938", True, "1", None, None, 0, 100, False),
    ("gfx938", True, "1", None, None, 101, 100, False),
    ("gfx938", True, "0", None, None, 80, 100, False),
    ("gfx936", True, "1", None, None, 80, 100, False),
    ("gfx938", False, "1", None, None, 80, 100, False),
    ("gfx938", True, "1", 0.85, None, 80, 100, False),
    ("gfx938", True, "1", 0.98, None, 80, 100, False),
    ("gfx938", True, "1", None, 8192, 80, 100, False),
])
def test_auto_headroom(monkeypatch, arch, enabled, master, util, size, free, requested, apply):
    from hcu_adapter.bridges import vllm as bridge

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setattr(bridge, "detect_hcu", lambda: SimpleNamespace(architecture=arch))
    cache = SimpleNamespace(enable_extensible_kv_cache=enabled, gpu_memory_utilization=util,
                            kv_cache_memory_bytes=size)
    worker = SimpleNamespace(
        cache_config=cache, init_snapshot=SimpleNamespace(total_memory=100),
        init_free_memory=free, _external_weight_charges=SimpleNamespace(current_bytes=0),
        _resolve_requested_memory=lambda: 95, requested_memory=requested,
    )
    registry.configure_vmm_budget(worker)
    registry.configure_vmm_budget(worker)
    assert cache.gpu_memory_utilization == (0.95 if apply else util)
    assert worker.requested_memory == (95 if apply else requested)
    assert getattr(worker, "_hcu_vmm_utilization", None) == (0.95 if apply else None)


@pytest.mark.parametrize("tp,ep,layers", [
    (1, False, ["linear_attention", "indexed_attention"]),
    (2, True, ["linear_attention", "full_attention"]),
    (2, False, ["full_attention"]),
    (4, True, None),
])
@pytest.mark.parametrize("total,free,external", [(96, 89, 0), (96, 69, 20), (96, 40, 43), (144, 120, 8)])
def test_vmm_reserves_physical_memory_after_communication(monkeypatch, tp, ep, layers, total, free, external):
    import math
    from hcu_adapter.bridges import vllm as bridge

    gib = 1 << 30
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setattr(bridge, "detect_hcu", lambda: SimpleNamespace(architecture="gfx938"))
    cache = SimpleNamespace(enable_extensible_kv_cache=True, gpu_memory_utilization=None,
                            kv_cache_memory_bytes=None)
    worker = SimpleNamespace(
        cache_config=cache, init_snapshot=SimpleNamespace(total_memory=total * gib),
        init_free_memory=free * gib, _external_weight_charges=SimpleNamespace(current_bytes=external * gib),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp, enable_expert_parallel=ep),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(layer_types=layers)),
        _resolve_requested_memory=lambda: math.ceil(total * gib * cache.gpu_memory_utilization) - external * gib,
        requested_memory=(total - external) * gib,
    )
    registry.configure_vmm_budget(worker)
    assert abs(worker.requested_memory - free * gib * 0.95) <= 1
    assert cache.gpu_memory_utilization <= 0.95


@pytest.mark.parametrize("request_value", [None, False, True])
def test_vmm_intent_survives_core_resolution(request_value):
    from hcu_adapter.bridges import vllm as bridge

    cache = SimpleNamespace(enable_extensible_kv_cache=request_value,
                            _extensible_kv_cache_resolved=False)
    cfg = SimpleNamespace(cache_config=cache, parallel_config=SimpleNamespace())
    bridge._configure_036_defaults(cfg)
    assert cache.enable_extensible_kv_cache is request_value
    cache.enable_extensible_kv_cache = request_value is not False
    cache._extensible_kv_cache_resolved = True
    bridge._configure_036_defaults(cfg)
    assert cfg._hcu_auto_extensible_kv is (request_value is None)


@pytest.fixture
def va_probe(monkeypatch):
    from unittest.mock import Mock

    driver = SimpleNamespace(granularity=Mock(return_value=4096),
                             reserve=Mock(return_value=0xA000), free_reserved=Mock())
    reduce = Mock(side_effect=lambda group, value, op: value)
    monkeypatch.setitem(sys.modules, "vllm.utils.vmm_driver",
                        SimpleNamespace(get_vmm_driver=lambda: driver))
    monkeypatch.setitem(sys.modules, "vllm.distributed",
                        SimpleNamespace(get_world_group=lambda: SimpleNamespace(cpu_group="world")))
    monkeypatch.setitem(sys.modules, "vllm.distributed.utils",
                        SimpleNamespace(all_reduce_int=reduce))
    monkeypatch.setitem(sys.modules, "torch.distributed",
                        SimpleNamespace(ReduceOp=SimpleNamespace(MAX="MAX")))
    worker = SimpleNamespace(
        device=SimpleNamespace(index=3), requested_memory=(7 << 30) + 1,
        model_runner=SimpleNamespace(model_memory_usage=2 << 30),
        vllm_config=SimpleNamespace(_hcu_auto_extensible_kv=True),
    )
    return worker, driver, reduce


def test_vmm_probes_aligned_remaining_budget_without_committing(va_probe):
    worker, driver, reduce = va_probe
    assert registry.vmm_reservation_reason(worker) is None
    size = (5 << 30) + 4096
    driver.granularity.assert_called_once_with(3)
    driver.reserve.assert_called_once_with(size)
    driver.free_reserved.assert_called_once_with(0xA000, size)
    reduce.assert_called_once_with("world", 0, "MAX")


def test_vmm_reservation_unavailable_does_not_disable_only_one_worker(va_probe):
    worker, driver, reduce = va_probe
    driver.reserve.side_effect = RuntimeError("GPU driver error 2: out of memory")
    assert str((5 << 30) + 4096) in registry.vmm_reservation_reason(worker)
    driver.free_reserved.assert_not_called()
    reduce.assert_called_once_with("world", 1, "MAX")
    driver.reserve.side_effect = None
    reduce.side_effect = None
    reduce.return_value = 1
    assert "another rank" in registry.vmm_reservation_reason(worker)
    driver.free_reserved.assert_called_once()


@pytest.mark.parametrize("operation", ["granularity", "reserve", "free_reserved"])
def test_vmm_unexpected_driver_and_release_errors_are_fatal(va_probe, operation):
    worker, driver, reduce = va_probe
    code = 201 if operation == "reserve" else 2
    getattr(driver, operation).side_effect = RuntimeError(f"GPU driver error {code}: failed")
    with pytest.raises(RuntimeError, match=f"GPU driver error {code}: failed"):
        registry.vmm_reservation_reason(worker)
    reduce.assert_called_once_with("world", 3, "MAX")


def test_vmm_explicit_opt_in_and_no_budget_still_vote_without_probing(va_probe):
    worker, driver, reduce = va_probe
    worker.vllm_config._hcu_auto_extensible_kv = False
    assert registry.vmm_reservation_reason(worker) is None
    reduce.assert_called_once_with("world", 2, "MAX")
    reduce.reset_mock()
    worker.vllm_config._hcu_auto_extensible_kv = True
    worker.requested_memory = worker.model_runner.model_memory_usage
    assert registry.vmm_reservation_reason(worker) is None
    reduce.assert_called_once_with("world", 0, "MAX")
    driver.reserve.assert_not_called()


def test_vmm_explicit_peer_prevents_overriding_its_request(va_probe):
    worker, driver, reduce = va_probe
    driver.reserve.side_effect = RuntimeError("GPU driver error 2: out of memory")
    reduce.side_effect = None
    reduce.return_value = 2
    assert registry.vmm_reservation_reason(worker) is None
    reduce.assert_called_once_with("world", 1, "MAX")


def test_vmm_peer_cleanup_failure_is_not_a_static_fallback(va_probe):
    worker, driver, reduce = va_probe
    reduce.side_effect = None
    reduce.return_value = 3
    with pytest.raises(RuntimeError, match="another rank"):
        registry.vmm_reservation_reason(worker)
    driver.free_reserved.assert_called_once()
