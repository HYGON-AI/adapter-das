# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Early cache alias resolution; no GPU, provider execution or model load."""
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from hcu_adapter.bridges import vllm_sparse_flashmla as bridge


@pytest.mark.parametrize("dtype", ["auto", "bfloat16", "fp8_ds_mla"])
def test_sparse_default_uses_published_core_capabilities(monkeypatch, dtype):
    from unittest.mock import Mock

    fields = dict(kv_cache_dtype=dtype, use_dcp=False, head_size=576, block_size=64)
    selector = NS(**fields, _asdict=lambda: fields)
    platform = NS(get_device_capability=lambda: "device")
    check = Mock(return_value=[])
    published = NS(backend=NS(validate_configuration=check), enum=object())
    monkeypatch.setattr(bridge, "_publication", published)
    monkeypatch.setattr(bridge, "require_healthy", lambda: None)
    monkeypatch.setattr(bridge, "op_disabled", lambda _: False)
    monkeypatch.setattr(bridge.hcu_env, "vllm_custom_ops_allowed", lambda: True)
    assert bridge.sparse_default(selector, platform) is published.enum
    check.assert_called_once_with(device_capability="device", **fields)
    check.return_value = ["unsupported combination"]
    assert bridge.sparse_default(selector, platform) is None
    check.reset_mock()
    assert bridge.sparse_default(NS(use_dcp=True), platform) is None
    assert bridge.sparse_default(NS(kv_cache_dtype="fp8_e5m2"), platform) is None
    monkeypatch.setattr(bridge, "op_disabled", lambda _: True)
    assert bridge.sparse_default(selector, platform) is None
    monkeypatch.setattr(bridge, "op_disabled", lambda _: False)
    monkeypatch.setattr(bridge.hcu_env, "vllm_custom_ops_allowed", lambda: False)
    assert bridge.sparse_default(selector, platform) is None
    monkeypatch.setattr(bridge, "_publication", None)
    assert bridge.sparse_default(selector, platform) is None
    check.assert_not_called()


def config(backend='FLASHMLA_SPARSE', dtype='fp8_e4m3'):
    return NS(attention_config=NS(backend=NS(name=backend)),
              cache_config=NS(cache_dtype=dtype))


@pytest.mark.parametrize('dtype', ['fp8', 'fp8_e4m3'])
def test_alias_uses_core_rule_before_sparse_backend_validation(monkeypatch, dtype):
    calls = []
    backend = object()
    monkeypatch.setattr(bridge, 'require_available', lambda: calls.append('healthy'))
    registry = NS(AttentionBackendEnum=NS(FLASHMLA_SPARSE=NS(get_class=lambda: backend)))
    monkeypatch.setattr(bridge, '_backend_registry', lambda: registry)
    module = ModuleType('vllm.model_executor.layers.attention.mla_attention')
    def canonicalize(owner, requested):
        calls.append((owner, requested))
        return 'fp8_ds_mla'
    module._canonicalize_sparse_mla_kv_cache_dtype = canonicalize
    monkeypatch.setitem(sys.modules, module.__name__, module)
    cfg = config(dtype=dtype)
    bridge.configure_cache_dtype(cfg)
    assert cfg.cache_config.cache_dtype == 'fp8_ds_mla'
    assert calls == ['healthy', (backend, dtype)]
    bridge.configure_cache_dtype(cfg)
    assert calls == ['healthy', (backend, dtype)]


@pytest.mark.parametrize('backend', [None, 'ROCM_AITER_MLA', 'FLASHINFER_MLA_SPARSE_SM120'])
def test_other_backend_keeps_requested_dtype(monkeypatch, backend):
    monkeypatch.setattr(bridge, 'require_available', lambda: pytest.fail('unselected provider'))
    cfg = config(backend=backend)
    bridge.configure_cache_dtype(cfg)
    assert cfg.cache_config.cache_dtype == 'fp8_e4m3'


@pytest.mark.parametrize('dtype', ['auto', 'bfloat16', 'fp8_ds_mla', 'nvfp4_ds_mla'])
def test_other_dtype_keeps_its_contract(monkeypatch, dtype):
    monkeypatch.setattr(bridge, 'require_available', lambda: pytest.fail('unchanged dtype'))
    cfg = config(dtype=dtype)
    bridge.configure_cache_dtype(cfg)
    assert cfg.cache_config.cache_dtype == dtype


def test_unavailable_owner_cannot_publish_packed_cache_dtype(monkeypatch):
    def unavailable():
        raise RuntimeError('provider unavailable')
    monkeypatch.setattr(bridge, 'require_available', unavailable)
    cfg = config()
    with pytest.raises(RuntimeError, match='provider unavailable'):
        bridge.configure_cache_dtype(cfg)
    assert cfg.cache_config.cache_dtype == 'fp8_e4m3'


def test_partial_config_does_not_import_core(monkeypatch):
    monkeypatch.setattr(bridge, 'require_available', lambda: pytest.fail('partial config'))
    bridge.configure_cache_dtype(NS())
    bridge.configure_cache_dtype(NS(attention_config=NS(backend=None)))


def test_explicit_sparse_e5m2_refuses_instead_of_changing_precision(monkeypatch):
    monkeypatch.setattr(bridge, 'require_available', lambda: pytest.fail('provider probed'))
    cfg = config(dtype='fp8_e5m2')
    with pytest.raises(ValueError, match='FLASHMLA_SPARSE.*fp8_e5m2'):
        bridge.configure_cache_dtype(cfg)
    assert cfg.cache_config.cache_dtype == 'fp8_e5m2'


def test_ordinary_mla_preserves_explicit_e5m2(monkeypatch):
    monkeypatch.setattr(bridge, 'require_available', lambda: pytest.fail('provider probed'))
    cfg = config(backend='FLASHMLA', dtype='fp8_e5m2')
    bridge.configure_cache_dtype(cfg)
    assert cfg.cache_config.cache_dtype == 'fp8_e5m2'


@pytest.mark.parametrize("arch", ["gfx928", "gfx92a", "gfx936", "gfx938", "gfx946"])
@pytest.mark.parametrize("version", ["0.33.0", "0.36.0"])
@pytest.mark.parametrize("enabled", [True, False])
def test_boltops_sparse_scope_and_missing_package(monkeypatch, arch, version, enabled):
    from hcu_adapter.bridges import vllm as host

    calls = []

    def missing(name):
        calls.append(name)
        raise ImportError(name)

    monkeypatch.setattr(bridge, "_publication", None)
    monkeypatch.setattr(bridge, "op_disabled", lambda _: False)
    monkeypatch.setattr(bridge, "import_module", missing)
    monkeypatch.setattr(bridge.hcu_env, "vllm_custom_ops_allowed", lambda: enabled)
    monkeypatch.setattr(host, "detect_hcu", lambda: NS(detected=True, architecture=arch))
    monkeypatch.setattr(host, "_installed_vllm_version", lambda: version)
    assert not bridge.install()
    if not enabled and arch == "gfx928" and version == "0.36.0":
        assert calls == ["boltops.mla"]
    elif enabled and arch in ("gfx936", "gfx938"):
        assert calls == ["flash_mla.flash_mla_interface"]
    else:
        assert not calls
    monkeypatch.setattr(bridge, "op_disabled", lambda _: True)
    calls.clear()
    assert not bridge.install() and not calls


@pytest.mark.parametrize("dtype", ["fp8", "fp8_e4m3", "fp8_e5m2", "fp8_ds_mla", "nvfp4_ds_mla"])
def test_boltops_never_reinterprets_packed_kv(monkeypatch, dtype):
    monkeypatch.setattr(bridge, "_publication", NS(boltops=True))
    cfg = config(dtype=dtype)
    with pytest.raises(ValueError, match="BF16 KV"):
        bridge.configure_cache_dtype(cfg)
    assert cfg.cache_config.cache_dtype == dtype


def test_boltops_sparse_abi(monkeypatch):
    def sparse(q, kv, indices, softmax_scale, d_v=512, attn_sink=None, topk_length=None, config=None):
        pass

    vendor = NS(flash_mla_sparse_fwd=sparse)
    monkeypatch.setattr(bridge, "import_module", lambda _: vendor)
    assert bridge._boltops_provider() is vendor
    vendor.flash_mla_sparse_fwd = lambda q, kv, indices, scale: None
    with pytest.raises(ValueError, match="BoltOps"):
        bridge._boltops_provider()
