# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace

import pytest

from hcu_adapter.infra import post_import, registry, triton_pdl


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    post_import.reset()
    monkeypatch.setattr(registry, "_RECORDS", {})
    monkeypatch.setattr(registry, "_BOUND", {})
    yield
    post_import.reset()


def _torch(monkeypatch, hip):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(hip=hip)))


def test_hip_fused_qk_pdl_hint_is_disabled_idempotently(monkeypatch):
    name = triton_pdl._FUSED_QK_MODULE
    qk = ModuleType(name)
    qk._ENABLE_PDL = True
    original = qk.fused_qk_rmsnorm_rope_gate = object()
    _torch(monkeypatch, hip="7.2")
    monkeypatch.setitem(sys.modules, name, qk)

    triton_pdl.disable_sglang_qk_pdl()
    triton_pdl.disable_sglang_qk_pdl()

    assert qk._ENABLE_PDL is False
    assert qk.fused_qk_rmsnorm_rope_gate is original
    assert registry.get("sglang_fused_qk_pdl")["target"] == f"{name}:_ENABLE_PDL"


def test_fused_qk_pdl_is_disabled_before_plain_import_returns(monkeypatch, tmp_path):
    name = "_qwen4_pdl_import_probe"
    (tmp_path / f"{name}.py").write_text("_ENABLE_PDL = True\n", encoding="utf-8")
    _torch(monkeypatch, hip="7.2")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(triton_pdl, "_FUSED_QK_MODULE", name)

    triton_pdl.disable_sglang_qk_pdl()
    assert name not in sys.modules

    try:
        import _qwen4_pdl_import_probe

        assert _qwen4_pdl_import_probe._ENABLE_PDL is False
        assert registry.get("sglang_fused_qk_pdl")["target"] == f"{name}:_ENABLE_PDL"
    finally:
        sys.modules.pop(name, None)


def test_cuda_fused_qk_pdl_hint_is_left_on(monkeypatch):
    name = triton_pdl._FUSED_QK_MODULE
    qk = ModuleType(name)
    qk._ENABLE_PDL = True
    _torch(monkeypatch, hip=None)
    monkeypatch.setitem(sys.modules, name, qk)

    triton_pdl.disable_sglang_qk_pdl()

    assert qk._ENABLE_PDL is True
    assert registry.get("sglang_fused_qk_pdl") is None
