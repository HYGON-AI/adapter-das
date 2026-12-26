# SPDX-License-Identifier: Apache-2.0
"""HCU model-independent contracts. No device probing or vendor imports."""
import pytest

from hcu_adapter.bridges.vllm_capabilities import FP8_KV_DTYPE, use_local_aiter_moe


@pytest.mark.parametrize("arch,kv,aiter", [
    ("gfx928", "fp8_e5m2", False),
    ("gfx92a", "fp8_e4m3", True),
    ("gfx936", "fp8_e5m2", True),
    ("gfx938", "fp8_e4m3", True),
    ("gfx946", "fp8_e4m3", True),
    ("gfx942", None, False),
    ("gfx9460", None, False),
])
def test_provider_admission(monkeypatch, arch, kv, aiter):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    assert FP8_KV_DTYPE.get(arch) == kv
    assert use_local_aiter_moe(arch, "aiter") is aiter
    assert use_local_aiter_moe(arch, "auto", auto_enabled=True) is aiter
    assert not use_local_aiter_moe(arch, "auto")
    assert not use_local_aiter_moe(arch, "triton", auto_enabled=True)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not use_local_aiter_moe(arch, "aiter", auto_enabled=True)
    assert not use_local_aiter_moe(arch, "auto", auto_enabled=True)
    assert FP8_KV_DTYPE.get(arch) == kv


def test_invalid_master(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "broken")
    with pytest.raises(ValueError, match="VLLM_HCU_USE_CUSTOM_OPS"):
        use_local_aiter_moe("gfx938", "aiter")


def test_model_runner_compatibility(monkeypatch):
    import sys
    from types import SimpleNamespace as NS

    from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

    class CoreConfig:
        pass

    monkeypatch.setitem(sys.modules, "vllm.config", NS(VllmConfig=CoreConfig))
    assert uses_gpu_model_runner(CoreConfig())
    assert not uses_gpu_model_runner(NS())
    assert not uses_gpu_model_runner(None)
    assert not uses_gpu_model_runner(NS(use_v2_model_runner=False))
    assert uses_gpu_model_runner(NS(use_v2_model_runner=True))
