# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU required-startup env governance; no model, device or provider execution.

Run with HCU_ADAPTER_HOST=none and empty GPU visibility:
python -m pytest -q tests/adapter/test_vllm_required_env.py
"""
import logging
from pathlib import Path

import pytest

from hcu_adapter.infra import hcu_env
from hcu_adapter.infra import registry
from hcu_adapter.infra import hcu_config
from hcu_adapter.bridges import vllm as bridge

NAMES = ("HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS", "HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES")


@pytest.mark.parametrize('raw,expected', [(None, True), ('1', True), (' True ', True),
                                         ('yes', True), ('ON', True), ('0', False),
                                         ('FALSE', False), ('no', False), (' off ', False)])
def test_vllm_custom_ops_process_policy(monkeypatch, raw, expected):
    name = 'VLLM_HCU_USE_CUSTOM_OPS'
    if raw is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, raw)
    assert hcu_env.vllm_custom_ops_allowed() is expected


@pytest.mark.parametrize('raw', ['', 'auto', '2'])
def test_invalid_custom_ops_policy(monkeypatch, raw):
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', raw)
    with pytest.raises(ValueError, match='VLLM_HCU_USE_CUSTOM_OPS'):
        hcu_env.vllm_custom_ops_allowed()


def test_master_off_precedes_vendor_selection(monkeypatch):
    from hcu_adapter.bridges import (
        vllm_flashmla, vllm_flashmla_decode, vllm_input_quant_int8_lightop,
        vllm_input_quant_lightop, vllm_mhc, vllm_sparse_indexer,
    )

    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '0')
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '1')
    monkeypatch.setenv('HCU_VLLM_MHC_DELAYED_FUSION', '1')
    for bridge in (vllm_flashmla, vllm_flashmla_decode, vllm_sparse_indexer, vllm_mhc):
        monkeypatch.setenv(bridge.MODE_VARIABLE, 'aiter' if bridge is vllm_mhc else 'native')
        assert bridge.selected_mode() == 'stock'
    assert not vllm_mhc.selected_mega()
    assert not vllm_mhc.selected_delayed_fusion(vllm_mhc.selected_mode())

    class Untouched:
        def __getattr__(self, name):
            pytest.fail(f'unexpected binding probe: {name}')

    for dtype, bridge in [('FP8', vllm_input_quant_lightop), ('INT8', vllm_input_quant_int8_lightop)]:
        monkeypatch.setenv(f'HCU_LIGHTOP_PER_TOKEN_{dtype}', '1')
        assert not bridge.install(Untouched())


@pytest.mark.parametrize("name", NAMES)
def test_required_startup_variable_is_registered_documented_and_explicit_only(name):
    spec = hcu_env.REGISTRY[name]
    assert spec["env"] == name and spec["default"] == ""
    assert spec["about"] and "auto" not in spec
    manual = Path(__file__).resolve().parents[2] / "docs/env-vars.md"
    assert f"`{name}`" in manual.read_text()


@pytest.mark.parametrize("name", NAMES)
def test_requirement_parser_consumes_the_canonical_resolver(monkeypatch, name):
    calls = []
    monkeypatch.delenv(name, raising=False)
    def resolve(variable):
        calls.append(variable)
        return " provider-a, provider-b, provider-a ", "explicit"
    monkeypatch.setattr(hcu_env, "resolve", resolve)
    assert bridge._required_names(name) == frozenset({"provider-a", "provider-b"})
    assert calls == [name]


@pytest.mark.parametrize("name", NAMES)
def test_registered_requirements_report_explicit_source_without_auto_probe(monkeypatch, caplog, name):
    subset = {key: hcu_env.REGISTRY[key] for key in (*NAMES, "HCU_ADAPTER_LOG")}
    monkeypatch.setenv("HCU_ADAPTER_LOG", "1")
    monkeypatch.setattr(hcu_env, "REGISTRY", subset)
    monkeypatch.setattr(hcu_config, "lookup", lambda key: None)
    monkeypatch.setattr(hcu_config, "summary_line", lambda: "")
    monkeypatch.setattr(registry, "log_summary", lambda logger: None)
    monkeypatch.delenv("HCU_ADAPTER_DUMP", raising=False)
    for key in NAMES:
        monkeypatch.delenv(key, raising=False)
    def forbidden():
        raise AssertionError("startup requirements must not probe hardware")
    monkeypatch.setattr(hcu_env, "arch_name", forbidden)
    assert hcu_env.resolve(name) == ("", "default")
    monkeypatch.setenv(name, "owner-a")
    assert hcu_env.resolve(name) == ("owner-a", "explicit")
    with caplog.at_level(logging.WARNING, logger="hcu.adapter"):
        hcu_env.log_summary()
    assert f"{name}=owner-a(explicit)" in caplog.text
    assert bridge._required_names(name) == frozenset({"owner-a"})
