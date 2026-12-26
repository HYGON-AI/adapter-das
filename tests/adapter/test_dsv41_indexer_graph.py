# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""V4.1 host metadata must run outside captured graphs."""
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from hcu_adapter.features.dsv41 import v41_fp8_indexer as indexer


@pytest.mark.parametrize("resolved,env,full,expected", [
    (True, False, False, True),    # Core 0.36 enables breakable without an env var.
    (False, True, False, False),   # A resolved opt-out is authoritative too.
    (True, True, True, False),     # Includes FULL_AND_PIECEWISE.
    (None, True, False, True),
    (None, False, False, False),
    ("absent", True, False, True),  # Earlier Core only exposes the no-arg API.
])
def test_reference_graph_admission(monkeypatch, resolved, env, full, expected):
    module = ModuleType("vllm.compilation.breakable_cudagraph")
    module.is_breakable_cudagraph_enabled = lambda: env
    monkeypatch.setitem(sys.modules, module.__name__, module)
    config = ModuleType("vllm.config")
    config.CompilationMode = NS(VLLM_COMPILE=3)
    monkeypatch.setitem(sys.modules, config.__name__, config)
    cc = NS(mode=0, cudagraph_mode=NS(has_full_cudagraphs=lambda: full))
    if resolved != "absent":
        cc.use_breakable_cudagraph = resolved
    assert indexer.graph_capture_allowed(NS(compilation_config=cc)) is expected


def test_reference_enabled_follows_active_owner(monkeypatch):
    state = {}
    monkeypatch.setattr(indexer, "_resolvers", state)
    assert not indexer.reference_enabled()
    state["enabled"] = lambda: True
    assert indexer.reference_enabled()
    state["enabled"] = lambda: False
    assert not indexer.reference_enabled()
