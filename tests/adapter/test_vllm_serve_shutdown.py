# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""HCU vLLM 0.36 CLI defaults must preserve Core's request policy."""

import os
import sys
from types import SimpleNamespace

import pytest

from hcu_adapter.bridges import vllm as bridge


@pytest.mark.parametrize(
    "args,drain,custom,worker,expected",
    [
        (["serve", "model"], 0, "1", None, "90"),
        (["serve", "model"], 0, "1", "0", "0"),
        (["serve", "model"], 0, "1", "18", "18"),
        (["serve", "model"], 0, "1", "120", "120"),
        (["serve", "model"], 0, "0", None, None),
        (["serve", "model"], 15, "1", None, None),
        (["preload", "model"], 0, "1", None, None),
        (["bench", "serve"], 0, "1", None, None),
        ([], 0, "1", None, None),
    ],
)
def test_engine_cleanup_default(monkeypatch, args, drain, custom, worker, expected):
    key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
    monkeypatch.setattr(sys, "argv", ["vllm", *args])
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", custom)
    # Use setenv first so monkeypatch also restores an initially absent key.
    monkeypatch.setenv(key, worker or "")
    if worker is None:
        monkeypatch.delenv(key)
    config = SimpleNamespace(shutdown_timeout=drain, parallel_config=SimpleNamespace())
    bridge._configure_036_defaults(config)
    bridge._configure_036_defaults(config)
    actual = os.environ.get(key)
    assert actual == expected
    assert config.shutdown_timeout == drain


@pytest.mark.parametrize(
    "command,custom,loaded,frozen,registered,thaw",
    [
        ("serve", "1", True, 10, True, True),
        ("serve", "1", True, 0, True, False),
        ("serve", "1", False, 10, True, False),
        ("serve", "0", True, 10, True, True),
        ("serve", "0", False, 10, True, False),
        ("serve", "0", True, 0, True, False),
        ("preload", "1", True, 10, False, False),
        ("preload", "0", True, 10, False, False),
        ("offline", "1", True, 10, True, True),
        ("offline", "0", True, 10, True, True),
        ("import-only", "1", True, 10, True, False),
        ("import-only", "0", True, 10, True, False),
        ("bench", "1", True, 10, True, True),
        ("bench", "1", True, 0, True, False),
        ("bench", "1", False, 10, True, False),
    ],
)
def test_triton_cleanup_only_at_exit(
    monkeypatch, command, custom, loaded, frozen, registered, thaw
):
    import atexit
    import gc

    argv = ["vllm", command, "model"] if command in ("serve", "preload") else ["app.py"]
    if command == "bench":
        argv = ["/bin/vllm", "bench", "serve", "--model", "test"]
    monkeypatch.setattr(bridge, "_RUNTIME_ACTIONS", bridge.ProcessLocalActions())
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", custom)
    callbacks, calls = [], []
    monkeypatch.setattr(atexit, "register", callbacks.append)
    monkeypatch.setattr(gc, "unfreeze", lambda: calls.append("unfreeze"))
    monkeypatch.setattr(gc, "get_freeze_count", lambda: frozen)
    monkeypatch.delitem(sys.modules, "triton._C.libtriton", raising=False)
    monkeypatch.delitem(sys.modules, "vllm.v1.engine.core", raising=False)
    bridge._register_vllm_gc_cleanup()
    bridge._register_vllm_gc_cleanup()
    assert len(callbacks) == int(registered)
    assert not calls
    if loaded:
        monkeypatch.setitem(sys.modules, "triton._C.libtriton", object())
    if command == "offline":
        monkeypatch.setitem(sys.modules, "vllm.v1.engine.core", object())
    for callback in callbacks:
        callback()
    assert calls == (["unfreeze"] if thaw else [])


@pytest.mark.parametrize("executable,command,version,hcu,custom,expected", [
    ("/env/bin/vllm", "serve", "0.36.0+dtk2610", True, "1", True),
    ("vllm", "serve", "0.36.0", True, "0", True),
    ("vllm", "serve", "0.36.0", True, "invalid", None),
    ("vllm", "serve", "0.36.0", False, "1", False),
    ("vllm", "serve", "0.33.0", True, "1", False),
    ("vllm", "serve", None, True, "1", False),
    ("vllm", "latency", "0.36.0", True, "1", False),
    ("app.py", "serve", "0.36.0", True, "1", False),
])
def test_bench_client_cleanup_without_runtime_plugin(
    monkeypatch, executable, command, version, hcu, custom, expected
):
    import atexit

    monkeypatch.setattr(sys, "argv", [executable, "bench", command, "--model", "test"])
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", custom)
    monkeypatch.setattr(bridge, "_RUNTIME_ACTIONS", bridge.ProcessLocalActions())
    monkeypatch.setattr(bridge, "_has_hygon_pci_device", lambda: hcu)
    monkeypatch.setattr(bridge, "_installed_vllm_version", lambda: version)
    monkeypatch.setattr(bridge, "detect_hcu", lambda: pytest.fail("device probe"))
    callbacks = []
    monkeypatch.setattr(atexit, "register", callbacks.append)
    if expected is None:
        with pytest.raises(ValueError, match="VLLM_HCU_USE_CUSTOM_OPS"):
            bridge.install()
        assert not callbacks
        return
    bridge.install()
    assert len(callbacks) == int(expected)
    if expected:
        # General plugin discovery may follow bootstrap with visible devices.
        bridge._register_vllm_gc_cleanup()
        assert len(callbacks) == 1
