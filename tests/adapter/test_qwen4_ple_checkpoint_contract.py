# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Framework-free publication/delegation contracts; no host qualification."""

from dataclasses import dataclass
import os
import signal
from threading import RLock
from types import SimpleNamespace
import time

import pytest

from hcu_adapter.bridges import vllm as host
from hcu_adapter.bridges import vllm_qwen4_ple_checkpoint as bridge


@dataclass
class Spec:
    block_size: int = 832
    num_prefill_checkpoint_blocks: int = 0
    prefill_checkpoint_alignment: int | None = None


@pytest.fixture
def prepared(monkeypatch):
    events = []

    class Layer:
        def __init__(self, **kwargs):
            self.conv_state_len = 8
            self.cache_config = SimpleNamespace(mamba_cache_mode="align")
            events.append(("construct", kwargs))

        def get_state_shape(self):
            return ((16, 11),)

        def _short_conv_dilated_dispatch(self, *args):
            events.append(("core_dispatch", args))
            return "core_result"

    class Exporter:
        def __init__(self, *, state_len):
            events.append(("exporter", state_len))

        def export(self, checkpoint, **kwargs):
            events.append(("export", checkpoint, kwargs))

    def base_spec(layer, config):
        events.append(("core_spec", layer, config))
        return Spec()

    factors = {}
    envs = SimpleNamespace(
        environment_variables=factors, _is_envs_cache_enabled=lambda: False
    )
    modules = {
        "vllm.models.qwen4_exp.amd.ple_layer": SimpleNamespace(Qwen4ExpPLELayer=Layer),
        "vllm.model_executor.layers.mamba.abstract": SimpleNamespace(
            MambaBase=SimpleNamespace(get_kv_cache_spec=base_spec),
            get_mamba_prefill_checkpoint_alignment=lambda c: c.alignment,
            get_mamba_prefill_checkpoint_grid=lambda c: c.grid,
        ),
        "vllm.model_executor.layers.mamba.checkpoint": SimpleNamespace(
            MambaPrefillCheckpointExporter=Exporter
        ),
        "vllm.v1.kv_cache_interface": SimpleNamespace(MambaSpec=Spec),
        "vllm.envs": envs,
    }
    config = {"ops": {bridge.OP: "core"}}
    for name, value in (
        ("_publication", None),
        ("_failure", None),
        ("_publishing", False),
        ("_lock", RLock()),
    ):
        monkeypatch.setattr(bridge, name, value)
    monkeypatch.setattr(
        bridge, "_HASHES", {n: bridge._ast_hash(vars(Layer)[n]) for n in bridge._HASHES}
    )
    monkeypatch.setattr(bridge, "import_module", modules.__getitem__)
    monkeypatch.setattr(bridge.hcu_config, "load", lambda: config)
    monkeypatch.setattr(bridge, "op_disabled", lambda op: False)
    monkeypatch.setattr(host, "detect_hcu", lambda: SimpleNamespace(detected=True))
    monkeypatch.setattr(host, "_installed_vllm_version", lambda: "0.33.0+contract")
    monkeypatch.setattr(bridge.registry, "get", lambda op: None)
    monkeypatch.setattr(
        bridge.registry, "register", lambda *a, **k: events.append(("register",))
    )
    return SimpleNamespace(
        Layer=Layer, events=events, factors=factors, config=config, envs=envs
    )


def metadata(**changes):
    fields = dict(
        num_prefills=1,
        checkpoint=object(),
        num_actual_tokens=3,
        non_spec_query_start_loc=[0, 3],
        spec_sequence_masks=None,
        non_spec_token_indx=None,
    )
    fields.update(changes)
    return SimpleNamespace(**fields)


def test_default_and_kill_switch_do_not_import_core(prepared, monkeypatch):
    prepared.config["ops"] = {}
    monkeypatch.setattr(
        bridge, "import_module", lambda n: pytest.fail("stock imported Core")
    )
    assert not bridge.install()
    prepared.config["ops"][bridge.OP] = "core"
    monkeypatch.setattr(bridge, "op_disabled", lambda op: op == bridge.OP)
    assert not bridge.install()
    assert prepared.events == []


def test_delegates_original_dispatch_and_core_export(prepared):
    original = prepared.Layer._short_conv_dilated_dispatch
    assert bridge.install()
    assert not bridge.install()
    layer = prepared.Layer(vllm_config="original config")
    assert prepared.events[-2:] == [
        ("construct", {"vllm_config": "original config"}),
        ("exporter", 8),
    ]
    inputs = [10, 20, 30, 999]
    meta = metadata()
    assert (
        layer._short_conv_dilated_dispatch(
            inputs, "residual", None, meta, "state", "weights"
        )
        == "core_result"
    )
    dispatched, exported = prepared.events[-2:]
    assert dispatched[0] == "core_dispatch"
    assert dispatched[1][0] is inputs
    assert exported == (
        "export",
        meta.checkpoint,
        dict(
            raw_qkv=[10, 20, 30],
            conv_state="state",
            cu_seqlens=[0, 3],
            token_indices=None,
        ),
    )
    assert prepared.Layer._short_conv_dilated_dispatch.__wrapped__ is original
    assert prepared.factors[bridge.FACTOR]() == bridge._publication["factor"]


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({"num_prefills": 0}, False),
        ({"checkpoint": None}, False),
        ({"spec_sequence_masks": [True], "non_spec_token_indx": [2, 0]}, True),
    ],
)
def test_decode_no_checkpoint_and_mixed_row_mapping(prepared, changes, expected):
    bridge.install()
    layer = prepared.Layer()
    meta = metadata(**changes)
    before = len(prepared.events)
    layer._short_conv_dilated_dispatch([1, 2, 3], None, None, meta, object(), object())
    new = prepared.events[before:]
    assert new[0][0] == "core_dispatch"
    assert (len(new) == 2) is expected
    if expected:
        assert new[1][2]["token_indices"] is meta.non_spec_token_indx


def test_spec_preserves_physical_page_and_shared_config(prepared):
    bridge.install()
    layer = prepared.Layer()
    config = SimpleNamespace(alignment=1, grid=64)
    spec = layer.get_kv_cache_spec(config)
    assert spec == Spec(
        block_size=832, num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=64
    )
    assert vars(config) == {"alignment": 1, "grid": 64}
    config.alignment = None
    assert layer.get_kv_cache_spec(config) == Spec()
    layer.cache_config.mamba_cache_mode = "none"
    assert layer.get_prefill_checkpoint_alignment() is None


def test_invalid_geometry_and_mixed_metadata_refuse(prepared):
    bridge.install()
    layer = prepared.Layer()
    with pytest.raises(ValueError, match="shorter"):
        layer.get_kv_cache_spec(SimpleNamespace(alignment=1, grid=4))
    with pytest.raises(ValueError, match="token indices"):
        layer._short_conv_dilated_dispatch(
            [], None, None, metadata(spec_sequence_masks=[True]), None, None
        )


@pytest.mark.parametrize("kind", ["source", "env_cache", "factor", "partial_native"])
def test_preflight_failure_does_not_publish(prepared, kind):
    original = prepared.Layer.__init__
    if kind == "source":
        bridge._HASHES["__init__"] = "bad"
    elif kind == "env_cache":
        prepared.envs._is_envs_cache_enabled = lambda: True
    elif kind == "factor":
        prepared.factors[bridge.FACTOR] = object()
    else:
        prepared.Layer.get_prefill_checkpoint_alignment = lambda self: 1
    with pytest.raises(RuntimeError):
        bridge.install()
    assert prepared.Layer.__init__ is original
    assert prepared.events == []


@pytest.mark.parametrize("kind", ["policy", "method", "factor"])
def test_owner_drift_stays_failed_after_restoring_binding(prepared, kind):
    bridge.install()
    if kind == "policy":
        prepared.config["ops"][bridge.OP] = "stock"
    elif kind == "method":
        prepared.Layer.__init__ = lambda self: None
    else:
        prepared.factors[bridge.FACTOR] = lambda: "foreign"
    with pytest.raises(RuntimeError, match="changed"):
        bridge.require_healthy()
    prepared.config["ops"][bridge.OP] = "core"
    for name, fn in bridge._publication["bindings"].items():
        setattr(prepared.Layer, name, fn)
    prepared.factors[bridge.FACTOR] = bridge._compile_factor
    with pytest.raises(RuntimeError, match="restart"):
        bridge.require_healthy()
    assert "invalid" in bridge._compile_factor()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_actual_fork_requires_own_activation(prepared):
    bridge.install()
    pid = os.fork()
    if pid == 0:
        try:
            try:
                bridge.require_healthy()
            except RuntimeError as e:
                assert "fork first" in str(e)
            else:
                os._exit(10)
            assert not bridge.install()
            bridge.require_healthy()
            os._exit(0)
        except BaseException:
            os._exit(11)
    deadline = time.monotonic() + 10
    while True:
        reaped, status = os.waitpid(pid, os.WNOHANG)
        if reaped:
            assert status == 0
            break
        if time.monotonic() >= deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("fork activation exceeded 10 seconds")
        time.sleep(0.01)
    bridge.require_healthy()
