# SPDX-License-Identifier: Apache-2.0
"""Run the native 0.36 daemon target with fake workers and no device."""
from types import SimpleNamespace

import pytest
import vllm.plugins
from vllm.preload import daemon

from hcu_adapter.bridges import vllm_preload as bridge


@pytest.mark.parametrize("provider", [False, True])
@pytest.mark.parametrize("serves", [False, True])
def test_spawn_uses_native_lifecycle(monkeypatch, provider, serves):
    events = []
    published = []
    original = daemon._run_daemon

    class Base:
        role = "target"
        global_rank = 3
        serves_model = serves

        def __init__(self, config, rank, local_rank, address, directory, **options):
            events.append(type(self).__name__)
            assert (rank, local_rank, address, directory) == (3, 1, "addr", "dir")
            assert options == dict(is_draft=False, seed_config=None, device_index=2,
                                   warmup_cache_stores=("compile",), weight_cache_backend="torch_ipc")

        def load_model(self):
            events.append("load")

        def warmup(self):
            events.append("warmup")

        def capture_state(self):
            events.append("capture")

        def release_distributed(self):
            events.append("release")

        def serve_forever(self, ready_callback):
            events.append("serve")
            ready_callback()

    class Strict(Base):
        pass

    def discover():
        events.append("discover")
        if provider:
            monkeypatch.setattr(daemon, "_run_daemon", bridge.run_daemon)
            bridge.register_provider(Strict)

    monkeypatch.setattr(bridge, "_FACTORY", None)
    monkeypatch.setattr(daemon, "WeightCacheDaemon", Base)
    monkeypatch.setattr(vllm.plugins, "load_general_plugins", discover)
    bridge.run_daemon(3, 1, SimpleNamespace(), "addr", "dir", SimpleNamespace(put=published.append),
                      device_index=2, warmup_cache_stores=("compile",))
    assert events == ["discover", "Strict" if provider else "Base", "load"] + (
        ["warmup", "capture", "release", "serve"] if serves else ["release"])
    assert published == ([("target", 3)] if serves else [])
    assert original.__globals__["WeightCacheDaemon"] is Base
