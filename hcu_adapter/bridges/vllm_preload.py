# SPDX-License-Identifier: Apache-2.0
"""Bootstrap native vLLM 0.36 preload with an optional matched HCU provider."""
from __future__ import annotations

import inspect
from typing import Callable

from hcu_adapter.infra import registry

_FACTORY: Callable | None = None


def is_preload_launcher() -> bool:
    """Only the native CLI coordinator has no weights or linear kernels to run."""
    import multiprocessing
    import sys
    from pathlib import Path

    if sys.argv[1:2] != ["preload"] or multiprocessing.parent_process() is not None:
        return False
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return (Path(sys.argv[0]).name == "vllm"
            or getattr(spec, "name", None) == "vllm.entrypoints.cli.main")


def check_provider(factory):
    from vllm.preload import daemon

    if _FACTORY is not factory or daemon._run_daemon is not run_daemon:
        raise RuntimeError("HCU preload spawn target changed owner")


def register_provider(factory):
    """The CLI imports the target inside cmd(), after general-plugin discovery."""
    global _FACTORY
    from vllm.preload import daemon

    if _FACTORY is not None:
        check_provider(factory)
        return
    if not issubclass(factory, daemon.WeightCacheDaemon):
        raise TypeError("Expected a native WeightCacheDaemon subclass")
    install_native_preload()
    _FACTORY = factory
    check_provider(factory)


def run_daemon(global_rank, local_rank, vllm_config, distributed_init_method,
               socket_dir, ready_queue, *, is_draft=False, seed_config=None,
               device_index=None, warmup_cache_stores=(),
               weight_cache_backend="torch_ipc"):
    """Bootstrap the fresh HCU process, retaining Core's complete IPC lifecycle."""
    from vllm.plugins import load_general_plugins
    from vllm.preload import daemon

    # Resolve the stock target before plugin discovery in the spawn child.
    original = daemon._run_daemon
    if original is run_daemon:
        raise RuntimeError("HCU preload requires a fresh spawn child")
    load_general_plugins()
    if _FACTORY is not None:
        from hcu_adapter.infra.native_namespace import bind_native

        check_provider(_FACTORY)
        original = bind_native(original, {"WeightCacheDaemon": _FACTORY})
    return original(
        global_rank, local_rank, vllm_config, distributed_init_method, socket_dir,
        ready_queue, is_draft=is_draft, seed_config=seed_config,
        device_index=device_index, warmup_cache_stores=warmup_cache_stores,
        weight_cache_backend=weight_cache_backend,
    )


def install_native_preload():
    """The official 0.36 preload CLI resolves its spawn target inside cmd()."""
    from vllm.preload import daemon

    original = daemon._run_daemon
    if original is run_daemon:
        return

    def parameters(fn):
        return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]

    if (not inspect.isfunction(original)
            or original.__globals__ is not vars(daemon)
            or original.__name__ != "_run_daemon"
            or hasattr(original, "__wrapped__")
            or parameters(original) != parameters(run_daemon)):
        raise RuntimeError("Unexpected vLLM native preload spawn ABI")
    registry.replace(daemon, "_run_daemon", run_daemon,
                     namespace="hcu_preload", expected=original)
