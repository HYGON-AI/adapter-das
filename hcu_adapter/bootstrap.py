# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Host selection for the automatic HCU adapter bootstrap."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import re
import sys
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from pathlib import PurePath

HOST_ENV = "HCU_ADAPTER_HOST"
ACTIVE_HOST_ENV = "_HCU_ADAPTER_ACTIVE_HOST"

_HOSTS = frozenset({"sglang", "vllm", "deepinfer"})
_PUBLIC_CHOICES = _HOSTS | {"auto", "none"}
_PROPAGATED_CHOICES = _HOSTS | {"none"}
# Launchers that start a host without naming it: the sglang plugin's module
# (``python -m hcu_sglang``) and its console script run sglang's server, and
# the router (``sglang_router``, ``sglang-router``) starts sglang servers
# from a process that imports sglang itself.
_LAUNCHER_HOSTS = {
    "hcu_sglang": "sglang",
    "hcu-sglang-serve": "sglang",
    "sglang_router": "sglang",
    "sglang-router": "sglang",
}
# Interpreter options whose value is a separate token: that value is not the
# script path that ends the interpreter's own options.
_INTERPRETER_OPTS_WITH_VALUE = frozenset({"-W", "-Q", "-X", "--check-hash-based-pycs"})
_installed_pid: int | None = None
_spawned_child = False

LOG = logging.getLogger("hcu.adapter")

# extra=SERVICE_STATE marks a WARNING that reports service-level state (an effective
# route, a gate, an environment fact): the top-level process prints it once, spawn
# children do not repeat it. Failures and refusals stay unmarked: every process reports its own.
SERVICE_STATE = {"once_per_service": True}


class _ServiceStateOnce(logging.Filter):
    """Drop service-level state lines in a spawn child: its parent already printed them."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno != logging.WARNING or not getattr(record, "once_per_service", False):
            return True
        if not _spawned_child:
            return True
        from hcu_adapter import hcu_env

        return hcu_env.summary_forced()


class _UntilHostLogging(logging.Filter):
    """Pass while the host has not configured logging and there is a stderr to write to."""

    def filter(self, record: logging.LogRecord) -> bool:
        return sys.stderr is not None and not logging.getLogger().handlers


def _boot_handler() -> logging.StreamHandler:
    """stderr handler in the host's ``[time] message`` shape, active until the host logs."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    handler.addFilter(_UntilHostLogging())
    return handler


def _apply_adapter_log_level() -> None:
    """Default-quiet adapter chatter, and a timestamp on what remains.

    Install-path INFO lines only appear with an explicit HCU_ADAPTER_LOG=info|debug;
    WARNING and above always propagate. Until the host configures its own logging
    (sglang does that long after sitecustomize) the adapter's lines go straight to
    stderr in the host's ``[time] message`` shape, not through logging's bare
    last-resort handler; afterwards the host handler owns formatting and output.
    """
    from hcu_adapter import hcu_env

    level, _ = hcu_env.resolve("HCU_ADAPTER_LOG")
    level = (level or "").strip().lower()
    LOG.setLevel(
        {"debug": logging.DEBUG, "info": logging.INFO}.get(level, logging.WARNING)
    )
    if not LOG.handlers:
        LOG.addHandler(_boot_handler())
    if not any(isinstance(item, _ServiceStateOnce) for item in LOG.filters):
        LOG.addFilter(_ServiceStateOnce())


_apply_adapter_log_level()


def is_spawned_child() -> bool:
    """True when a parent process already selected the host for this process.

    The selection travels to spawn children through the adapter's private key;
    it is recorded before this process writes its own copy.
    """
    return _spawned_child


def _choice(raw: object, *, variable: str, allowed: frozenset[str]) -> str:
    value = str(raw or "").strip().lower()
    if value not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(f"{variable} must be one of: {choices}; got {raw!r}")
    return value


def _host_from_module(module_name: object) -> str | None:
    module_root = str(module_name).strip().lower().split(".", 1)[0]
    if module_root in _HOSTS:
        return module_root
    return _LAUNCHER_HOSTS.get(module_root)


def _host_from_module_launch(command: Sequence[str]) -> str | None:
    """Host started as ``python <options> -m <module>``, else None.

    ``command`` is the interpreter's own command line (``sys.orig_argv``).
    With ``-m`` the module name never reaches ``sys.argv``: at startup its
    first element is the bare flag ``-m``, and only ``sys.orig_argv`` names
    the module. Everything after the script path, ``-c`` or ``-`` belongs to
    the program, so a later ``-m`` is no launch.
    """
    tokens = [str(raw).strip() for raw in command]
    skip_value = False
    for index in range(1, len(tokens)):
        token = tokens[index]
        if skip_value:
            skip_value = False
        elif token == "-m":
            if index + 1 < len(tokens):
                return _host_from_module(tokens[index + 1])
            return None
        elif token in _INTERPRETER_OPTS_WITH_VALUE:
            skip_value = True
        elif token in {"-c", "-"}:
            return None
        elif token.startswith("-") and len(token) > 1:
            continue
        else:
            return None
    return None


def _host_from_argv(argv: Sequence[str], orig_argv: Sequence[str] = ()) -> str | None:
    """Host named by the launch command: ``-m <module>``, a console script
    or a bare module path. None when the command names no host.

    ``argv`` is ``sys.argv`` at startup: under ``-m`` its first element is
    the bare flag (runpy replaces it with the module file only afterwards),
    so the module comes from ``orig_argv``."""
    intended = _host_from_module_launch(orig_argv)
    if intended is not None or not argv:
        return intended

    launcher = str(argv[0]).strip().lower().replace("\\", "/")
    basename = PurePath(launcher).name
    if basename.endswith(".exe"):
        basename = basename[: -len(".exe")]
    if basename in _HOSTS:
        return basename
    if basename in _LAUNCHER_HOSTS:
        return _LAUNCHER_HOSTS[basename]
    if "/" not in launcher:
        return _host_from_module(launcher)
    return None


def _host_from_loaded(loaded_modules: Iterable[str]) -> str | None:
    roots = {str(name).split(".", 1)[0] for name in loaded_modules}
    present = roots & _HOSTS
    if len(present) == 1:
        return next(iter(present))
    if {"sglang", "vllm"}.issubset(present):
        return "sglang"
    return None


def _detect_host(
    argv: Sequence[str],
    loaded_modules: Iterable[str],
    environment: Mapping[str, str],
    orig_argv: Sequence[str] = (),
) -> tuple[str | None, str]:
    public = _choice(
        environment.get(HOST_ENV, "auto"),
        variable=HOST_ENV,
        allowed=_PUBLIC_CHOICES,
    )
    if public != "auto":
        return (None if public == "none" else public), "explicit"

    inherited_raw = environment.get(ACTIVE_HOST_ENV)
    if inherited_raw:
        inherited = _choice(
            inherited_raw,
            variable=ACTIVE_HOST_ENV,
            allowed=_PROPAGATED_CHOICES,
        )
        return (None if inherited == "none" else inherited), "inherited"

    intended = _host_from_argv(argv, orig_argv)
    if intended is not None:
        return intended, "argv"

    loaded = _host_from_loaded(loaded_modules)
    if loaded is not None:
        return loaded, "loaded-module"

    # What is installed says nothing about what this process was started for:
    # a bare ``python``, ``pip`` or ``pytest`` sees the same packages as a
    # server. Only a launch (or the operator, or the parent) names the host.
    return None, "no-launch-clue"


def detect_host(
    argv: Sequence[str],
    loaded_modules: Iterable[str],
    environment: Mapping[str, str],
    *,
    orig_argv: Sequence[str] = (),
) -> str | None:
    """Select at most one framework without importing any framework."""
    host, _ = _detect_host(argv, loaded_modules, environment, orig_argv)
    return host


def propagate_host(host: str, environment: MutableMapping[str, str]) -> None:
    """Persist an automatic selection for spawn children without changing config."""
    selected = _choice(
        host,
        variable=ACTIVE_HOST_ENV,
        allowed=_PROPAGATED_CHOICES,
    )
    environment[ACTIVE_HOST_ENV] = selected


def _is_hip() -> bool:
    try:
        import torch

        return getattr(torch.version, "hip", None) is not None
    except Exception:
        return False


def _loaded_module_names() -> tuple[str, ...]:
    return tuple(sys.modules)


def install() -> None:
    """Install common guards and one host bridge at most once per process.

    Only a process that was launched as a host gets a bridge (or one told so
    by ``HCU_ADAPTER_HOST`` or by its parent). Any other process -- a bare
    interpreter, ``pip``, ``pytest``, an unrelated script -- is left exactly
    as it would be without the adapter: no bridge, no log line, no torch.
    """
    global _installed_pid, _spawned_child

    pid = os.getpid()
    if _installed_pid == pid:
        return
    original_argv = getattr(sys, "orig_argv", ())
    if sys.argv == ["-c"] and "-c" in original_argv:
        index = original_argv.index("-c") + 1
        if index < len(original_argv) and re.fullmatch(
            r"from multiprocessing\.resource_tracker import main;main\([0-9]+\)",
            original_argv[index],
        ):
            _installed_pid = pid
            return

    launcher_args = list(original_argv)[-len(sys.argv)-1:]
    module_launch = (sys.argv[:1] == ["-m"] and len(launcher_args) >= 2
                     and launcher_args[0] == "-m"
                     and launcher_args[1] in {"sglang.launch_server", "hcu_sglang", "hcu_sglang.launch_server"}
                     and launcher_args[2:] == sys.argv[1:])
    cli_launch = bool(sys.argv) and PurePath(sys.argv[0]).name == "sglang" and sys.argv[1:2] == ["serve"]
    try:
        host, source = _detect_host(
            argv=sys.argv,
            loaded_modules=_loaded_module_names(),
            environment=os.environ,
            orig_argv=original_argv,
        )
    except ValueError as exc:
        _installed_pid = pid
        if _is_hip():
            LOG.warning("HCU adapter bootstrap disabled: %s", exc)
        return

    if host is None:
        _installed_pid = pid
        return

    # The HIP probe imports torch: it comes after the selection so that a
    # process with no host never pays for it.
    if not _is_hip():
        _installed_pid = pid
        return

    if host == "sglang":
        from hcu_adapter.sglang_spawn_device import select_inherited_device

        plugins = os.environ.get("SGLANG_PLUGINS")
        plugin_names = {name.strip() for name in (plugins or "").split(",")}
        if (module_launch or cli_launch) and original_argv:
            from hcu_adapter.sglang_launch import apply_official_defaults

            try:
                apply_official_defaults(sys.argv[2:] if cli_launch else sys.argv[1:], original_argv)
            except (OSError, ValueError, RuntimeError) as exc:
                # sitecustomize would otherwise print the error and continue
                # launching a matching checkpoint without its required defaults.
                raise SystemExit(f"HCU launch configuration: {exc}") from exc
        if "hcu" in plugin_names and importlib.util.find_spec("hcu_sglang") is not None:
            from hcu_sglang.compat.aiter import bootstrap_aiter_compat

            bootstrap_aiter_compat()
        select_inherited_device()

    _installed_pid = pid
    _spawned_child = ACTIVE_HOST_ENV in os.environ
    propagate_host(host, os.environ)
    LOG.warning("HCU adapter bootstrap: host=%s source=%s", host, source)

    try:
        if host != "deepinfer":
            importlib.import_module("hcu_adapter.bridges.common").install()
    except Exception:
        LOG.warning("HCU adapter: common bridge not installed", exc_info=True)

    try:
        importlib.import_module(f"hcu_adapter.bridges.{host}").install()
    except Exception:
        LOG.warning("HCU adapter: %s bridge not installed", host, exc_info=True)
