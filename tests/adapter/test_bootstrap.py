# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Multi-host bootstrap selection contracts.

Run: python3 -m pytest -q tests/adapter/test_bootstrap.py
"""

from __future__ import annotations

import pytest
import json
import os
from pathlib import Path
import subprocess
import sys

import hcu_adapter.infra.bootstrap as bootstrap
from hcu_adapter.infra.bootstrap import (
    ACTIVE_HOST_ENV,
    detect_host,
    propagate_host,
)


def _detect(
    *,
    argv=(),
    loaded=(),
    available=(),
    public="auto",
    inherited=None,
):
    environment = {"HCU_ADAPTER_HOST": public}
    if inherited is not None:
        environment[ACTIVE_HOST_ENV] = inherited
    return detect_host(
        argv=argv,
        loaded_modules=loaded,
        available=available,
        environment=environment,
    )


@pytest.mark.parametrize("host", ["sglang", "vllm", "deepinfer"])
def test_explicit_host_overrides_inherited_selection(host):
    other = "vllm" if host == "sglang" else "sglang"

    assert _detect(public=host, inherited=other) == host


def test_explicit_none_disables_an_inherited_host():
    assert _detect(public="none", inherited="sglang") is None


def test_invalid_explicit_host_is_rejected():
    with pytest.raises(ValueError, match="HCU_ADAPTER_HOST"):
        _detect(public="invalid-host")


@pytest.mark.parametrize("host", ["sglang", "vllm", "deepinfer"])
def test_inherited_automatic_host_survives_generic_child_argv(host):
    assert _detect(
        argv=("python", "-c", "from multiprocessing.spawn import spawn_main"),
        available=("sglang", "vllm"),
        inherited=host,
    ) == host


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (("python", "-m", "sglang.launch_server"), "sglang"),
        (("python", "-m", "vllm.entrypoints.openai.api_server"), "vllm"),
        (("python", "-m", "deepinfer.entrypoints.openai.api_server"), "deepinfer"),
        (("sglang", "serve", "/model"), "sglang"),
        (("/usr/local/bin/vllm", "serve", "/model"), "vllm"),
        (("/usr/local/bin/deepinfer", "serve", "/model"), "deepinfer"),
    ],
)
def test_launch_intent_selects_exactly_one_host(argv, expected):
    assert _detect(argv=argv, available=("sglang", "vllm")) == expected


def test_non_launcher_argument_does_not_override_host_selection():
    assert _detect(
        argv=("python", "serve.py", "--served-model-name", "vllm.demo"),
        available=("sglang", "vllm"),
    ) == "sglang"


@pytest.mark.parametrize("module_name", ["sglang", "sglang.srt.server"])
def test_loaded_sglang_module_selects_sglang(module_name):
    assert _detect(loaded=(module_name,), available=("sglang", "vllm")) == "sglang"


@pytest.mark.parametrize("module_name", ["vllm", "vllm.engine.arg_utils"])
def test_loaded_vllm_module_selects_vllm(module_name):
    assert _detect(loaded=(module_name,), available=("sglang", "vllm")) == "vllm"


@pytest.mark.parametrize("module_name", ["deepinfer", "deepinfer.engine.llm_engine"])
def test_loaded_deepinfer_module_selects_deepinfer(module_name):
    assert _detect(
        loaded=(module_name,), available=("sglang", "vllm", "deepinfer")
    ) == "deepinfer"


@pytest.mark.parametrize("host", ["sglang", "vllm", "deepinfer"])
def test_single_available_host_is_selected(host):
    assert _detect(available=(host,)) == host


def test_both_available_hosts_keep_legacy_sglang_default():
    assert _detect(available=("sglang", "vllm")) == "sglang"


def test_no_available_host_is_a_noop():
    assert _detect(available=()) is None


@pytest.mark.parametrize("host", ["sglang", "vllm", "none"])
def test_selected_host_is_propagated_without_overwriting_public_choice(host):
    environment = {"HCU_ADAPTER_HOST": "auto"}

    propagate_host(host, environment)

    assert environment == {
        "HCU_ADAPTER_HOST": "auto",
        ACTIVE_HOST_ENV: host,
    }


class _Bridge:
    def __init__(self, event, events, failure=None):
        self.event = event
        self.events = events
        self.failure = failure

    def install(self):
        self.events.append(self.event)
        if self.failure is not None:
            raise self.failure


def _arm_install(monkeypatch, *, hip=True, available=("sglang",), common_failure=None):
    events = []
    modules = {
        "hcu_adapter.bridges.common": _Bridge(
            "common", events, failure=common_failure
        ),
        "hcu_adapter.bridges.sglang": _Bridge("sglang", events),
        "hcu_adapter.bridges.vllm": _Bridge("vllm", events),
        "hcu_adapter.bridges.deepinfer": _Bridge("deepinfer", events),
    }
    monkeypatch.setattr(bootstrap, "_is_hip", lambda: hip)
    monkeypatch.setattr(bootstrap, "_available_hosts", lambda: set(available))
    monkeypatch.setattr(bootstrap, "_loaded_module_names", lambda: ())
    monkeypatch.setattr(
        bootstrap.importlib,
        "import_module",
        lambda name: modules[name],
    )
    monkeypatch.setattr(bootstrap, "_installed_pid", None)
    monkeypatch.delenv(ACTIVE_HOST_ENV, raising=False)
    monkeypatch.setenv("HCU_ADAPTER_HOST", "auto")
    monkeypatch.setenv("HCU_ADAPTER_LOG", "0")
    return events


@pytest.mark.parametrize("host", ["sglang", "vllm"])
def test_install_runs_common_before_the_selected_host(monkeypatch, caplog, host):
    events = _arm_install(monkeypatch, available=(host,))

    bootstrap.install()

    assert events == ["common", host]
    assert caplog.messages == ["HCU adapter active"]


def test_deepinfer_installs_without_the_early_common_bridge(monkeypatch, caplog):
    events = _arm_install(monkeypatch, available=("deepinfer",))

    bootstrap.install()

    assert events == ["deepinfer"]
    assert caplog.messages == ["HCU adapter active"]


def test_install_is_process_idempotent(monkeypatch):
    events = _arm_install(monkeypatch)

    bootstrap.install()
    bootstrap.install()

    assert events == ["common", "sglang"]


def test_common_failure_does_not_block_the_selected_host(monkeypatch):
    events = _arm_install(monkeypatch, common_failure=RuntimeError("guard failed"))

    bootstrap.install()

    assert events == ["common", "sglang"]


@pytest.mark.parametrize("launcher", ["/usr/local/bin/ninja", "ninja.exe"])
def test_ninja_cli_skips_bootstrap_before_hip_probe(monkeypatch, launcher):
    events = _arm_install(monkeypatch)
    monkeypatch.setenv(ACTIVE_HOST_ENV, "sglang")
    monkeypatch.setattr(bootstrap.sys, "argv", [launcher, "-v"])

    def unexpected_hip_probe():
        pytest.fail("Ninja CLI must not probe HIP or import adapter bridges")

    monkeypatch.setattr(bootstrap, "_is_hip", unexpected_hip_probe)
    bootstrap.install()

    assert events == []
    assert bootstrap._installed_pid == bootstrap.os.getpid()


def test_worker_with_ninja_argument_still_installs(monkeypatch):
    events = _arm_install(monkeypatch)
    monkeypatch.setenv(ACTIVE_HOST_ENV, "sglang")
    monkeypatch.setattr(bootstrap.sys, "argv", ["-c", "/usr/local/bin/ninja"])
    monkeypatch.setattr(
        bootstrap.sys, "orig_argv",
        ["python", "-c", "from multiprocessing.spawn import spawn_main; spawn_main()"],
    )

    bootstrap.install()

    assert events == ["common", "sglang"]


def test_install_is_a_noop_on_non_hip(monkeypatch):
    events = _arm_install(monkeypatch, hip=False)

    bootstrap.install()

    assert events == []
    assert ACTIVE_HOST_ENV not in bootstrap.os.environ


def test_install_is_a_noop_when_no_host_is_available(monkeypatch):
    events = _arm_install(monkeypatch, available=())

    bootstrap.install()

    assert events == []
    assert ACTIVE_HOST_ENV not in bootstrap.os.environ


@pytest.mark.parametrize("host", ["sglang", "vllm", "deepinfer"])
def test_scheduler_device_selection_precedes_gpu_initializing_bridges(monkeypatch, host):
    from hcu_adapter.bridges import sglang_spawn_device

    events = _arm_install(monkeypatch, available=(host,))
    monkeypatch.setattr(sglang_spawn_device, "select_inherited_device",
                        lambda: events.append("select-device"))
    bootstrap.install()
    expected = ["select-device", "common", host] if host == "sglang" else (
        [host] if host == "deepinfer" else ["common", host])
    assert events == expected


def test_device_selection_failure_does_not_enter_gpu_initializing_bridges(monkeypatch):
    from hcu_adapter.bridges import sglang_spawn_device

    events = _arm_install(monkeypatch)
    def fail():
        raise RuntimeError("assigned device unavailable")
    monkeypatch.setattr(sglang_spawn_device, "select_inherited_device", fail)
    with pytest.raises(RuntimeError, match="assigned device unavailable"):
        bootstrap.install()
    assert events == []


@pytest.mark.parametrize("original", [None, "0", "1"])
@pytest.mark.parametrize("fails", [False, True])
def test_bootstrap_restores_import_env_even_after_host_failure(monkeypatch, original, fails):
    events = _arm_install(monkeypatch, available=("vllm",))
    key = "PYTORCH_NVML_BASED_CUDA_CHECK"
    if original is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, original)
    import_module = bootstrap.importlib.import_module

    def install_host():
        # vLLM env_override unconditionally writes 1, including over explicit 0.
        bootstrap.os.environ[key] = "1"
        if fails:
            raise RuntimeError("host import failed after env_override")

    host_bridge = type("HostBridge", (), {"install": staticmethod(install_host)})
    monkeypatch.setattr(
        bootstrap.importlib, "import_module",
        lambda name: host_bridge if name == "hcu_adapter.bridges.vllm"
        else import_module(name),
    )
    bootstrap.install()
    assert bootstrap.os.environ.get(key) == original
    assert events == ["common"]

@pytest.mark.parametrize("host", ["sglang", "vllm", "deepinfer"])
def test_stdlib_resource_tracker_entry_does_not_load_gpu_runtime(tmp_path, host):
    root = Path(__file__).resolve().parents[2]
    startup = tmp_path / "sitecustomize.py"
    startup.write_text(
        "import json, sys\n"
        "from hcu_adapter.infra.bootstrap import install\n"
        "install()\n"
        "print(json.dumps({'gpu_modules': sorted(name for name in sys.modules "
        "if name.split('.')[0] in {'torch', 'aiter', 'sglang', 'vllm', 'deepinfer'})}))\n"
    )
    environment = dict(os.environ, HCU_ADAPTER_HOST=host, HIP_VISIBLE_DEVICES="",
                       PYTHONPATH=os.pathsep.join([str(tmp_path), str(root)]))
    result = subprocess.run(
        [sys.executable, "-B", "-c", "from multiprocessing.resource_tracker import main;main(0)"],
        input="", capture_output=True, text=True, env=environment, timeout=45,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"gpu_modules": []}


@pytest.mark.parametrize("code", [
    "from multiprocessing.spawn import spawn_main;spawn_main()",
    "from multiprocessing.resource_tracker import main;main(0);run_model()",
    "print('from multiprocessing.resource_tracker import main;main(0)')",
    "from multiprocessing.resource_tracker import main;main(-1)",
])
def test_only_the_exact_stdlib_helper_can_bypass_bootstrap(monkeypatch, code):
    events = _arm_install(monkeypatch)
    monkeypatch.setattr(bootstrap.sys, "argv", ["-c"])
    monkeypatch.setattr(bootstrap.sys, "orig_argv", ["python", "-c", code])
    bootstrap.install()
    assert events == ["common", "sglang"]


def test_resource_tracker_returns_before_hardware_detection(monkeypatch):
    events = _arm_install(monkeypatch)
    monkeypatch.setattr(bootstrap.sys, "argv", ["-c"])
    monkeypatch.setattr(bootstrap.sys, "orig_argv", [
        "python", "-B", "-c", "from multiprocessing.resource_tracker import main;main(19)",
    ])
    def reject_runtime():
        raise AssertionError("stdlib tracking helper touched the GPU runtime")
    monkeypatch.setattr(bootstrap, "_is_hip", reject_runtime)
    bootstrap.install()
    bootstrap.install()
    assert events == []


def test_model_cli_arguments_cannot_be_mistaken_for_interpreter_code(monkeypatch):
    events = _arm_install(monkeypatch)
    helper = "from multiprocessing.resource_tracker import main;main(19)"
    monkeypatch.setattr(bootstrap.sys, "orig_argv", ["python", "service.py", "-c", helper])
    monkeypatch.setattr(bootstrap.sys, "argv", ["service.py", "-c", helper])
    bootstrap.install()
    assert events == ["common", "sglang"]

