# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""vLLM runtime, platform discovery and native operator contracts.

Run: python3 -m pytest -q tests/adapter/test_vllm_bridge.py
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from types import SimpleNamespace

import pytest
import torch

from hcu_adapter.bridges import vllm as bridge
from hcu_adapter.infra.extensions import (
    ExtensionReport,
    ExtensionStatus,
    RequiredExtensionError,
)


def _stub_runtime_owners(monkeypatch, calls=None, *, preserve=()):
    """Ordering doubles must not execute real providers on a synthetic HCU."""
    from importlib import import_module
    for name, action, label in (
        ('vllm_audio', 'install', 'audio'),
        ('vllm_tokenizer_aliases', 'install', 'tokenizer'),
        ('vllm_deep_gemm', 'install', 'deep-gemm'),
        ('vllm_deep_ep', 'install', 'deep-ep'),
        ('vllm_batch_invariant', 'prepare_flash_attention', 'prepare-fa'),
        ('vllm_gemm', 'register', 'gemm'),
        ('vllm_fp8', 'install', 'fp8'),
        ('vllm_empty_linear', 'install', 'empty-linear'),
        ('vllm_batch_invariant', 'install', 'batch-invariant'),
        ('vllm_scaled_mm', 'install', 'scaled-mm'),
        ('vllm_cutedsl_router', 'install', 'cutedsl-router'),
        ('vllm_input_quant_lightop', 'install', 'input-fp8'),
        ('vllm_input_quant_int8_lightop', 'install', 'input-int8'),
        ('vllm_allreduce', 'prepare_runtime', 'allreduce'),
        ('vllm_mhc', 'install', 'mhc'),
        ('vllm_sparse_indexer', 'install', 'indexer'),
        ('vllm_sparse_flashmla', 'install', 'sparse-flashmla'),
        ('pcp_profile', 'install', 'hy4-profile'),
        ('vllm_flashmla', 'install', 'prefill'),
        ('vllm_flashmla_decode', 'install', 'decode'),
        ('vllm_pcp', 'install', 'pcp'),
        ('vllm_minimax_abi', 'install', 'minimax-abi'),
        ('vllm_minimax_sparse', 'install', 'minimax-sparse'),
        ('vllm_humming', 'install', 'humming'),
    ):
        if name in preserve:
            continue
        module = ('hcu_adapter.features.hy4.pcp_profile' if name == 'pcp_profile'
                  else 'hcu_adapter.bridges.' + name)
        owner = import_module(module)
        monkeypatch.setattr(owner, action, lambda label=label: calls.append(label) if calls is not None else None)
        if hasattr(owner, 'require_healthy'):
            monkeypatch.setattr(owner, 'require_healthy', lambda: None)


@pytest.mark.parametrize(
    "version",
    (
        "0.32.0",
        "0.32.0rc1",
        "0.32.0.dev7",
        "0.32.0.post1",
        "0.32.0+rocm723",
        "0.32.1",
        "0.32.1rc1",
        "0.32.99+vendor.7",
        "0.33.0",
        "0.33.0rc1",
        "0.33.0.dev7",
        "0.33.0.post1",
        "0.33.0+dtk2610",
        "0.33.1",
        "0.33.99+vendor.7",
        "0.36.0",
        "0.36.0+dtk2610.torch2130",
        "0.36.1rc1",
    ),
)
def test_vllm_release_gate_accepts_supported_patch_lines(version):
    assert bridge.is_supported_vllm_version(version) is True


@pytest.mark.parametrize(
    "version",
    (
        None,
        "not-a-version",
        "1!0.32.0",
        "1!0.33.0",
        "1!0.36.0",
        "0.35.0",
        "0.37.0",
        "0.3.0",
        "0.31.99",
        "0.34.0rc1",
        "0.34.0",
    ),
)
def test_vllm_release_gate_rejects_missing_malformed_or_other_releases(version):
    assert bridge.is_supported_vllm_version(version) is False


class _FakeAccelerator:
    def __init__(self, *, available=True, architecture="gfx938"):
        self.available = available
        self.architecture = architecture
        self.property_calls = 0

    def is_available(self):
        return self.available

    def get_device_properties(self, index):
        assert index == 0
        self.property_calls += 1
        return SimpleNamespace(gcnArchName=self.architecture)


def _fake_torch(*, hip="6.2", available=True, architecture="gfx938"):
    accelerator = _FakeAccelerator(
        available=available, architecture=architecture
    )
    return SimpleNamespace(
        version=SimpleNamespace(hip=hip), cuda=accelerator
    ), accelerator


@pytest.mark.parametrize("architecture", ("gfx928", "gfx92a", "gfx936", "gfx938", "gfx946"))
@pytest.mark.parametrize("suffix", ("", ":sramecc+:xnack-"))
def test_hcu_detection_accepts_supported_architectures(architecture, suffix):
    torch_module, _ = _fake_torch(architecture=architecture + suffix)

    result = bridge.detect_hcu(torch_module)

    assert result.detected is True
    assert result.architecture == architecture
    assert result.reason == ""


def test_hcu_detection_rejects_non_hip_without_querying_a_device():
    torch_module, accelerator = _fake_torch(hip=None, architecture="gfx938")

    result = bridge.detect_hcu(torch_module)

    assert result.detected is False
    assert "HIP" in result.reason
    assert accelerator.property_calls == 0


@pytest.mark.parametrize("architecture", ("gfx942", "gfx950", "gfx92a0"))
def test_hcu_detection_rejects_an_unsupported_architecture(architecture):
    torch_module, _ = _fake_torch(architecture=architecture)

    result = bridge.detect_hcu(torch_module)

    assert result.detected is False
    assert result.architecture == architecture
    assert "unsupported" in result.reason


def test_dtk_runtime_guard_preserves_an_explicit_operator_path(tmp_path):
    explicit = tmp_path / "operator-selected.so"
    environment = {
        "DTKROOT": str(tmp_path / "dtk"),
        "VLLM_CUDART_SO_PATH": str(explicit),
    }

    configured = bridge.configure_vllm_hip_runtime_path(environment)

    assert configured == str(explicit)
    assert environment["VLLM_CUDART_SO_PATH"] == str(explicit)


def test_dtk_runtime_guard_derives_an_existing_library(tmp_path):
    root = tmp_path / "dtk"
    library = root / "lib" / "libamdhip64.so.4"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"hip runtime")
    (root / "lib" / "libamdhip64.so").symlink_to(library.name)
    environment = {"DTKROOT": str(root)}

    configured = bridge.configure_vllm_hip_runtime_path(environment)

    assert configured == str(library)
    assert environment["VLLM_CUDART_SO_PATH"] == str(library)


def test_process_actions_run_once_per_pid_and_reset_after_fork_like_change(
    monkeypatch,
):
    pid = 101
    monkeypatch.setattr(bridge.os, "getpid", lambda: pid)
    actions = bridge.ProcessLocalActions()
    calls = []

    actions.run_once("runtime", lambda: calls.append(pid))
    actions.run_once("runtime", lambda: calls.append(-1))
    pid = 202
    actions.run_once("runtime", lambda: calls.append(pid))

    assert calls == [101, 202]


def test_process_actions_drop_extension_reports_after_fork_like_change(
    monkeypatch,
):
    pid = 101
    monkeypatch.setattr(bridge.os, "getpid", lambda: pid)
    actions = bridge.ProcessLocalActions()
    report = ExtensionReport(
        "das_hcu",
        "das-hcu",
        ExtensionStatus.ACTIVE,
        frozenset({"rms-norm"}),
        "",
    )
    actions.record_extension_reports((report,))

    assert actions.extension_reports() == (report,)
    pid = 202
    assert actions.extension_reports() == ()


def test_failed_process_action_is_latched_but_not_inherited(monkeypatch):
    pid = 101
    monkeypatch.setattr(bridge.os, "getpid", lambda: pid)
    actions = bridge.ProcessLocalActions()
    calls = []

    def fail():
        calls.append(pid)
        raise ValueError("incompatible vLLM API")

    with pytest.raises(bridge.LatchedVllmRuntimeError, match="incompatible"):
        actions.run_once("runtime", fail)
    with pytest.raises(bridge.LatchedVllmRuntimeError, match="incompatible"):
        actions.run_once("runtime", lambda: calls.append(-1))

    pid = 202
    actions.run_once("runtime", lambda: calls.append(pid))

    assert calls == [101, 202]


def test_platform_plugin_is_a_non_hcu_noop(monkeypatch):
    monkeypatch.setattr(
        bridge,
        "detect_hcu",
        lambda: bridge.HcuDetection(False, None, "no supported HCU"),
    )
    monkeypatch.setattr(
        bridge,
        "_ensure_vllm_compatible",
        lambda: (_ for _ in ()).throw(AssertionError("must not run")),
    )

    assert bridge.hcu_platform_plugin() is None


def test_platform_plugin_gates_once_and_returns_the_lazy_class_path(monkeypatch):
    calls = []
    monkeypatch.setattr(
        bridge,
        "detect_hcu",
        lambda: bridge.HcuDetection(True, "gfx938", ""),
    )
    monkeypatch.setattr(
        bridge, "_ensure_vllm_compatible", lambda: calls.append("version")
    )
    monkeypatch.setattr(bridge, "_RUNTIME_ACTIONS", bridge.ProcessLocalActions())

    first = bridge.hcu_platform_plugin()
    repeated = bridge.hcu_platform_plugin()

    assert first == "hcu_adapter.bridges.vllm.HcuPlatform"
    assert repeated == first
    assert calls == ["version"]


@pytest.mark.parametrize("arch", ("gfx928", "gfx92a", "gfx936", "gfx938", "gfx946"))
@pytest.mark.parametrize("version", ("0.32.0+rocm723", "0.33.0", "0.36.0"))
def test_runtime_plugin_runs_guards_then_extensions_once_and_keeps_reports(
    monkeypatch, arch, version,
):
    calls = []
    report = ExtensionReport(
        "das_hcu",
        "das-hcu",
        ExtensionStatus.ACTIVE,
        frozenset({"rms-norm"}),
        "",
    )
    monkeypatch.setattr(
        bridge,
        "detect_hcu",
        lambda: bridge.HcuDetection(True, arch, ""),
    )
    monkeypatch.setattr(
        bridge,
        "_ensure_vllm_compatible",
        lambda: (calls.append("version"), version)[1],
    )
    monkeypatch.setattr(
        bridge,
        "_ensure_hcu_platform_selected",
        lambda: calls.append("platform"),
    )
    monkeypatch.setattr(
        bridge,
        "configure_vllm_hip_runtime_path",
        lambda: calls.append("dtk"),
    )
    monkeypatch.setattr(bridge, "_require_vllm_hip_runtime_abi", lambda: calls.append("runtime-abi"))
    # Provider registration has its own contract tests; do not enter a real
    # platform import from this guard/extension ordering double on any arch.
    _stub_runtime_owners(monkeypatch, calls)
    def installed_version(name):
        assert name == "hcu-adapter"
        calls.append("adapter-version")
        return "0.1.0"

    monkeypatch.setattr(bridge.metadata, "version", installed_version)
    monkeypatch.setitem(sys.modules, "sgl_kernel", None)

    def activate(context, *, health_check_sink):
        calls.append(
            ("extensions", context.adapter_version, context.vllm_version)
        )
        return (report,)

    monkeypatch.setattr(bridge, "activate_extensions", activate)
    monkeypatch.setattr(bridge, "_RUNTIME_ACTIONS", bridge.ProcessLocalActions())

    assert bridge.hcu_runtime_plugin() is None
    assert bridge.hcu_runtime_plugin() is None

    assert calls == [
        "version",
        "platform",
        "dtk",
        "runtime-abi",
        *(["audio"] if version == "0.33.0" else []),
        *(["prepare-fa", "gemm"] if version == "0.36.0" else []),
        "tokenizer", "deep-gemm", "deep-ep",
        "fp8", "scaled-mm",
        *(["empty-linear", "batch-invariant", "humming"] if version == "0.36.0" else []),
        *(["cutedsl-router"] if version == "0.33.0" else []),
        *(["input-fp8", "input-int8"] if version in ("0.33.0", "0.36.0") else []),
        "allreduce", "mhc", "indexer", "sparse-flashmla", "prefill", "decode", "pcp", "minimax-abi", "minimax-sparse",
        "adapter-version",
        ("extensions", "0.1.0", version),
    ]
    assert bridge.extension_reports() == (report,)


@pytest.mark.parametrize("executable, command, module, child, launcher", [
    ("/bin/vllm", "preload", None, False, True),
    ("main.py", "preload", "vllm.entrypoints.cli.main", False, True),
    ("/bin/vllm", "preload", None, True, False),
    ("main.py", "preload", "vllm.entrypoints.cli.main", True, False),
    ("app.py", "preload", None, False, False),
    ("/bin/vllm", "serve", None, False, False),
])
def test_runtime_linear_ops_only_deferred_in_preload_launcher(
    monkeypatch, executable, command, module, child, launcher,
):
    import multiprocessing
    from hcu_adapter.bridges import vllm_preload

    calls = []
    _stub_runtime_owners(monkeypatch, calls)
    monkeypatch.setattr(sys, "argv", [executable, command, "--model", "example"])
    monkeypatch.setattr(sys.modules["__main__"], "__spec__", SimpleNamespace(name=module))
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object() if child else None)
    monkeypatch.setattr(bridge, "_RUNTIME_ACTIONS", bridge.ProcessLocalActions())
    monkeypatch.setattr(bridge, "detect_hcu", lambda: bridge.HcuDetection(True, "gfx936", ""))
    monkeypatch.setattr(bridge, "_ensure_vllm_compatible", lambda: "0.36.0")
    monkeypatch.setattr(bridge, "_ensure_hcu_platform_selected", lambda: None)
    monkeypatch.setattr(bridge, "configure_vllm_hip_runtime_path", lambda: None)
    monkeypatch.setattr(bridge, "_require_vllm_hip_runtime_abi", lambda: None)
    monkeypatch.setattr(bridge, "_installed_adapter_version", lambda: "0.1.0")
    monkeypatch.setattr(bridge, "activate_extensions", lambda *a, **kw: ())
    monkeypatch.setattr(vllm_preload, "install_native_preload", lambda: calls.append("preload"))
    bridge.hcu_runtime_plugin()
    assert ("preload" in calls) == (command == "preload")
    assert "gemm" in calls and "empty-linear" in calls
    for op in ("scaled-mm", "input-fp8", "input-int8"):
        assert calls.count(op) == int(not launcher)


def test_runtime_plugin_records_required_reports_before_latching(monkeypatch):
    report = ExtensionReport(
        "required",
        "required",
        ExtensionStatus.FAILED,
        frozenset({"attention"}),
        "activation failed: RuntimeError: unavailable",
    )
    calls = []
    monkeypatch.setattr(
        bridge,
        "detect_hcu",
        lambda: bridge.HcuDetection(True, "gfx938", ""),
    )
    monkeypatch.setattr(bridge, "_ensure_vllm_compatible", lambda: "0.32.0")
    monkeypatch.setattr(bridge, "_ensure_hcu_platform_selected", lambda: None)
    monkeypatch.setattr(bridge, "configure_vllm_hip_runtime_path", lambda: None)
    monkeypatch.setattr(bridge, "_require_vllm_hip_runtime_abi", lambda: None)
    monkeypatch.setattr(bridge, "_installed_adapter_version", lambda: "0.1.0")
    _stub_runtime_owners(monkeypatch)

    def fail(_context, *, health_check_sink):
        calls.append("activate")
        raise RequiredExtensionError("required extension failed", (report,))

    monkeypatch.setattr(bridge, "activate_extensions", fail)
    monkeypatch.setattr(bridge, "_RUNTIME_ACTIONS", bridge.ProcessLocalActions())

    with pytest.raises(bridge.LatchedVllmRuntimeError, match="required"):
        bridge.hcu_runtime_plugin()
    with pytest.raises(bridge.LatchedVllmRuntimeError, match="required"):
        bridge.hcu_runtime_plugin()

    assert calls == ["activate"]
    assert bridge.extension_reports() == (report,)


def test_adapter_version_comes_from_the_shipping_distribution(monkeypatch):
    calls = []

    def version(name):
        calls.append(name)
        return "0.1.0"

    monkeypatch.setattr(bridge.metadata, "version", version)

    assert bridge._installed_adapter_version() == "0.1.0"
    assert calls == ["hcu-adapter"]


def test_missing_adapter_metadata_never_uses_the_kernel_version(monkeypatch):
    def version(name):
        if name == "hcu-adapter":
            raise bridge.metadata.PackageNotFoundError(name)
        return "0.9.0"

    monkeypatch.setattr(bridge.metadata, "version", version)
    with pytest.raises(bridge.VllmCompatibilityError, match="hcu-adapter"):
        bridge._installed_adapter_version()


def test_hcu_platform_defaults_to_triton_and_routes_flash_to_plugin(
    monkeypatch,
):
    _stub_runtime_owners(monkeypatch)
    validation_calls = []

    class HcuFlashAttentionBackend:
        @classmethod
        def validate_configuration(cls, **kwargs):
            validation_calls.append(kwargs)
            return []

    class RocmPlatform:
        @classmethod
        def get_device_capability(cls):
            return "gfx936-capability"

        @classmethod
        def get_attn_backend_cls(
            cls, selected_backend, attn_selector_config, num_heads=None
        ):
            return selected_backend, attn_selector_config, num_heads

    fake_vllm = ModuleType("vllm")
    fake_vllm.__path__ = []
    platforms = ModuleType("vllm.platforms")
    platforms.__path__ = []
    rocm = ModuleType("vllm.platforms.rocm")
    rocm.RocmPlatform = RocmPlatform
    v1 = ModuleType("vllm.v1")
    v1.__path__ = []
    attention = ModuleType("vllm.v1.attention")
    attention.__path__ = []
    backends = ModuleType("vllm.v1.attention.backends")
    backends.__path__ = []
    registry = ModuleType("vllm.v1.attention.backends.registry")
    registry.AttentionBackendEnum = SimpleNamespace(
        FLASH_ATTN="FLASH_ATTN",
        FLASHMLA="FLASHMLA",
        FLASHMLA_SPARSE="FLASHMLA_SPARSE",
        TRITON_ATTN="TRITON_ATTN",
    )
    for name, module in {
        "vllm": fake_vllm,
        "vllm.platforms": platforms,
        "vllm.platforms.rocm": rocm,
        "vllm.v1": v1,
        "vllm.v1.attention": attention,
        "vllm.v1.attention.backends": backends,
        "vllm.v1.attention.backends.registry": registry,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "hcu_vllm_das", raising=False)
    # The lazy builder caches its result. Register an undo even if the key was
    # absent, so the platform derived from this double cannot leak to real imports.
    monkeypatch.setitem(bridge.__dict__, "HcuPlatform", None)
    monkeypatch.delitem(bridge.__dict__, "HcuPlatform")
    real_import_module = bridge.import_module
    monkeypatch.setattr(
        bridge,
        "import_module",
        lambda name: (
            SimpleNamespace(HcuFlashAttentionBackend=HcuFlashAttentionBackend)
            if name == "hcu_vllm_das.attention.flash_attn"
            else real_import_module(name)
        ),
    )

    platform = bridge.HcuPlatform
    selector_values = {"dtype": "bf16", "block_size": 64, "use_dcp": False}
    selector = SimpleNamespace(_asdict=lambda: selector_values)

    assert platform.device_name == "hcu"
    assert platform.get_attn_backend_cls(None, selector, 32) == (
        "TRITON_ATTN",
        selector,
        32,
    )
    native = "vllm.v1.attention.backends.triton_attn.TritonAttentionBackend"
    with monkeypatch.context() as local:
        local.setattr(RocmPlatform, "get_attn_backend_cls", classmethod(lambda *args: native))
        e5m2 = SimpleNamespace(kv_cache_dtype="fp8_e5m2")
        for requested in (None, "TRITON_ATTN"):
            assert platform.get_attn_backend_cls(requested, e5m2, 32) == (
                "hcu_adapter.bridges.vllm_triton_e5m2.HcuTritonAttentionBackend"
            )
        for dtype in ("auto", "bfloat16", "fp8_e4m3"):
            config = SimpleNamespace(kv_cache_dtype=dtype)
            assert platform.get_attn_backend_cls(None, config, 32) == native
        local.setattr(RocmPlatform, "get_attn_backend_cls", classmethod(lambda *args: "foreign"))
        assert platform.get_attn_backend_cls(None, e5m2, 32) == "foreign"

    # Core caches this class by selector fields. No run config is installed
    # here. Scheduling, graph mode and the master switch belong to the builder.
    with monkeypatch.context() as local:
        mla = SimpleNamespace(_get_kv_b_proj_input_dtype=lambda proj, fp8: proj.weight.dtype)
        local.setitem(sys.modules, "vllm.model_executor.layers.attention", SimpleNamespace(mla_attention=mla))
        native_mla = "vllm.v1.attention.backends.mla.triton_mla.TritonMLABackend"
        local.setattr(RocmPlatform, "get_attn_backend_cls", classmethod(lambda *args: native_mla))
        local.setattr(bridge, "_installed_vllm_version", lambda: "0.36.0")
        fields = dict(use_mla=True, use_dcp=True, use_pcp=False, use_sparse=False)

        def select(**overrides):
            cfg = SimpleNamespace(**(fields | overrides))
            return platform.get_attn_backend_cls("TRITON_MLA", cfg, 16)

        for enabled in ("0", "1"):
            local.setenv("VLLM_HCU_USE_CUSTOM_OPS", enabled)
            assert select() == "hcu_adapter.bridges.vllm_dcp_mtp.HcuTritonMLABackend"
        assert select(use_dcp=False) == native_mla
        assert select(use_pcp=True) == native_mla
        assert select(use_mla=False) == native_mla
        assert select(use_sparse=True) == native_mla
        local.setattr(bridge, "_installed_vllm_version", lambda: "0.33.0")
        assert select() == native_mla
        local.setattr(bridge, "_installed_vllm_version", lambda: "0.36.0")
        local.setattr(RocmPlatform, "get_attn_backend_cls", classmethod(lambda *args: "foreign"))
        assert select() == "foreign"

    mla_selector = SimpleNamespace(
        use_mla=True,
        use_sparse=False,
        _asdict=lambda: {"use_mla": True, "use_sparse": False},
    )
    assert platform.get_attn_backend_cls(None, mla_selector, 24) == (
        None,
        mla_selector,
        24,
    )
    sparse_mla_selector = SimpleNamespace(
        use_mla=True,
        use_sparse=True,
        _asdict=lambda: {"use_mla": True, "use_sparse": True},
    )
    assert platform.get_attn_backend_cls(None, sparse_mla_selector, 20) == (
        None,
        sparse_mla_selector,
        20,
    )
    # A short prefix on sparse MLA can use Core's dense context projection.
    # Install the dtype guard only after Core resolves our backend.
    from hcu_adapter.bridges import vllm_sparse_flashmla as sparse

    with monkeypatch.context() as local:
        local.setattr(sparse, "require_available", lambda: None)
        local.setattr(sparse, "sparse_default", lambda cfg, cls: "FLASHMLA_SPARSE")
        for requested, version, backend, expected in (
            ("FLASHMLA_SPARSE", "0.36.0", sparse.BACKEND, True),
            (None, "0.36.0+dtk2610", sparse.BACKEND, True),
            ("FLASHMLA_SPARSE", "0.33.0", sparse.BACKEND, False),
            ("FLASHMLA_SPARSE", "0.36.0", "foreign", False),
        ):
            mla = SimpleNamespace(_get_kv_b_proj_input_dtype=lambda proj, fp8: proj.weight.dtype)
            local.setitem(sys.modules, "vllm.model_executor.layers.attention", SimpleNamespace(mla_attention=mla))
            local.setattr(bridge, "_installed_vllm_version", lambda version=version: version)

            def resolve(cls, selected, config, heads, backend=backend):
                assert selected == "FLASHMLA_SPARSE"
                return backend

            local.setattr(RocmPlatform, "get_attn_backend_cls", classmethod(resolve))
            assert platform.get_attn_backend_cls(requested, sparse_mla_selector, 20) == backend
            assert getattr(mla._get_kv_b_proj_input_dtype, "_hcu_w8a8_prefill", False) is expected

    assert platform.get_attn_backend_cls("EXPLICIT", selector, 16) == (
        "EXPLICIT",
        selector,
        16,
    )
    actions = bridge.ProcessLocalActions()
    monkeypatch.setattr(bridge, "_RUNTIME_ACTIONS", actions)
    active = ExtensionReport("flash", "flash", ExtensionStatus.ACTIVE,
                             frozenset({"hcu-flash-attention"}), "")
    actions.record_extension_health(active, lambda: None)
    actions.record_extension_reports((active,))
    assert platform.get_attn_backend_cls("FLASH_ATTN", selector, 8) == (
        "FLASH_ATTN", selector, 8,
    )
    assert validation_calls == []
    assert "hcu_vllm_das" not in sys.modules


def test_hcu_platform_rejects_invalid_flash_plugin_configuration(monkeypatch):
    _stub_runtime_owners(monkeypatch)
    class HcuFlashAttentionBackend:
        @classmethod
        def validate_configuration(cls, **kwargs):
            return ["DCP not supported", "block_size not supported"]

    class RocmPlatform:
        @classmethod
        def get_device_capability(cls):
            return "gfx936-capability"

        @classmethod
        def get_attn_backend_cls(cls, selected, attn_selector_config, num_heads=None):
            # CPU-double official selector owns validation, not Adapter.
            invalid = HcuFlashAttentionBackend.validate_configuration(
                device_capability=cls.get_device_capability(), **attn_selector_config._asdict())
            raise ValueError(str(invalid))

    fake_vllm = ModuleType("vllm")
    fake_vllm.__path__ = []
    platforms = ModuleType("vllm.platforms")
    platforms.__path__ = []
    rocm = ModuleType("vllm.platforms.rocm")
    rocm.RocmPlatform = RocmPlatform
    registry = ModuleType("vllm.v1.attention.backends.registry")
    registry.AttentionBackendEnum = SimpleNamespace(
        FLASH_ATTN="FLASH_ATTN",
        FLASHMLA="FLASHMLA",
        FLASHMLA_SPARSE="FLASHMLA_SPARSE",
        TRITON_ATTN="TRITON_ATTN",
    )
    for name, module in {
        "vllm": fake_vllm,
        "vllm.platforms": platforms,
        "vllm.platforms.rocm": rocm,
        "vllm.v1.attention.backends.registry": registry,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(bridge.__dict__, "HcuPlatform", None)
    monkeypatch.delitem(bridge.__dict__, "HcuPlatform")
    real_import_module = bridge.import_module
    monkeypatch.setattr(
        bridge,
        "import_module",
        lambda name: (
            SimpleNamespace(HcuFlashAttentionBackend=HcuFlashAttentionBackend)
            if name == "hcu_vllm_das.attention.flash_attn"
            else real_import_module(name)
        ),
    )

    actions = bridge.ProcessLocalActions()
    monkeypatch.setattr(bridge, "_RUNTIME_ACTIONS", actions)
    active = ExtensionReport("flash", "flash", ExtensionStatus.ACTIVE,
                             frozenset({"hcu-flash-attention"}), "")
    actions.record_extension_health(active, lambda: None)
    actions.record_extension_reports((active,))
    with pytest.raises(ValueError, match="DCP not supported"):
        bridge.HcuPlatform.get_attn_backend_cls(
            "FLASH_ATTN",
            SimpleNamespace(_asdict=lambda: {"block_size": 128, "use_dcp": True}),
        )


def test_import_and_install_do_not_eagerly_import_vllm():
    repo_root = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment["HCU_ADAPTER_HOST"] = "none"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from hcu_adapter.bridges import vllm as bridge; "
                "bridge.install(); "
                "assert not any(name == 'vllm' or name.startswith('vllm.') "
                "for name in sys.modules), sorted(name for name in sys.modules "
                "if name == 'vllm' or name.startswith('vllm.'))"
            ),
        ],
        cwd=repo_root,
        env=environment,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_missing_sgl_kernel_preserves_vllm_rms_operators(monkeypatch):
    fake_vllm = ModuleType("vllm")
    fake_vllm.__path__ = []
    ops = fake_vllm._custom_ops = ModuleType("vllm._custom_ops")
    plain = ops.rms_norm = object()
    fused = ops.fused_add_rms_norm = object()
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", ops)
    monkeypatch.setitem(sys.modules, "sgl_kernel", None)

    assert bridge.install_rms_norm_bridge() is False
    assert ops.rms_norm is plain
    assert ops.fused_add_rms_norm is fused


@pytest.mark.parametrize("fused", [False, True])
def test_vllm_core_rms_norm_bf16(fused):
    """Exercise Core's destination and in-place ABIs on the installed HCU wheel."""
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HCU")
    from vllm import _custom_ops as ops

    value = torch.linspace(-2, 2, 3 * 4096, device="cuda").reshape(3, 4096).bfloat16()
    weight = torch.linspace(0.5, 1.5, 4096, device=value.device).bfloat16()
    if fused:
        # A scalar multiple of the input would mostly cancel under RMSNorm.
        residual = value.roll(1024, dims=-1).mul_(0.25)
        summed = value.float() + residual.float()
        assert ops.fused_add_rms_norm(value, residual, weight, 1e-6) is None
        torch.testing.assert_close(residual, summed.bfloat16(), rtol=0, atol=0)
        out = value
    else:
        original = value.clone()
        summed = value.float()
        out = torch.empty_like(value)
        assert ops.rms_norm(out, value, weight, 1e-6) is None
        torch.testing.assert_close(value, original, rtol=0, atol=0)
    ref = summed * torch.rsqrt(summed.square().mean(dim=-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(out, (ref * weight.float()).bfloat16(), rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16, torch.float32))
@pytest.mark.parametrize("transpose", (False, True))
@torch.inference_mode()
def test_core_batch_invariant_gemm_without_custom_ops(monkeypatch, dtype, transpose):
    """Exercise Core's actual shared-memory allocation on HCU, including graph replay."""
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HCU")
    from importlib.metadata import version
    from packaging.version import Version

    if Version(version("vllm")).release[:2] != (0, 36):
        pytest.skip("vLLM 0.36 batch-invariant GEMM contract")

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    from vllm.model_executor.determinism import batch_invariant as core
    from hcu_adapter.bridges import vllm_batch_invariant

    original = core._get_matmul_config
    try:
        vllm_batch_invariant.install()
        # Exact integer dot products before the final output cast.
        rng = torch.Generator().manual_seed(36)
        x = torch.randint(-2, 3, (129, 256), generator=rng).float()
        w = torch.randint(-2, 3, (256, 384), generator=rng).float()
        a, b = x.to("cuda", dtype), w.to("cuda", dtype)
        if transpose:
            b = b.T.contiguous().T
        expected = (x @ w).to(dtype)
        full = core.matmul_persistent(a, b)
        torch.testing.assert_close(full.cpu(), expected, rtol=0, atol=0)
        if dtype == torch.float32:
            narrow = core.matmul_persistent(a, b[:, :1].contiguous())
            torch.testing.assert_close(narrow.cpu(), expected[:, :1], rtol=0, atol=0)
        small = core.matmul_persistent(a[:5], b)
        assert torch.equal(small.view(torch.uint8), full[:5].view(torch.uint8))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = core.matmul_persistent(a, b)
        a.neg_()
        graph.replay()
        torch.testing.assert_close(replay.cpu(), -expected, rtol=0, atol=0)
    finally:
        core._get_matmul_config = original


def test_sglang_calls_vllm_bridge_before_grammar_bridge(monkeypatch):
    from importlib import import_module
    from hcu_adapter.bridges import sglang_vendor_routes

    calls = []
    # Execute the extracted orchestration, replacing only unrelated providers.
    for name in (
        "hcu_adapter.infra.triton_libdev", "hcu_adapter.infra.triton_pdl",
        "hcu_adapter.features.gdn.fla_hcu_router",
        "hcu_adapter.features.gdn.gdn_aiter",
        "hcu_adapter.features.gdn.mamba_state_scatter",
        "hcu_adapter.features.gdn.gdn_cutedsl_fallback",
        "hcu_adapter.bridges.sglang_fa_vendor",
        "hcu_adapter.bridges.sglang_layernorm",
    ):
        parent, attribute = name.rsplit(".", 1)
        stub = ModuleType(name)
        stub.install = lambda: None
        monkeypatch.setitem(sys.modules, name, stub)
        monkeypatch.setattr(import_module(parent), attribute, stub, raising=False)
    monkeypatch.setattr(bridge, "install_rms_norm_bridge", lambda: calls.append("rms"))

    class Kernel(ModuleType):
        def __setattr__(self, name, value):
            if name == "apply_token_bitmask_inplace_cuda":
                calls.append("grammar")
            super().__setattr__(name, value)

    kernel = Kernel("sgl_kernel")
    bitmask = ModuleType("sglang.kernels.ops.grammar.bitmask_ops")
    bitmask.apply_token_bitmask_inplace_triton = lambda *args: None
    monkeypatch.setitem(sys.modules, "sgl_kernel", kernel)
    monkeypatch.setitem(sys.modules, bitmask.__name__, bitmask)

    sglang_vendor_routes.install()

    assert calls == ["rms", "grammar"]
    assert (
        kernel.apply_token_bitmask_inplace_cuda
        is bitmask.apply_token_bitmask_inplace_triton
    )
