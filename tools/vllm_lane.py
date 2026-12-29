# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Select vLLM device contracts and report actual pytest executions to L1."""

import os
from pathlib import Path, PurePosixPath
import sys

GLM = "tests/adapter/test_glm_flashmla_cpu.py"
MLA = "tests/kernels/test_mla_sparse_decode.py"


def device_files(document):
    return sorted(path for path in document["gpu"]
                  if PurePosixPath(path).match("tests/kernels/test_vllm_*.py"))


def check_host_discovery():
    """Check the real wheel metadata before starting any L1 device work."""
    from importlib.metadata import entry_points

    owners = [ep.value for ep in entry_points(group="vllm.general_plugins", name="hcu_adapter")]
    extensions = sorted(ep.name for ep in entry_points(group="hcu_adapter.extensions"))
    if owners != ["hcu_adapter.bridges.vllm:hcu_runtime_plugin"] or extensions:
        raise SystemExit(
            "VLLM-LANE: discovery tests require a separate Core and Adapter environment "
            "without Plugin extensions. VLLM_PLUGINS does not remove installed metadata. "
            f"hcu_adapter={owners!r}, hcu_adapter.extensions={extensions!r}"
        )


def _hcu_arch():
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("native MLA requires an HCU")
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]


def native_files(version, *, summary=False):
    from packaging.version import Version

    if Version(version).release[:2] != (0, 36):
        return "", ()
    if summary:
        # The collector needs the original inventory, not a visible device.
        arch = (Path(os.environ["HCU_L1_SHARD_DIR"]) / "shard-0/arch").read_text().strip()
    else:
        arch = _hcu_arch()
    if arch in ("gfx936", "gfx938"):
        return arch, (GLM, MLA)
    if arch in ("gfx928", "gfx92a", "gfx946"):
        print(f"VLLM-LANE: {MLA} EMPTY -- native_provider not applicable to {arch}",
              file=sys.stderr)
        return arch, (GLM,)
    raise ValueError(f"unknown HCU architecture: {arch}")


def native_nodes(path, arch=None):
    """Select real-Core cases only, without rerunning the CPU doubles."""
    if path == GLM:
        cases = [
            "test_selected_draft_matches_real_core_tuple_contract",
            "test_selected_draft_registry_source_avoids_platform_v32_owner",
            "test_draft_keeps_packed_flashmla_backend[False]",
            "test_draft_keeps_packed_flashmla_backend[True]",
        ]
    elif path == MLA and arch in ("gfx936", "gfx938"):
        tests = [
            "test_graph_builds_selectors_after_eager_warmup_in_same_forward",
            "test_native_decode_graph_fresh_plans",
            "test_native_decode_logical_views_match_materialized_inputs",
        ]
        if arch == "gfx938":
            tests.append("test_decode_writeback_honors_negative_views_and_empty_rows")
        cases = [f"{test}[{heads}]" for test in tests for heads in (64, 128)]
    else:
        raise ValueError(f"unsupported native L1 assignment: {path} on {arch}")
    return [f"{path}::{case}" for case in cases]


def run_native(path):
    import pytest

    if (os.environ.get("HCU_ADAPTER_HOST") != "none"
            or os.environ.get("VLLM_PLUGINS") != "none"):
        raise RuntimeError("native L1 requires a clean interpreter")
    arch = None
    if path == GLM:
        root = os.environ.get("VLLM_TARGET_ROOT")
        source = "vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py"
        if not root or not (Path(root) / source).is_file():
            raise RuntimeError("missing vLLM source in VLLM_TARGET_ROOT")
    elif path == MLA:
        arch = _hcu_arch()
    nodes = native_nodes(path, arch)
    print(f"Native vLLM L1: {path} arch={arch} cases={len(nodes)}")
    rc = pytest.main(["-q", "--no-header", "-p", "no:cacheprovider", *nodes],
                     plugins=[sys.modules[__name__]])
    if rc:
        return int(rc)
    if _incomplete or _passed != set(nodes):
        raise RuntimeError(f"incomplete native L1 results for {path}")
    return 0


# Loaded with -p by the lane only. Each file gets a fresh interpreter.
_passed = set()
_collected = set()
_incomplete = set()


def pytest_collection_finish(session):
    _collected.update(item.nodeid for item in session.items)


def pytest_runtest_logreport(report):
    if not report.passed or hasattr(report, "wasxfail"):
        _incomplete.add(report.nodeid)
    elif report.when == "call":
        _passed.add(report.nodeid)


def pytest_deselected(items):
    _incomplete.update(item.nodeid for item in items)


def pytest_collectreport(report):
    if report.skipped:
        _incomplete.add(report.nodeid)


def pytest_terminal_summary(terminalreporter):
    _incomplete.update(_collected - _passed)

    terminalreporter.write_line(
        f"VLLM-RESULT passed={len(_passed - _incomplete)} incomplete={len(_incomplete)}"
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--native"]:
        raise SystemExit(run_native(sys.argv[2]))
    from tools.cpu_contracts import load

    files = device_files(load())
    if not files:
        raise SystemExit("no vLLM GPU kernel files classified")
    print(*files, sep="\n")
    if sys.argv[1:2] == ["--installed"]:
        from importlib.metadata import version

        summary = "--summary" in sys.argv[2:]
        if not summary and Path("tests/adapter/test_vllm_commit_fatal_discovery.py").is_file():
            check_host_discovery()
        arch, extra = native_files(version("vllm"), summary=summary)
        if arch:
            print(arch, "architecture")
        for filename in extra:
            print(filename, "native")
