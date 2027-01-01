# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Select vLLM device contracts and report actual pytest executions to L1."""

import os
from pathlib import Path, PurePosixPath
import re
import sys

GLM = "tests/adapter/test_glm_flashmla_cpu.py"
MLA = "tests/kernels/test_mla_sparse_decode.py"
V4_DECODE_ROPE = "test_native_v4_decode_inverse_rope"
NORMAL_INDEXER = "tests/kernels/test_vllm_normal_sparse_indexer.py"
TRANSFERS = "tests/manifests/sglang_lane_vllm_host_exclusions.txt"


def host_inventory(root, kernels):
    """Give every exclusion one owner, including individual parameterized tests."""
    hosts = []
    for pattern in ("tests/adapter/test_vllm_*.py", "tests/adapter/cases/vllm_*.py",
                    "tests/adapter/test_model_mutation.py"):
        hosts.extend(p.relative_to(root).as_posix() for p in sorted(root.glob(pattern)) if p.is_file())
    if not hosts:
        raise ValueError("no vLLM host suites found")
    owned = set(hosts).union(kernels)
    result = [(path, "host") for path in hosts]
    result.extend((path, "device") for path in kernels)
    entries = set()
    for line in (root / TRANSFERS).read_text(encoding="utf-8").splitlines():
        entry = line.partition("#")[0].strip()
        if not entry:
            continue
        match = re.fullmatch(
            r"(ignore|deselect) +((tests/(?:adapter|kernels)/test_\w+\.py)(?:::(test_\w+))?)",
            entry,
        )
        if not match or (match[1] == "deselect") != bool(match[4]):
            raise ValueError(f"invalid vLLM host transfer: {entry}")
        _, target, path, _ = match.groups()
        if not (root / path).is_file():
            raise ValueError(f"missing vLLM host test: {path}")
        if target in entries or path in entries or (
                target == path and any(item.startswith(path + "::") for item in entries)):
            raise ValueError(f"overlapping vLLM host transfer: {target}")
        entries.add(target)
        if path not in owned:
            result.append((target, "contract"))
    return result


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
        cases.extend(f"{V4_DECODE_ROPE}[{rows}]" for rows in (1, 32))
    else:
        raise ValueError(f"unsupported native L1 assignment: {path} on {arch}")
    nodes = [f"{path}::{case}" for case in cases]
    if path == GLM:
        # This contract needs the paired Core source, absent from CPU-only CI.
        nodes.append("tests/adapter/test_v32_flashmla_cpu.py::test_target_core_constructor_and_query_contract")
    return nodes


def installed_inventory(root, kernels, arch, native):
    """Route transfers once, before strict pytest accounting and shard selection."""
    # On the 0.36 line the native runner owns these functions on supported
    # cards. Other cards must not collect them as strict (always skipped)
    # contracts either. Keep CPU selector tests in the same module separate.
    native_tests = {node.partition("[")[0] for node in native_nodes(MLA, "gfx938")}
    gfx938_files = {
        "tests/kernels/test_fused_topk_bias_384.py",
        "tests/kernels/test_mla_inverse_rope_tiles.py",
        "tests/kernels/test_mla_native_plan_dynamic.py",
    }
    gfx938_tests = {
        "tests/kernels/test_tra114_regressions.py::test_f002_hot_reload_captured_hip_graph_and_edge_cases",
        "tests/kernels/test_tra114_regressions.py::test_f005_custom_ops_non_aliasing_and_opcheck",
        "tests/kernels/test_tra114_regressions.py::test_manual_p1_mega_seam_plus_norm_m128_and_boundary_m64_gpu_parity",
    }
    for target, kind in host_inventory(root, kernels):
        # The V4 inverse-RoPE contract only exists in the 0.36 native lane.
        if target == f"{MLA}::{V4_DECODE_ROPE}" or (arch and target in native_tests):
            continue
        path = target.partition("::")[0]
        # Match the native sparse MLA device cohort, including the summary pass.
        if path == NORMAL_INDEXER and MLA not in native:
            continue
        if arch and arch != "gfx938" and (path in gfx938_files or target in gfx938_tests):
            continue
        yield target, kind
    for path in native:
        yield path, "native"


def run_native(path):
    import pytest
    from hcu_adapter.infra import hcu_env

    # The native lane requires the launcher's explicit isolation, even if a
    # deployment config also resolves to "none".
    if (hcu_env.resolve("HCU_ADAPTER_HOST") != ("none", "explicit")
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
    if sys.argv[1:2] == ["--installed"]:
        from importlib.metadata import version

        summary = "--summary" in sys.argv[2:]
        if not summary and Path("tests/adapter/test_vllm_commit_fatal_discovery.py").is_file():
            check_host_discovery()
        arch, extra = native_files(version("vllm"), summary=summary)
        if arch:
            print(arch, "architecture")
        for target, kind in installed_inventory(Path.cwd(), files, arch, extra):
            print(target, kind)
    else:
        print(*files, sep="\n")
