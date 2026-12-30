# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Execute the gate's ownership-transfer block without launching GPU tests."""

import json
import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(os.name != "posix", reason="Linux Bash gate")


@pytest.mark.parametrize("mode,tree,families,transferred", [
    # 2026-11-19: the transfer no longer depends on the L15 modes or on an
    # upstream tree -- family representatives are always owned by the manual
    # family lane (measured 0.5.22 drift + a long-running case blew the 900s
    # kernels budget; failures reproduce on the base tree 759ac7d).
    ("off", "available", "dense", {"dense"}),
    ("observe", "available", "dense", {"dense"}),
    ("blocking", "", "dense", {"dense"}),
    ("blocking", "available", "dense", {"dense"}),
    ("blocking", "available", "mla,moe", {"mla", "moe"}),
    ("blocking", "available", "dense,mla,moe,quantization,mamba",
     {"dense", "mla", "moe", "quantization", "mamba"}),
])
def test_gate_transfers_selected_family_cases(mode, tree, families, transferred):
    result = _run_block(mode, tree, families)
    assert result.returncode == 0, result.stderr
    args = result.stdout.split("CAPTURE\n", 1)[1].splitlines()
    assert args[:7] == ["kernels", "900", "python3", "-m", "pytest",
                        "tests/kernels", "tests/adapter"]
    # W4: the emu_parity/fresh_process marks stay out of the serial
    # kernels segment (fresh_process lives in the concurrent gates lane)
    assert "not emu_parity and not fresh_process" in args
    actual = [args[i + 1] for i, value in enumerate(args) if value == "--deselect"]
    manifest = json.loads((ROOT / "tests/manifests/l15_family_matrix_v1.json").read_text())
    expected = [case["nodeid"] for family in manifest["families"]
                if family["id"] in transferred for case in family["cases"]
                if case["kind"] == "adapter-pytest"]
    # The vLLM-host exclusions are appended after the family transfer: they are
    # not family representatives, but they must still reach pytest.
    assert actual == expected + _vllm_host_entries("deselect")


def test_core_imports_are_ignored_before_both_sglang_collections(monkeypatch):
    import runpy

    result = _run_block("off", "", "dense")
    assert result.returncode == 0, result.stderr
    kernels = result.stdout.splitlines()
    fresh = []
    monkeypatch.setattr(subprocess, "call", lambda args, **kw: fresh.extend(args) or 0)
    with pytest.raises(SystemExit) as status:
        runpy.run_path(str(ROOT / "tests/tools/_test_fresh_process_class.py"))
    assert status.value.code == 0
    for args in (kernels, fresh):
        for module in ("dsa_indexer_consumer", "hy4_sparse_indexer", "vllm_allreduce",
                       "vllm_allreduce_invariants", "vllm_allreduce_provider_inputs", "vllm_moe_aiter"):
            assert f"--ignore=tests/adapter/test_{module}.py" in args
        assert ("tests/adapter/test_minimax31_wheel_abi_guard.py::"
                "test_installed_core_wrapper_matches_its_native_schema") in args
        mixed = "tests/kernels/test_mla_native_plan_dynamic.py"
        assert f"--ignore={mixed}" not in args
        assert mixed + "::test_dynamic_plan_matches_native" in args
        assert mixed + "::test_all_uniform_block_counts_and_mixed_rows" not in args


def test_invalid_family_stops_before_broad_test_execution():
    result = _run_block("blocking", "available", "does-not-exist")
    assert result.returncode == 2
    assert "CAPTURE" not in result.stdout


def test_affected_list_replaces_the_kernels_inventory(tmp_path):
    # The PR lane writes its selection (tools/l1_affected.py select --out) and points
    # L1_AFFECTED_FILE at it; the gate then passes exactly those paths to pytest, in place of
    # the two directories. Blank lines and trailing blanks in the list are not paths.
    listing = tmp_path / "l1_affected.txt"
    listing.write_text("tests/kernels/test_a.py\n\ntests/adapter/test_b.py  \n", encoding="utf-8")
    result = _run_block("off", "", "dense", extra_env={"L1_AFFECTED_FILE": str(listing)})
    assert result.returncode == 0, result.stderr
    args = result.stdout.split("CAPTURE\n", 1)[1].splitlines()
    assert args[:7] == ["kernels", "900", "python3", "-m", "pytest",
                        "tests/kernels/test_a.py", "tests/adapter/test_b.py"]
    assert "tests/kernels" not in args and "tests/adapter" not in args


def test_empty_affected_list_stops_before_broad_test_execution(tmp_path):
    # A list that names nothing must not shrink the segment to an empty, green pytest run.
    listing = tmp_path / "l1_affected.txt"
    listing.write_text("\n  \n", encoding="utf-8")
    result = _run_block("off", "", "dense", extra_env={"L1_AFFECTED_FILE": str(listing)})
    assert result.returncode == 2
    assert "CAPTURE" not in result.stdout


def test_affected_list_filters_whole_vllm_files_but_keeps_mixed_modules(tmp_path):
    ignored = _vllm_host_entries("ignore")
    nodes = _vllm_host_entries("deselect")
    assert ignored and nodes
    mixed = nodes[0].split("::", 1)[0]
    kept = ["tests/kernels/test_a.py", mixed]
    listing = tmp_path / "l1_affected.txt"
    listing.write_text("\n".join([kept[0], *ignored, mixed]), encoding="utf-8")
    result = _run_block("off", "", "dense", extra_env={"L1_AFFECTED_FILE": str(listing)})
    assert result.returncode == 0, result.stderr
    args = result.stdout.split("CAPTURE\n", 1)[1].splitlines()
    assert args[5:args.index("-vv")] == kept
    assert all(f"--ignore={path}" in args for path in ignored)
    assert nodes[0] in args


def test_only_vllm_files_stop_before_broad_test_execution(tmp_path):
    ignored = _vllm_host_entries("ignore")
    assert ignored
    listing = tmp_path / "l1_affected.txt"
    listing.write_text("\n".join(ignored) + "  \n", encoding="utf-8")
    result = _run_block("off", "", "dense", extra_env={"L1_AFFECTED_FILE": str(listing)})
    assert result.returncode == 2
    assert "CAPTURE" not in result.stdout


def _vllm_host_entries(kind):
    manifest = ROOT / "tests/manifests/sglang_lane_vllm_host_exclusions.txt"
    if not manifest.is_file():
        return []
    nodes = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        entry = line.split("#", 1)[0].strip()
        if entry.startswith(kind + " "):
            nodes.append(entry.split(" ", 1)[1].strip())
    return nodes


def _run_block(mode, tree, families, extra_env=None):
    source = (ROOT / "ci/l1_gpu_gate.sh").read_text()
    start = source.index("# Family-representative cases are owned")
    end = source.index("# L1.5: upstream attention", start)
    # Keep the production selection and actual pytest argv construction. Only
    # replace the executor, so this CPU test cannot allocate a device.
    script = 'set -u\nrun_seg() { printf "CAPTURE\\n"; printf "%s\\n" "$@"; }\n'
    script += source[start:end]
    env = dict(os.environ, ROOT=str(ROOT), UP_TREE=tree,
               L15_FAMILY_MATRIX_MODE=mode, L15_FAMILY_MATRIX_FAMILIES=families,
               HCU_ADAPTER_HOST="none", PYTHONPATH=str(ROOT))
    env.pop("L1_AFFECTED_FILE", None)  # a developer's own selection must not leak into the capture
    env.update(extra_env or {})
    return subprocess.run(["bash", "-c", script], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=30)
