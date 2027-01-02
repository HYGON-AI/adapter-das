# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real per-file pytest hook without requiring a GPU."""

import ast
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools import cpu_contracts, vllm_lane


@pytest.mark.parametrize("owners,extensions,valid", [
    (1, [], True), (0, [], False), (2, [], False),
    (1, ["das_hcu"], False), (1, ["third_party"], False),
])
def test_host_discovery_environment(monkeypatch, owners, extensions, valid):
    from importlib import metadata

    general = "vllm.general_plugins"
    group = "hcu_adapter.extensions"
    owner = metadata.EntryPoint("hcu_adapter", "hcu_adapter.bridges.vllm:hcu_runtime_plugin", general)
    entries = [owner] * owners + [metadata.EntryPoint("other", "other:init", general)]
    entries.extend(metadata.EntryPoint(name, "extra:init", group) for name in extensions)
    monkeypatch.setattr(metadata, "entry_points", lambda **kw: metadata.EntryPoints(entries).select(**kw))
    if valid:
        vllm_lane.check_host_discovery()
    else:
        with pytest.raises(SystemExit, match="Core and Adapter"):
            vllm_lane.check_host_discovery()


def test_device_inventory():
    doc = cpu_contracts.load()
    files = vllm_lane.device_files(doc)
    assert "tests/kernels/test_vllm_boltops_gemm.py" in files
    assert "tests/kernels/test_vllm_deepgemm_mqa.py" in files
    assert "tests/kernels/test_vllm_deepgemm_paged_mqa.py" in files
    assert "tests/adapter/test_paged_deepgemm_cpu.py" in doc["cpu"]
    assert vllm_lane.NORMAL_INDEXER in files
    assert "tests/kernels/test_vllm_paged_mqa_aiter.py" in files
    assert "tests/kernels/test_vllm_paged_mqa_mask.py" in files
    assert "tests/kernels/test_vllm_prefill_mqa_lightop.py" in files
    assert not set(files).intersection(doc["cpu"])
    assert vllm_lane.device_files({"gpu": {
        "tests/kernels/test_vllm_new.py": "needs HIP",
        "tests/kernels/test_other.py": "shared GPU",
        "tests/adapter/test_vllm_example.py": "host",
    }}) == ["tests/kernels/test_vllm_new.py"]


def test_mixed_suite_transfers_match_real_core_tests():
    """Check selectors without importing GPU modules into CPU CI."""
    root = Path(__file__).resolve().parents[2]
    transfers = {}
    for line in (root / vllm_lane.TRANSFERS).read_text(encoding="utf-8").splitlines():
        fields = line.partition("#")[0].split()
        if fields and fields[0] == "deselect":
            path, name = fields[1].split("::")
            transfers.setdefault(path, set()).add(name)

    for path, selected in transfers.items():
        body = ast.parse((root / path).read_bytes(), filename=path).body
        tests = {f.name: f for f in body if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and f.name.startswith("test_")}
        # Only unconditional imports in the test body. Optional imports under
        # try/except ImportError must not move host-independent tests.
        required = {name for name, test in tests.items() for stmt in test.body
                    if (isinstance(stmt, ast.ImportFrom) and not stmt.level
                        and stmt.module.split(".")[0] == "vllm")
                    or (isinstance(stmt, ast.Import) and any(
                        alias.name.split(".")[0] == "vllm" for alias in stmt.names))}
        stale = selected - tests.keys()
        missing = required - selected
        assert not (stale or missing), (path, sorted(stale), sorted(missing))


def test_all_exclusions_have_exactly_one_vllm_owner():
    root = Path(__file__).resolve().parents[2]
    inventory = vllm_lane.host_inventory(root, vllm_lane.device_files(cpu_contracts.load()))
    paths = [path for path, _ in inventory]
    assert len(paths) == len(set(paths))
    for line in (root / vllm_lane.TRANSFERS).read_text().splitlines():
        entry = line.partition("#")[0].strip()
        if entry:
            target = entry.split()[1]
            assert sum(item in {target, target.partition("::")[0]} for item in paths) == 1
    assert ("tests/adapter/test_vllm_preload.py", "host") in inventory
    assert ("tests/adapter/test_sparse_flashmla_abi.py", "contract") in inventory
    assert ("tests/adapter/test_minimax31_wheel_abi_guard.py::test_installed_core_wrapper_matches_its_native_schema",
            "contract") in inventory
    assert ("tests/adapter/test_hy4_prefill_windows.py::test_complete_native_prefill_body_uses_owned_windows",
            "contract") in inventory
    assert (vllm_lane.MLA + "::test_native_v4_decode_inverse_rope", "contract") in inventory
    assert ("tests/kernels/test_tra114_regressions.py::test_f002_worker_reload_and_finish_weight_update_refresh",
            "contract") in inventory


@pytest.mark.parametrize("arch", ["gfx938", "gfx936", "gfx928", "gfx92a", "gfx946"])
def test_sglang_transfers_keep_one_applicable_core_owner(arch, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.setattr(vllm_lane, "_hcu_arch", lambda: arch)
    _, native = vllm_lane.native_files("0.36.0")
    indexer = vllm_lane.NORMAL_INDEXER
    inventory = list(vllm_lane.installed_inventory(root, [indexer], arch, native))
    assert [kind for path, kind in inventory if path == indexer] == (
        ["device"] if arch in ("gfx936", "gfx938") else []
    )
    targets = [target for target, kind in inventory if kind == "contract"]
    assert len(targets) == len(set(targets))
    native_owners = {n.partition("[")[0] for n in vllm_lane.native_nodes(vllm_lane.MLA, "gfx938")}
    assert native_owners.isdisjoint(targets)
    assert "tests/adapter/test_dsa_indexer_consumer.py" in targets
    assert "tests/adapter/test_hy4_sparse_indexer.py" in targets
    # Both historical wrappers are local fixtures; only the installed ABI needs Core.
    minimax = "tests/adapter/test_minimax31_wheel_abi_guard.py"
    assert [t for t in targets if t.partition("::")[0] == minimax] == [
        minimax + "::test_installed_core_wrapper_matches_its_native_schema"
    ]
    assert ("tests/kernels/test_mla_inverse_rope_tiles.py" in targets) == (arch == "gfx938")
    assert vllm_lane.MLA + "::test_inplace_selector_updates_within_one_forward" in targets
    assert vllm_lane.MLA + "::test_native_decode_graph_fresh_plans" not in targets
    assert ((vllm_lane.MLA, "native") in inventory) == (arch in ("gfx936", "gfx938"))
    assert not any("test_all_uniform_block_counts_and_mixed_rows" in t for t in targets)
    assert "tests/kernels/test_shared_act_quant_precision.py::test_clamp_special_values_and_bf16_boundaries" in targets
    assert not any("test_lightop_rejects_unaligned_width" in t for t in targets)


@pytest.mark.parametrize("entry", [
    "unknown tests/adapter/test_x.py",
    "ignore tests/adapter/test_x.py::test_foo",
    "deselect tests/adapter/test_x.py",
    "ignore tests/adapter/test_missing.py",
    "ignore tests/adapter/test_x.py\ndeselect tests/adapter/test_x.py::test_foo",
    "deselect tests/adapter/test_x.py::test_foo\nignore tests/adapter/test_x.py",
])
def test_transfer_manifest_rejects_missing_or_ambiguous_targets(tmp_path, entry):
    manifest = tmp_path / vllm_lane.TRANSFERS
    manifest.parent.mkdir(parents=True)
    manifest.write_text(entry)
    adapter = tmp_path / "tests/adapter"
    adapter.mkdir()
    (adapter / "test_vllm_a.py").touch()
    (adapter / "test_x.py").touch()
    with pytest.raises(ValueError):
        vllm_lane.host_inventory(tmp_path, [])


@pytest.mark.parametrize("host,plugins,isolated", [
    (("none", "explicit"), "none", True),
    (("none", "config"), "none", False),
    (("auto", "default"), "none", False),
    (("vllm", "explicit"), "none", False),
    (("none", "explicit"), "hcu_adapter", False),
])
def test_native_requires_explicit_isolation(monkeypatch, host, plugins, isolated):
    from hcu_adapter.infra import hcu_env

    monkeypatch.setattr(hcu_env, "resolve", lambda name: host)
    monkeypatch.setenv("VLLM_PLUGINS", plugins)
    monkeypatch.delenv("VLLM_TARGET_ROOT", raising=False)
    message = "missing vLLM source" if isolated else "requires a clean interpreter"
    with pytest.raises(RuntimeError, match=message):
        vllm_lane.run_native(vllm_lane.GLM)


def test_installed_036_native_inventory(tmp_path, monkeypatch, capsys):
    version = "0.36.0+dtk2610"
    monkeypatch.setattr(vllm_lane, "_hcu_arch", lambda: pytest.fail("unexpected device probe"))
    assert vllm_lane.native_files("0.33.0") == ("", ())
    assert vllm_lane.native_files("0.37.0") == ("", ())
    monkeypatch.setenv("HCU_L1_SHARD_DIR", str(tmp_path))
    (tmp_path / "shard-0").mkdir()
    (tmp_path / "shard-0/arch").write_text("gfx938\n")
    arch, (glm, mla) = vllm_lane.native_files(version, summary=True)
    assert arch == "gfx938"
    for arch in ("gfx936", "gfx938", "gfx928", "gfx92a", "gfx946"):
        monkeypatch.setattr(vllm_lane, "_hcu_arch", lambda arch=arch: arch)
        if arch in ("gfx936", "gfx938"):
            assert vllm_lane.native_files(version) == (arch, (glm, mla))
        else:
            assert vllm_lane.native_files(version) == (arch, (glm,))
            assert f"{mla} EMPTY -- native_provider not applicable to {arch}" in capsys.readouterr().err
    assert glm in cpu_contracts.load()["cpu"] and mla in cpu_contracts.load()["gpu"]
    glm_cases = vllm_lane.native_nodes(glm)
    assert len(set(glm_cases)) == 5
    assert "tests/adapter/test_v32_flashmla_cpu.py::test_target_core_constructor_and_query_contract" in glm_cases
    assert {node.rsplit("[", 1)[-1] for node in glm_cases if "[" in node} == {"False]", "True]"}
    common = set(vllm_lane.native_nodes(mla, "gfx936"))
    extended = set(vllm_lane.native_nodes(mla, "gfx938"))
    rope = f"{mla}::test_native_v4_decode_inverse_rope"
    assert (rope, "contract") not in vllm_lane.installed_inventory(Path(__file__).resolve().parents[2], [], "", ())
    assert {f"{rope}[{rows}]" for rows in (1, 32)} <= common
    assert len(common) == 8 and common < extended
    assert extended - common == {
        f"{mla}::test_decode_writeback_honors_negative_views_and_empty_rows[{n}]"
        for n in (64, 128)
    }
    for n in (64, 128):
        assert f"{mla}::test_native_decode_graph_fresh_plans[{n}]" in common
    with pytest.raises(ValueError, match="unsupported native"):
        vllm_lane.native_nodes(mla, "unknown")


@pytest.mark.parametrize("body,counts,rc", [
    ("def test_a(): pass", (1, 0), 0),
    ("def test_a(): pytest.skip()", (0, 1), 0),
    ("def test_a(): pytest.xfail()", (0, 1), 0),
    ("@pytest.mark.xfail\ndef test_a(): pass", (0, 1), 0),
    ("def test_a(): pass\ndef test_b(): pytest.skip()", (1, 1), 0),
    ("", (0, 0), 5),
    ("def test_a(): assert False", (0, 1), 1),
])
def test_execution_counts(tmp_path, body, counts, rc):
    path = tmp_path / "test_probe.py"
    path.write_text("import pytest\n" + body + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tools.vllm_lane", "-q", str(path)],
        cwd=Path(__file__).resolve().parents[2],
        env=dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="",
                 HCU_ADAPTER_HOST="none"),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == rc, result.stdout + result.stderr
    assert "VLLM-RESULT passed=%d incomplete=%d" % counts in result.stdout


def test_host_lane_shards(tmp_path):
    """Run the actual shell loop, replacing only its Python probes and pytest."""
    root = Path(__file__).resolve().parents[2]
    lane = tmp_path / "ci/vllm_host_lane.sh"
    lane.parent.mkdir()
    source = (root / "ci/vllm_host_lane.sh").read_text()
    lane.write_bytes(source.replace("log_dir=/tmp", 'log_dir="$ROOT"').encode())
    files = ["tests/adapter/test_vllm_a.py", "tests/adapter/test_vllm_b.py",
             "tests/adapter/cases/vllm_c.py", "tests/adapter/test_model_mutation.py",
             "tests/kernels/test_vllm_d.py"]
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    probe = tmp_path / "python3"
    probe.write_bytes(b"""#!/bin/bash
case "$2" in
    tools.vllm_lane)
        if [[ "$3" == --installed ]]; then
            echo tests/adapter/test_vllm_a.py host
            echo tests/adapter/test_vllm_b.py host
            echo tests/adapter/cases/vllm_c.py host
            echo tests/adapter/test_model_mutation.py host
            echo tests/kernels/test_vllm_d.py device
            if [[ "${FAKE_TRANSFER:-}" == 1 ]]; then
                echo tests/adapter/test_y.py::test_one contract
            fi
            if [[ "${FAKE_NATIVE:-}" == 1 ]]; then
                echo gfx938 architecture
                echo tests/adapter/test_glm_flashmla_cpu.py native
                echo tests/kernels/test_mla_sparse_decode.py native
            fi
        elif [[ "$3" == --native ]]; then
            [[ "$HCU_ADAPTER_HOST" == none && "$VLLM_PLUGINS" == none ]] || exit 1
            [[ -z "$_HCU_ADAPTER_ACTIVE_HOST" && "$VLLM_TARGET_ROOT" == . ]] || exit 1
            [[ "$PYTEST_DISABLE_PLUGIN_AUTOLOAD" == 1 && -z "$PYTEST_ADDOPTS" ]] || exit 1
            echo "VLLM-RESULT passed=4 incomplete=${NATIVE_INCOMPLETE:-0}"
            exit "${NATIVE_RC:-0}"
        else
            exit 1
        fi ;;
    pytest)
        if [[ "$5" == tests/adapter/test_y.py::test_one ]]; then
            [[ "$HCU_ADAPTER_HOST" == none && "$VLLM_PLUGINS" == none ]] || exit 1
            [[ -z "$_HCU_ADAPTER_ACTIVE_HOST" && -z "$PYTEST_ADDOPTS" ]] || exit 1
            echo "VLLM-RESULT passed=${TRANSFER_PASSED:-10} incomplete=${TRANSFER_INCOMPLETE:-0}"
            exit "${TRANSFER_RC:-0}"
        fi
        [[ "$HCU_ADAPTER_HOST" == vllm ]] || exit 1
        missing=0
        if [[ "$5" == tests/adapter/test_vllm_a.py ]]; then missing=1; fi
        echo "VLLM-RESULT passed=${FAKE_PASSED:-2} incomplete=$missing" ;;
    *) cat >/dev/null ;;
esac
""")
    probe.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("HCU_L1_SHARD_")}
    env.update(VLLM_TARGET_ROOT=".", VLLM_LANE_MODE="blocking")

    def run(arg="0", **extra):
        return subprocess.run(
            ["bash", "-c", 'export PATH="$PWD:$PATH"; bash ci/vllm_host_lane.sh "$1"', "lane", arg],
            cwd=tmp_path, env={**env, **extra}, capture_output=True, text=True, timeout=30,
        )

    default = run()
    assert default.returncode == 0 and "GREEN (5 files)" in default.stdout, default
    assert len(list(tmp_path.glob("l1_vllm_*.log"))) == len(files)
    native = run(FAKE_NATIVE="1", VLLM_PLUGINS="hcu_adapter",
                 _HCU_ADAPTER_ACTIVE_HOST="vllm", PYTEST_ADDOPTS="-k hidden")
    assert native.returncode == 0 and "GREEN (7 files)" in native.stdout, native
    extra = dict(FAKE_TRANSFER="1", VLLM_LANE_MODE="observe",
                 VLLM_PLUGINS="hcu_adapter", _HCU_ADAPTER_ACTIVE_HOST="vllm", PYTEST_ADDOPTS="-k hidden")
    transferred = run(**extra)
    assert transferred.returncode == 0 and "test_y.py::test_one PASS" in transferred.stdout, transferred
    assert (tmp_path / "l1_vllm_test_y.py__test_one.log").is_file()
    assert run(**extra, TRANSFER_PASSED="0").returncode != 0
    assert run(**extra, TRANSFER_INCOMPLETE="1").returncode != 0
    assert run(**extra, TRANSFER_RC="5").returncode != 0
    assert run(FAKE_NATIVE="1", NATIVE_INCOMPLETE="1").returncode != 0
    assert run(FAKE_NATIVE="1", NATIVE_RC="1", VLLM_LANE_MODE="observe").returncode != 0
    env.update(HCU_L1_SHARD_COUNT="2", HCU_L1_SHARD_DIR="run")
    (tmp_path / "run").mkdir()
    for count, index in [("0", "0"), ("6", "0"), ("2", "2"), ("2", "-1"), ("2", "")]:
        assert run(HCU_L1_SHARD_COUNT=count, HCU_L1_SHARD_INDEX=index).returncode != 0
    env["FAKE_NATIVE"] = "1"
    files.extend(["tests/adapter/test_glm_flashmla_cpu.py", "tests/kernels/test_mla_sparse_decode.py"])

    def worker(index):
        return run(str(index), HCU_L1_SHARD_INDEX=str(index))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, [0, 1]))
    for index, result in enumerate(results):
        assert result.returncode == 0 and "GREEN" not in result.stdout, result
        folder = tmp_path / f"run/shard-{index}"
        actual = (folder / "results").read_text().splitlines()
        assert [line.split()[0] for line in actual] == files[index::2]
        assert len(list(folder.glob("l1_vllm_*.log"))) == len(actual)
    summary = run("--summary")
    assert summary.returncode == 0 and "GREEN (7 files) shards=2 passed=18 incomplete=1" in summary.stdout
    arch = tmp_path / "run/shard-1/arch"
    arch.write_bytes(b"gfx936\n")
    assert run("--summary").returncode != 0
    arch.write_bytes(b"gfx938\n")
    report = tmp_path / "run/shard-1/results"
    original = report.read_bytes()
    report.write_bytes(original.replace(files[1].encode(), files[0].encode()))
    assert run("--summary").returncode != 0
    report.unlink()
    assert run("--summary").returncode != 0
    report.write_bytes(original)
    assert worker(0).returncode != 0
    assert run("--summary").returncode != 0
    assert run(HCU_L1_SHARD_DIR=".", HCU_L1_SHARD_INDEX="0", FAKE_PASSED="0").returncode != 0
    assert not (tmp_path / "shard-0/results").exists()
