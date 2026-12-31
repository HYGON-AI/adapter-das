# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the Adapter-owned upstream vLLM gate."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import vllm_upstream_gate as gate


class UpstreamGateTests(unittest.TestCase):
    def test_short_scratch_and_unrelated_tests_keep_original_environment(self):
        pair = json.loads(gate.DEFAULT_MANIFEST.with_name("vllm_l15_preload_tp2_v036.json").read_text())
        for case, root in [(pair["cases"][0], "/tmp"), (self.manifest()["cases"][0], "/" + "x" * 80)]:
            env = {"TMPDIR": root}
            with gate.preload_environment(case, env) as child:
                self.assertIs(child, env)

    @unittest.skipUnless(sys.platform == "linux", "HCU preload uses Linux AF_UNIX sockets")
    def test_preload_binds_socket_with_long_runner_tmpdir(self):
        data = json.loads(gate.DEFAULT_MANIFEST.with_name("vllm_l15_preload_tp2_v036.json").read_text())
        aliases = []

        def execute(command, view, env, log, timeout):
            # Use an actual child so tempfile resolves TMPDIR as in upstream pytest.
            aliases.append(Path(env["TMPDIR"]))
            result = subprocess.run([sys.executable, "-BS", "-c", """
import socket, tempfile
from pathlib import Path
with tempfile.TemporaryDirectory(prefix="vllm_ipc_") as root:
    print(Path(root).resolve().parent)
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(Path(root) / ("vllm_weight_cache_" + "a" * 32 + ".sock")))
"""], env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(Path(result.stdout.strip()), scratch.resolve())
            return 1  # Path cleanup must also work after upstream failure.

        with tempfile.TemporaryDirectory() as tmp, patch.object(gate, "check_sources"), \
                patch.object(gate, "execute", execute), \
                patch.object(gate, "runtime_inventory", return_value={"core_origin": "test"}):
            scratch = Path(tmp) / ("worker-" * 10)
            scratch.mkdir()
            with patch.dict(os.environ, TMPDIR=str(scratch)):
                gate.run(data, Path(tmp), Path(tmp) / "out")
                self.assertEqual(os.environ["TMPDIR"], str(scratch))
            self.assertEqual(len(aliases), 1)
            self.assertFalse(aliases[0].exists())
            self.assertTrue(scratch.is_dir())
            self.assertEqual(json.loads((Path(tmp) / "out/summary.json").read_text())["verdict"], "FAIL")

    def manifest(self):
        return {"schema_version": 1, "version": "0.33.0", "commit": "a" * 40,
                "files": {"tests/kernels/test_x.py": "b" * 64},
                "cases": [{"id": "norm", "nodeids": ["tests/kernels/test_x.py::test_x[a]"],
                           "timeout": 60, "mode": "observe"}]}

    def test_inventory_checks_installed_plugin_against_selected_manifest(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gate.subprocess, "run") as run:
            for core, plugin, expected in (
                ("0.33.0", "0.33.0", True),
                ("0.36.0", None, True),
                ("0.36.0", "0.36.0+dtk2610", True),
                ("0.36.0", "0.33.0", False),
                ("0.36.0", "0.36.0+bad+build", False),
            ):
                data = {"packages": {"vllm": core, "hcu-vllm-das-plugin": plugin}}
                run.return_value = subprocess.CompletedProcess([], 0, json.dumps(data), "")
                with self.subTest(core=core, plugin=plugin):
                    if expected:
                        self.assertEqual(gate.runtime_inventory(core, {}, Path(tmp)), data)
                    else:
                        with self.assertRaisesRegex(gate.GateError, "hcu-vllm-das-plugin"):
                            gate.runtime_inventory(core, {}, Path(tmp))

    def test_missing_upstream_conftest_dependency_fails_before_device_probe(self):
        # A stdlib-only interpreter reproduces a missing tblib on any CI host.
        run = subprocess.run

        def isolated(command, **kwargs):
            return run([command[0], "-I", "-S", *command[1:]], **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
                gate.subprocess, "run", side_effect=isolated):
            out = Path(tmp)
            with self.assertRaisesRegex(gate.GateError, "tblib"):
                gate.runtime_inventory("0.36.0", dict(os.environ), out)
            self.assertIn("tblib", (out / "inventory.log").read_text())

    def test_family_manifest_and_isolated_fallbacks(self):
        data = gate.validate_manifest(json.loads(gate.DEFAULT_MANIFEST.read_text()))
        key = "VLLM_HCU_USE_CUSTOM_OPS"
        env = {key: "1", "HIP_VISIBLE_DEVICES": "0"}
        runs = {c["id"]: (c, e) for c, e in gate.trials(data["cases"], env)}
        for name in ("dense-hnd", "mla-gather", "moe-routing", "quantization-fp8", "mamba-state", "awq-triton"):
            base, normal = runs[name]
            fallback, off = runs[name + "-fallback"]
            self.assertNotIn(key, normal)
            self.assertEqual(off, {**env, key: "0"})
            self.assertEqual(base["nodeids"], fallback["nodeids"])
            self.assertEqual(base["mode"], fallback["mode"])
        self.assertEqual(runs["activation"][1][key], "1")
        self.assertEqual(sum(len(c["nodeids"]) for c, _ in runs.values()), 235)
        offload = runs["simple-kv-offload"][0]
        self.assertEqual(offload["mode"], "observe")
        self.assertEqual(offload["nodeids"], [
            "tests/v1/simple_kv_offload/test_integration.py::test_chunked_local_partial_gpu_hit",
            "tests/v1/simple_kv_offload/test_integration.py::test_hybrid_cpu_hit_is_requeued_after_it_finishes",
        ])
        for name, n in (("synthetic-acceptance", 9), ("decode-bench-fill", 42), ("step5-csa", 57)):
            self.assertEqual(len(runs[name][0]["nodeids"]), n)
            self.assertEqual(runs[name][0]["mode"], "blocking")
        self.assertEqual(env[key], "1")

    def test_offline_view_links_config_and_shards_without_executable_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root/"Qwen"/"Qwen3.5-0.8B"
            model.mkdir(parents=True)
            for name in ("config.json", "weights.safetensors", "modeling_custom.py"):
                (model/name).write_text("{}")
            view = root/"view"
            gate.expose_model_configs(view, root)
            files = list((view/"Qwen"/model.name).iterdir())
            self.assertEqual(sorted(f.name for f in files), ["config.json", "weights.safetensors"])
            self.assertEqual(files[0].read_text(), "{}")
            self.assertFalse((view/"Qwen"/"Qwen3-0.6B").exists())

    def test_mounted_model_layouts_and_order(self):
        model = "Qwen3.5-0.8B"
        hub = "Qwen/" + model
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            # Add candidates in ascending priority. Only link from the winner.
            for i, layout in enumerate([model + "/" + model, model, hub + "/" + model, hub]):
                with self.subTest(layout=layout):
                    src = root / layout
                    src.mkdir(parents=True, exist_ok=True)
                    (src / "config.json").write_text("{}")
                    (src / "modeling.py").write_text("ignored")
                    view = root / str(i)
                    self.assertEqual(gate.expose_model_configs(view, root), {hub: layout})
                    self.assertEqual((view / hub / "config.json").resolve(), src / "config.json")
                    self.assertFalse((view / hub / "modeling.py").exists())
            self.assertEqual(gate.expose_model_configs(root / "tp2", root, preload=True), {})
            self.assertEqual(gate.expose_model_configs(root / "empty", None), {})

    def test_split_mounts_do_not_mix_checkpoint_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "models", root / "fixtures"
            opt, qwen = "facebook/opt-125m", "Qwen/Qwen3.5-0.8B"
            name = Path(qwen).name
            for model in (first / name / name, second / opt, second / qwen):
                model.mkdir(parents=True)
                (model / "config.json").write_text("{}")
            (second / qwen / "other.safetensors").touch()
            view = root / "view"
            self.assertEqual(gate.expose_model_configs(view, [first, second]), {
                opt: f"root[1]/{opt}", qwen: f"root[0]/{name}/{name}",
            })
            self.assertEqual((view / opt / "config.json").resolve(), second / opt / "config.json")
            self.assertFalse((view / qwen / "other.safetensors").exists())

    def test_tp2_daemon_failures_run_in_a_separate_lane(self):
        path = gate.DEFAULT_MANIFEST.with_name("vllm_l15_preload_tp2_v036.json")
        data = gate.validate_manifest(json.loads(path.read_text()))
        self.assertEqual(data["devices"], 2)
        self.assertEqual(len(data["cases"][0]["nodeids"]), 3)
        self.assertNotIn("::test_preload_rank_failure", gate.DEFAULT_MANIFEST.read_text())
        for invalid in (True, 0, "2", 3):
            with self.subTest(invalid=invalid), self.assertRaises(gate.GateError):
                gate.validate_manifest(dict(data, devices=invalid))

    def test_invalid_or_colliding_fallbacks(self):
        data = self.manifest()
        case = data["cases"][0]
        case["check_fallback"] = "false"
        with self.assertRaises(gate.GateError):
            gate.validate_manifest(data)
        case["check_fallback"] = True
        data["cases"].append(dict(case, id="norm-fallback",
                                  nodeids=["tests/kernels/test_x.py::test_x[b]"]))
        for cases in (data["cases"], data["cases"][::-1]):
            with self.assertRaises(gate.GateError):
                gate.validate_manifest(dict(data, cases=cases))

    def test_fallback_failure_keeps_separate_artifacts_and_obeys_mode(self):
        data = self.manifest()
        case = data["cases"][0]
        case["check_fallback"] = True
        node = case["nodeids"][0]

        def execute(command, view, env, log, timeout):
            report = next(a.split("=", 1)[1] for a in command if a.startswith("--hcu-report="))
            outcome = "SKIP" if env.get("VLLM_HCU_USE_CUSTOM_OPS") == "0" else "PASS"
            gate.write_json(report, {"collected": [node], "results": {node: outcome}})
            return 0

        with tempfile.TemporaryDirectory() as temp, patch.object(gate, "check_sources"), \
                patch.object(Path, "symlink_to"), patch.object(gate, "execute", execute), \
                patch.object(gate, "runtime_inventory", return_value={"core_origin": "test"}):
            output = Path(temp)
            for mode, expected in [("observe", 0), ("blocking", 1)]:
                case["mode"] = mode
                self.assertEqual(gate.run(data, output, output), expected)
                report = json.loads((output / "summary.json").read_text())
                self.assertEqual(report["items"], {"norm": "PASS", "norm-fallback": "FAIL"})
                self.assertEqual(report["verdict"], "FAIL")

    def test_master_switch_precedes_forced_provider(self):
        # Probe admission in clean CPU processes; a disabled provider must
        # return before even inspecting the optional Core module.
        script = """
from hcu_adapter.bridges import vllm_input_quant_lightop as quant
class Probe:
    @property
    def QuantFP8(self):
        raise RuntimeError("provider inspected")
try:
    assert not quant.install(Probe())
except ValueError as exc:
    assert "VLLM_HCU_USE_CUSTOM_OPS" in str(exc)
    print("invalid")
except RuntimeError as exc:
    assert str(exc) == "provider inspected"
    print("admitted")
else:
    print("fallback")
"""
        for master, child, expected in [(None, "1", "admitted"), ("1", "1", "admitted"),
                                        ("0", "1", "fallback"), ("1", "0", "fallback"),
                                        ("invalid", "1", "invalid")]:
            env = dict(os.environ, HCU_ADAPTER_HOST="none", HCU_LIGHTOP_PER_TOKEN_FP8=child,
                       HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
            env.pop("HCU_CONFIG", None)
            env.pop("VLLM_HCU_USE_CUSTOM_OPS", None)
            if master is not None:
                env["VLLM_HCU_USE_CUSTOM_OPS"] = master
            with self.subTest(master=master, child=child):
                result = subprocess.run([sys.executable, "-c", script], cwd=gate.ROOT,
                                        env=env, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip().splitlines()[-1], expected)

    def test_manifest_requires_safe_bound_unique_nodeids(self):
        gate.validate_manifest(self.manifest())
        for path in ("../test_x.py", "/test_x.py", "tests/../test_x.py"):
            bad = self.manifest()
            bad["cases"][0]["nodeids"] = [path + "::test_x"]
            with self.subTest(path=path), self.assertRaises(gate.GateError):
                gate.validate_manifest(bad)
        bad = self.manifest()
        bad["cases"].append(copy.deepcopy(bad["cases"][0]))
        with self.assertRaises(gate.GateError):
            gate.validate_manifest(bad)

    def test_incomplete_skipped_xfail_and_collection_errors_are_red(self):
        expected = ["tests/test_x.py::test_x"]
        for report, rc in ((None, 0), ([], 0), ({"collected": None, "results": []}, 0),
                           ({}, 0), ({"collected": expected, "results": {}}, 0),
                           ({"collected": expected, "results": {expected[0]: "SKIP"}}, 0),
                           ({"collected": expected, "results": {expected[0]: "XFAIL"}}, 0),
                           ({"collected": [], "results": {}}, 5),
                           ({"collected": expected, "results": {expected[0]: "PASS"}}, 124)):
            with self.subTest(report=report, rc=rc):
                self.assertEqual(gate.evaluate(expected, report, rc)["verdict"], "FAIL")

    def test_extra_or_duplicate_collection_is_red(self):
        expected = ["tests/test_x.py::test_x"]
        for collected in (expected * 2, expected + ["tests/test_x.py::test_y"]):
            result = gate.evaluate(expected, {"collected": collected, "results":
                                   {key: "PASS" for key in collected}}, 0)
            self.assertEqual(result["verdict"], "FAIL")

    def test_only_complete_passing_report_is_green(self):
        expected = ["tests/test_x.py::test_x"]
        report = {"collected": expected, "results": {expected[0]: "PASS"}, "errors": []}
        self.assertEqual(gate.evaluate(expected, report, 0)["verdict"], "PASS")

    def test_pytest_phases_cannot_overwrite_failure_with_teardown_pass(self):
        from tools.vllm_gate_pytest import combine_phase
        self.assertEqual(combine_phase("FAIL", "PASS"), "FAIL")
        self.assertEqual(combine_phase("PASS", "SKIP"), "SKIP")
        self.assertEqual(combine_phase(None, "PASS"), "PASS")

    def test_source_binding_rejects_changed_bytes_and_wrong_commit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root/"tests").mkdir()
            source = root/"tests/test_x.py"
            source.write_text("def test_x(): pass\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            subprocess.run(["git", "-C", str(root), "-c", "user.name=CI", "-c", "user.email=ci@example.test",
                            "commit", "-qm", "fixture"], check=True)
            data = self.manifest()
            data["commit"] = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
            data["files"] = {"tests/test_x.py": hashlib.sha256(source.read_bytes()).hexdigest()}
            gate.check_sources(data, root)
            source.write_text("def test_x(): assert False\n", encoding="utf-8")
            with self.assertRaises(gate.GateError):
                gate.check_sources(data, root)
            data["commit"] = "0"*40
            with self.assertRaises(gate.GateError):
                gate.check_sources(data, root)

    def test_real_pytest_plugin_reports_failure_skip_xfail_and_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"test_cases.py").write_text(
                "import pytest\ndef test_pass(): pass\ndef test_fail(): assert False\n"
                "@pytest.mark.skip(reason='unsupported')\ndef test_skip(): pass\n"
                "@pytest.mark.xfail(reason='known')\ndef test_xfail(): assert False\n", encoding="utf-8")
            report = root/"report.json"
            env = {**os.environ, "HCU_ADAPTER_HOST": "none", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                   "PYTHONPATH": str(gate.ROOT), "PYTEST_ADDOPTS": ""}
            result = subprocess.run([sys.executable, "-m", "pytest", "--rootdir="+str(root), "-p",
                                     "tools.vllm_gate_pytest", "--hcu-report="+str(report), "-q", str(root/"test_cases.py")],
                                    cwd=root, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1, result.stdout+result.stderr)
            observed = json.loads(report.read_text())
            self.assertEqual(set(observed["results"].values()), {"PASS", "FAIL", "SKIP", "XFAIL"})
            self.assertEqual(gate.evaluate(observed["collected"], observed, result.returncode)["verdict"], "FAIL")

    def test_reasonless_xpass_is_not_a_passing_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"test_xpass.py").write_text(
                "import pytest\ndef test_normal(): pass\n"
                "@pytest.mark.xfail(strict=False)\ndef test_no_reason(): pass\n"
                "@pytest.mark.xfail(reason='known', strict=False)\ndef test_with_reason(): pass\n", encoding="utf-8")
            report = root/"report.json"
            env = {**os.environ, "HCU_ADAPTER_HOST": "none", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                   "PYTHONPATH": str(gate.ROOT), "PYTEST_ADDOPTS": ""}
            result = subprocess.run([sys.executable, "-m", "pytest", "--rootdir="+str(root), "-p",
                                     "tools.vllm_gate_pytest", "--hcu-report="+str(report), "-q", str(root/"test_xpass.py")],
                                    cwd=root, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertIn("2 xpassed", result.stdout)
            observed = json.loads(report.read_text())
            self.assertEqual(observed["results"]["test_xpass.py::test_normal"], "PASS")
            for name in ("test_no_reason", "test_with_reason"):
                node = "test_xpass.py::" + name
                self.assertNotEqual(observed["results"][node], "PASS")
                isolated = {"collected": [node], "results": {node: observed["results"][node]}}
                self.assertEqual(gate.evaluate([node], isolated, 0)["verdict"], "FAIL")

    def test_real_pytest_initializes_general_plugins_before_upstream_fixtures(self):
        for broken in (False, True):
            with self.subTest(broken=broken), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                package = root / "vllm"
                package.mkdir()
                origin = package / "__init__.py"
                origin.write_text("activated = False\n", encoding="utf-8")
                plugin = ("raise RuntimeError('bootstrap refused')\n" if broken else
                          "vllm.activated = True\n")
                (package / "plugins.py").write_text(
                    "import vllm\ndef load_general_plugins():\n    " + plugin,
                    encoding="utf-8")
                (root / "conftest.py").write_text(
                    "import pytest, vllm\n@pytest.fixture(autouse=True)\n"
                    "def default_config():\n    assert vllm.activated, 'runtime not activated'\n",
                    encoding="utf-8")
                (root / "test_native.py").write_text("def test_native(): pass\n", encoding="utf-8")
                report = root / "report.json"
                env = {**os.environ, "HCU_ADAPTER_HOST": "none", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                       "PYTHONPATH": os.pathsep.join((str(gate.ROOT), str(root))), "PYTEST_ADDOPTS": ""}
                result = subprocess.run(
                    [sys.executable, "-m", "pytest", "--rootdir=" + str(root), "-p",
                     "tools.vllm_gate_pytest", "--hcu-report=" + str(report),
                     "--hcu-core-origin=" + str(origin.resolve()), "-q", str(root / "test_native.py")],
                    cwd=root, env=env, capture_output=True, text=True, timeout=30)
                if broken:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("bootstrap refused", result.stdout + result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    observed = json.loads(report.read_text())
                    self.assertEqual(observed["exitstatus"], result.returncode)
                    self.assertEqual(gate.evaluate(observed["collected"], observed, 0)["verdict"], "PASS")

    def test_origin_mismatch_reports_the_final_process_exit_code(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "vllm"
            package.mkdir()
            origin = package / "__init__.py"
            origin.write_text("", encoding="utf-8")
            (package / "plugins.py").write_text("def load_general_plugins(): pass\n", encoding="utf-8")
            (root / "test_native.py").write_text("def test_native(): pass\n", encoding="utf-8")
            report = root / "report.json"
            env = {**os.environ, "HCU_ADAPTER_HOST": "none", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                   "PYTHONPATH": os.pathsep.join((str(gate.ROOT), str(root))), "PYTEST_ADDOPTS": ""}
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "--rootdir=" + str(root), "-p",
                 "tools.vllm_gate_pytest", "--hcu-report=" + str(report),
                 "--hcu-core-origin=" + str(root / "another-install" / "__init__.py"),
                 "-q", str(root / "test_native.py")],
                cwd=root, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            observed = json.loads(report.read_text())
            self.assertEqual(observed["core_origin"], str(origin.resolve()))
            self.assertEqual(list(observed["results"].values()), ["PASS"])
            self.assertTrue(any("Core origin mismatch" in error for error in observed["errors"]))
            self.assertEqual(gate.evaluate(observed["collected"], observed, result.returncode)["verdict"], "FAIL")
            self.assertEqual(observed["exitstatus"], result.returncode)

    def test_upstream_environment_keeps_selected_hip_and_cuda_masks_consistent(self):
        for selected in ("2", ""):
            with self.subTest(selected=selected), patch.dict(os.environ, {
                "HIP_VISIBLE_DEVICES": selected, "CUDA_VISIBLE_DEVICES": "0,1,2,3",
            }):
                env = gate.execution_environment(Path("/test-view"))
                self.assertEqual(env["HIP_VISIBLE_DEVICES"], selected)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], selected)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0,1,2,3")


if __name__ == "__main__":
    unittest.main()
