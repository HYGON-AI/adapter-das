# SPDX-License-Identifier: Apache-2.0
"""Nightly vLLM upstream coverage must include both allocation widths."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import vllm_upstream_gate as gate
from tools import vllm_upstream_matrix as matrix


class MatrixTests(unittest.TestCase):
    def setUp(self):
        manifest = gate.DEFAULT_MANIFEST
        self.single = json.loads(manifest.read_text())
        self.pair = json.loads(manifest.with_name("vllm_l15_preload_tp2_v036.json").read_text())
        self.jobs = matrix.plan(self.single, self.pair, "1,3,4,5")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.codes = dict.fromkeys(self.jobs, 0)
        for name, (_, manifest) in self.jobs.items():
            cases = {}
            for case, env in gate.trials(manifest["cases"], {}):
                cases[case["id"]] = {
                    "mode": case["mode"], "custom_ops": env.get("VLLM_HCU_USE_CUSTOM_OPS"),
                    "collected": case["nodeids"], "results": dict.fromkeys(case["nodeids"], "PASS"),
                    "returncode": 0, "verdict": "PASS",
                }
            gate.write_json(self.root / name / "summary.json", {
                "cases": cases, "items": dict.fromkeys(cases, "PASS"), "verdict": "PASS",
                "runtime": {"core_sha256": "a" * 64}, "upstream_commit": manifest["commit"],
            })

    def summary(self):
        return matrix.summarize(self.jobs, self.root, self.codes)

    def test_exact_union_with_fallbacks_and_disjoint_masks(self):
        result = self.summary()
        self.assertEqual(result["devices"], {"part0": "1", "part1": "3", "tp2": "4,5"})
        self.assertEqual(result["verdict"], "PASS")
        expected = [case for data in (self.single, self.pair) for case, _ in gate.trials(data["cases"], {})]
        self.assertCountEqual(result["items"], [c["id"] for c in expected])
        self.assertEqual(result["executions"], sum(len(c["nodeids"]) for c in expected))
        self.assertEqual(result["distinct"], len({n for c in expected for n in c["nodeids"]}))

    def test_missing_tp2_or_failed_worker_cannot_pass(self):
        self.codes["part1"] = 1
        self.assertEqual(self.summary()["verdict"], "FAIL")
        self.codes["part1"] = 0
        (self.root / "tp2" / "summary.json").unlink()
        result = self.summary()
        self.assertEqual(result["verdict"], "FAIL")
        self.assertEqual(result["items"]["preload-tp2"], "FAIL")

    def test_green_exit_does_not_hide_drift_or_skips(self):
        path = self.root / "part0" / "summary.json"
        original = path.read_text()
        for error in ("wrong-fallback", "skip", "commit", "mixed-wheel", "missing-group"):
            with self.subTest(error=error):
                report = json.loads(original)
                cases = report["cases"]
                key = next(k for k in cases if k.endswith("-fallback"))
                if error == "wrong-fallback":
                    cases[key]["custom_ops"] = None
                elif error == "skip":
                    cases[key]["results"][cases[key]["collected"][0]] = "SKIP"
                elif error == "commit":
                    report["upstream_commit"] = "0" * 40
                elif error == "mixed-wheel":
                    report["runtime"]["core_sha256"] = "b" * 64
                else:
                    del cases[key]
                gate.write_json(path, report)
                self.assertEqual(self.summary()["verdict"], "FAIL")

    def test_reject_bad_reservations_and_cross_version_plan(self):
        for mask in ("0", "0,1", "0,1,0", "0,1,00", "0,1,-1"):
            with self.assertRaises(gate.GateError):
                matrix.plan(self.single, self.pair, mask)
        with self.assertRaises(gate.GateError):
            matrix.plan(self.single, dict(self.pair, commit="a" * 40), "0,1,2")

    def test_numa_uses_physical_indices_and_respects_existing_cpuset(self):
        buses = ("HCU[7] : PCI Bus: 0000:F5:00.0 --> SN: example\n"
                 "HCU[0] : PCI Bus: 0000:09:00.0\n"
                 "HCU[6]\t\t: PCI Bus: 0000:d5:00.0\n")
        for bus, mask in (("f5", "00000000,ffff0000,00000000,00000000"),
                          ("d5", "0000ffff,00000000,00000000,00000000")):
            path = self.root / f"0000:{bus}:00.0"
            path.mkdir()
            (path / "local_cpus").write_text(mask + "\n")
        self.assertEqual(matrix.local_cpu_mask("6,7", buses, set(range(128)), self.root),
                         ((1 << 32) - 1) << 80)
        self.assertEqual(matrix.local_cpu_mask("7,6", buses, {0, 81, 97, 112}, self.root),
                         (1 << 81) | (1 << 97))
        for table, allowed in ((buses, {81}), (buses + buses, range(128)),
                               (buses.replace("d5", "f5"), range(128)),
                               (buses.replace("HCU[6]", "HCU[5]"), range(128))):
            with self.assertRaises(ValueError):
                matrix.local_cpu_mask("6,7", table, allowed, self.root)
        (self.root / "0000:d5:00.0/local_cpus").write_text("0x1,broken")
        with self.assertRaises(ValueError):
            matrix.local_cpu_mask("6,7", buses, range(128), self.root)

    def test_unavailable_topology_preserves_the_announced_reservation(self):
        with patch.object(matrix.shutil, "which", return_value=None):
            self.assertEqual(matrix.preload_affinity("6,7")[0], [])
        with patch.object(matrix.shutil, "which", return_value="/usr/bin/taskset"), \
                patch.object(os, "sched_getaffinity", create=True, return_value={0, 1}), \
                patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("rocm-smi", 15)):
            prefix, reason = matrix.preload_affinity("6,7")
            self.assertEqual(prefix, [])
            self.assertIn("inherit", reason)

    def test_only_tp2_gets_cpu_binding_and_its_failure_still_fails_matrix(self):
        out = self.root / "matrix"
        argv = ["matrix", "--out", str(out), "--devices", "1,3,4,5", "--up-tree", str(self.root)]
        with patch.object(sys, "argv", argv), patch.dict(os.environ, {}, clear=True), \
                patch.object(subprocess, "run"), patch.object(subprocess, "Popen") as spawn, \
                patch.object(matrix, "preload_affinity", return_value=(["taskset", "0xc"], "0xc")) as affinity:
            spawn.return_value.wait.return_value = 1
            self.assertEqual(matrix.main(), 1)
        affinity.assert_called_once_with("4,5")
        self.assertEqual(spawn.call_count, 3)
        for launch in spawn.call_args_list:
            mask = launch.kwargs["env"]["HIP_VISIBLE_DEVICES"]
            self.assertEqual(launch.kwargs["env"]["CUDA_VISIBLE_DEVICES"], mask)
            prefix = ["taskset", "0xc"] if mask == "4,5" else []
            self.assertEqual(launch.args[0][:len(prefix)+3],
                             prefix + [sys.executable, "-m", "tools.vllm_upstream_gate"])
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["preload_cpu_affinity"], "0xc")
        self.assertEqual(summary["items"]["preload-tp2"], "FAIL")
