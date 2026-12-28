# SPDX-License-Identifier: Apache-2.0
"""Package the same measured cases as the offline gate, including failures."""

from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import shlex
import tempfile
import unittest

from test_ci_vllm_pd_report import ADAPTER, CORE, PLUGIN, TOOLS, _pair
from tools import vllm_pd_bundle as bundle


class TestPDBundle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pd, self.ev = _pair()
        self.pd["prefill"]["command"] += " --port 12121"
        self.pd["decode"]["command"] = shlex.split(self.pd["decode"]["command"]) + ["--port=12122"]
        self.tool = dict(self.pd["probe"]["tools"][0], tool_choice="auto")

    def package(self, *, out="out", mode="FULL_AND_PIECEWISE", extra=(), rc=0):
        def save(name, value):
            path = self.root / (name + ".json")
            path.write_bytes(json.dumps(value, indent=3).encode() + b"\r\n")
            return str(path)

        dest = self.root / out
        argv = ["--prefill", save("p", self.pd["prefill"]), "--decode", save("d", self.pd["decode"]),
                "--direct", save("direct", self.pd["probe"]["probe"]), "--evalscope", save("eval", self.ev),
                "--tools", save("first", self.tool), save("second", dict(self.tool, reasoning_chars=47)),
                "--model", "weights", "--arch", "gfx938", "--hca", "nic", "nic", "--adapter", ADAPTER,
                "--adapter-tools", TOOLS, "--plugin", PLUGIN, "--core", CORE, "--expected-graph-mode", mode,
                "--out", str(dest), *extra]
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(bundle.main(argv), rc, output.getvalue())
        self.assertEqual(json.loads(output.getvalue())["verdict"], "PASS" if rc == 0 else "FAIL")
        return dest

    def test_paired_gate_checks_original_bytes_and_optional_port_binding(self):
        dest = self.package(extra=["--ports", "12121", "12122"])
        pd, = dest.glob("*-PD*.json")
        evaluation, = dest.glob("EvalScope-*.json")
        self.assertEqual(set(dest.iterdir()), {pd, evaluation})
        record = json.loads(pd.read_bytes())
        raw = (self.root / "eval.json").read_bytes()
        self.assertEqual(evaluation.read_bytes(), raw)
        self.assertEqual(record["humaneval_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(record["topology"]["ports"], [12121, 12122])
        for side in ("prefill", "decode"):
            self.assertEqual(record[side], self.pd[side])
        self.assertEqual(record["probe"]["tools"][1]["reasoning_chars"], 47)
        self.assertEqual(record["graphs"], {"isolated_humaneval": self.ev["graphs"]})

    def test_failed_reports_keep_measured_graph_mode_and_node_revisions(self):
        self.pd["decode"]["runtime"]["plugin"] = "0" * 40
        dest = self.package(rc=1)
        record = json.loads(next(dest.glob("*-PD*.json")).read_bytes())
        self.assertEqual(record["decode"], self.pd["decode"])
        self.pd["decode"]["runtime"]["plugin"] = PLUGIN
        dest = self.package(out="wrong-mode", mode="PIECEWISE", rc=1)
        record = json.loads(next(dest.glob("*-PD*.json")).read_bytes())
        self.assertEqual(record["topology"]["decode"], "DP8 EP8 DSpark5 FULL_AND_PIECEWISE")
        self.ev["graphs"]["verdict"] = "FAIL"
        dest = self.package(out="failed-graph", rc=1)
        self.assertEqual(json.loads(next(dest.glob("EvalScope-*.json")).read_bytes()), self.ev)

    def test_controlled_capture_requires_an_independent_expectation(self):
        self.pd["decode"]["command"].extend(["-cc", '{"max_decode_cudagraph_capture_tokens":12}'])
        self.package(out="default", rc=1)
        self.package(out="control", extra=["--capture-tokens", "12"])

    def test_do_not_fill_in_missing_or_contradictory_node_identity(self):
        node = self.pd["prefill"]
        node["architecture"] = "gfx936"
        self.assertFalse(self.package(rc=1).exists())
        del node["architecture"]
        node["adapter_tools"] = ADAPTER
        self.assertFalse(self.package(rc=1).exists())
        del node["adapter_tools"]
        del self.pd["decode"]["runtime"]
        dest = self.package(rc=1)
        record = json.loads(next(dest.glob("*-PD*.json")).read_bytes())
        self.assertNotIn("runtime", record["decode"])

    def test_never_reuse_an_output_directory_or_change_original_inputs(self):
        self.root.joinpath("empty").mkdir()
        self.package(out="empty", rc=1)
        dest = self.package()
        before = {p: p.read_bytes() for p in dest.iterdir()}
        self.ev["passed"] = 0
        self.package(rc=1)
        self.assertEqual(before, {p: p.read_bytes() for p in dest.iterdir()})

    def test_wrong_port_hca_and_bad_probe_do_not_create_qualifying_pairs(self):
        first = str(self.root / "first.json")
        self.assertFalse(self.package(extra=["--tools", first, first], rc=1).exists())
        self.assertFalse(self.package(extra=["--ports", "12122", "12121"], rc=1).exists())
        self.pd["decode"]["command"] = [x.replace('"nic"', '"other"') for x in self.pd["decode"]["command"]]
        self.assertFalse(self.package(rc=1).exists())
        self.pd["decode"]["command"] = [x.replace('"other"', '"nic"') for x in self.pd["decode"]["command"]]
        self.tool["tool_ok"] = False
        self.assertFalse(self.package(rc=1).exists())
