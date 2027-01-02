# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU regression checks for the paired TP2 G5 evidence chain."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ci import vllm_g5_report as gate
from tools import vllm_model_suite as suite

CAPTURE = "Graph capturing finished in 2 secs\n"
TABLE = ("- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n"
         "| 1 | 1 | 0 | FULL | 6 |\n| 5 | 8 | 3 | PIECEWISE | 2 |\n")
WORKER = ("(Worker_TP0_EP0 pid=17) INFO 12-28 08:01:00 [vllm_graph_worker.py:46] "
          "HCU worker dispatch dp=0 rank=0 - Mode: FULL_AND_PIECEWISE **CUDAGraph Stats:** ")
RUST_TABLE = (WORKER + "| 5 | 8 | 3 | PIECEWISE | 1 |\n" +
              WORKER + "| 4 | 4 | 0 | FULL | 1 |\n") * 2


class PairedGate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calls = []
        self.drift = False
        self.plugin = {"__init__.py": "a"*64, "attention/flash_attn.py": "b"*64}

    def launch(self, case, root, out, *, devices, startup_timeout):
        self.assertEqual(devices, [2, 3])
        self.assertTrue(case["verify_graphs"] and case["probe_logprobs"])
        self.assertEqual(case["kv_cache_dtype"], "fp8")
        self.calls.append((case["id"], case["eager"]))
        kv = gate.LANES[self.arch][0]
        case = dict(case, kv_cache_dtype=kv)
        name = case["_graph_services"]["eager" if case["eager"] else "graph"]
        model = str(root / case["path"])
        cmd = suite.server_argv(case, model, 8000, name)
        self.assertNotIn("--max-num-seqs", cmd)
        frontend = "rust" if case["rust"] else "python"
        leaf = "mla_attn.mla_attn" if case["attention_backend"] == "FLASHMLA" else "attn"
        ep = case.get("enable_expert_parallel", False)
        worker = "Worker_TP0_EP0" if ep else "Worker_TP0"
        log = (f"Frontend selection: frontend={frontend}\n"
               f"[startup.py:96] non-default args: {{'tensor_parallel_size': 2, 'enable_expert_parallel': {ep}}}\n"
               "(EngineCore pid=12) INFO 12-28 08:00:00 [core.py:162] "
               f"Initializing a V1 LLM engine (v0.36.0+dtk) with config: model={model!r}, tensor_parallel_size=2, "
               "pipeline_parallel_size=1, data_parallel_size=1, decode_context_parallel_size=1, "
               f"served_model_name={name}, "
               f"enforce_eager={case['eager']}, dtype=torch.bfloat16, kv_cache_dtype={kv}, "
               "speculative_config=SpeculativeConfig(method='mtp', num_spec_tokens=3)\n"
               f"({worker} pid=17) INFO attention | 36 | {case['attention_backend']} [kv_cache={kv}] | "
               f"model.layers.[0-35].self_attn.{leaf}\n")
        if case["rust"]:
            log += "Launching Rust frontend\n"
        record = dict(id=case["id"], devices=devices, workers=2, tp=2, model_path=model, model_config_sha256="a"*64,
                      graph_services=case["_graph_services"], served_model_name=name, command=cmd,
                      architectures=[self.arch]*2, requested_kv_cache_dtype="fp8",
                      kv_cache_dtype=kv, fp8_weights=False, weight_format=case["expected_weight_format"],
                      rust_requested=case["rust"], enable_expert_parallel=case.get("enable_expert_parallel", False),
                      runtime=suite.runtime_evidence(case, log, {}), sampling=suite.sampling_expectations(),
                      batch_invariance_env={},
                      gates=dict.fromkeys((*suite.GATES, "sampling", "probe-logprobs"), "PASS"), verdict="PASS",
                      responses={g: {"usage": {"prompt_tokens": 9}, "choices": ["ok"]} for g in suite.GATES[1:]})
        if case.get("mtp"):
            record["gates"]["MTP"] = "PASS"
            record["speculation"] = dict(drafts=3, draft_tokens=9, accepted_tokens=3,
                                         accepted_by_position=[2, 1, 0], verified_by_position=[3, 3, 3])
        if not case["eager"]:
            table = RUST_TABLE if case["rust"] else TABLE
            log += CAPTURE + table
            before = log.encode()
            log += table
            record["probe_graph_window"] = suite.probe_graph_window(before, log.encode())
            record["graphs"] = suite.graph_evidence(log)
            record["gates"]["G5-graph"] = "PASS"
            log += table  # logprob replay must not count as another original request
        texts = [" 3", " 9\n" if self.drift and len(self.calls) == 2 else " 9."]
        rows = [dict(prompt=prompt, model=name, finish_reason="stop",
                     usage=dict(prompt_tokens=5, completion_tokens=1, total_tokens=6))
                for prompt in suite.GRAPH_PROMPTS]
        record.update(graph_probes=texts, probe_receipts=dict(original=rows, replay=rows),
                      probe_logprobs=[[dict(token=t, logprob=-1,
                                            top_logprobs={t: -1, "b": -2, "c": -3, "d": -4, "e": -5})]
                                      for t in texts])
        out.mkdir(parents=True)
        (out / "server.log").write_bytes(log.encode())
        suite.write_json(out / "result.json", record)
        return record

    def execute(self, arch, *, mask="2,3", observed=None, plugin="0.36.0"):
        self.arch = arch
        out = self.root / arch
        versions = {"vllm": "0.36.0+dtk", "hcu-adapter": "0.4", "torch": "2", "hcu-vllm-das-plugin": plugin}
        def version(name):
            if versions[name] is None:
                raise suite.importlib.metadata.PackageNotFoundError(name)
            return versions[name]

        with patch.object(gate, "_plugin_sources", return_value=self.plugin), \
                patch.object(suite, "_device_arches", return_value=observed or [arch]*2), \
                patch.object(suite, "run_case", side_effect=self.launch), \
                patch.object(suite.importlib.metadata, "version", side_effect=version), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = gate.main(["--arch", arch, "--devices", mask, "--model-root", str(self.root), "--out", str(out)])
        return rc, out

    def test_both_architectures_all_arms_and_explicit_only(self):
        cases = suite.load_models(gate.MANIFEST)
        self.assertEqual(suite.select_models(cases, []), ["q3-fp8", "glm53-sparse"])
        for arch, (dtype, ids) in gate.LANES.items():
            self.calls.clear()
            rc, out = self.execute(arch)
            report = gate.verify_report(out, arch, "2,3")
            self.assertEqual(rc, 0, report)
            self.assertEqual(report["kv_cache_dtype"], dtype)
            self.assertEqual(self.calls, [(mid, eager) for mid in ids for eager in (True, False)])
            self.assertEqual([row["id"] for row in report["cases"]], list(ids))
            for row in report["cases"]:
                self.assertEqual(row["probe_graph_window"]["dispatches"]["PIECEWISE"], 2)
                self.assertEqual(row["dispatches"]["PIECEWISE"], 4)

    def test_engine_config_is_unique_and_not_a_draft_field(self):
        _, out = self.execute("gfx936")
        path = out / "paired" / gate.LANES["gfx936"][1][0] / "eager" / "server.log"
        log = path.read_bytes()
        startup = next(line for line in log.splitlines(keepends=True) if b"Initializing a V1" in line)
        for changed in (startup * 2, startup.replace(b"tensor_parallel_size=", b"draft_tensor_parallel_size="),
                        startup.replace(b"enforce_eager=True", b"enforce_eager=False, enforce_eager=True")):
            with self.subTest(line=changed), self.assertRaises(ValueError):
                path.write_bytes(log.replace(startup, changed))
                gate.verify_report(out, "gfx936", "2,3")

    def test_homogeneous_kv_rejects_a_single_auto_target_layer(self):
        for arch, (kv, ids) in gate.LANES.items():
            rc, out = self.execute(arch)
            self.assertEqual(rc, 0)
            for mid in ids:
                path = out / "paired" / mid / "eager" / "server.log"
                log = path.read_bytes()
                row = next(line for line in log.splitlines(keepends=True) if b"attention |" in line)
                quantized = row.replace(b"36 |", b"35 |").replace(b"[0-35]", b"[0-34]")
                auto = row.replace(b"36 |", b"1 |").replace(b"[0-35]", b"35")
                auto = auto.replace(f" [kv_cache={kv}]".encode(), b"")
                path.write_bytes(log.replace(row, quantized + auto))
            report = gate._collect(out, arch, [2, 3])
            for row in report["cases"]:
                with self.subTest(model=row["id"]):
                    self.assertEqual(row["verdict"], "FAIL")
                    self.assertIn(f"expected KV {kv}, observed auto", row["error"])

    def test_probe_window_rejects_warmup_and_replay_pollution(self):
        _, out = self.execute("gfx936")
        record = out / "paired" / gate.LANES["gfx936"][1][0] / "default"
        result = json.loads((record / "result.json").read_text())
        raw = (record / "server.log").read_bytes()
        window = result["probe_graph_window"]
        start = window["start_byte"]
        for rows in (TABLE * 2, TABLE.replace("5 | 8 | 3", "6 | 8 | 2"),
                     TABLE.split("| 5")[0], RUST_TABLE.replace("_EP0", "")):
            adjusted = raw[:start] + rows.encode()
            result["probe_graph_window"] = suite.probe_graph_window(raw[:start], adjusted)
            (record / "server.log").write_bytes(adjusted + TABLE.encode())
            suite.write_json(record / "result.json", result)
            with self.subTest(rows=rows):
                report = gate._collect(out, "gfx936", [2, 3])
                self.assertEqual(report["verdict"], "FAIL")
                self.assertIn("probe", report["cases"][0]["error"])

    def test_recheck_reads_bytes_and_ignores_later_replay(self):
        before = ("测试\r\n" + CAPTURE + TABLE).encode()
        after = before + TABLE.encode()
        w = suite.probe_graph_window(before, after)
        self.assertEqual(suite.recheck_probe_window(after + TABLE.encode(), w), w)
        for update in (dict(start_byte=True), dict(end_byte=len(after)+1), dict(sha256="a"*64),
                       dict(batches=[]), dict(start_byte=len(after))):
            with self.subTest(update=update), self.assertRaises(suite.SuiteError):
                suite.recheck_probe_window(after, dict(w, **update))
        with self.assertRaises(suite.SuiteError):
            suite.probe_graph_window(before, before + CAPTURE.encode() + TABLE.encode())
        with self.assertRaises(suite.SuiteError):
            suite.probe_graph_window(before, after[1:])
        with self.assertRaises(suite.SuiteError):
            suite.recheck_probe_window(after.replace(b"FULL | 6", b"FULL | 9"), w)

    def test_wait_for_python_interval_only(self):
        path = self.root / "server.log"
        path.write_bytes(b"original")
        with patch.dict(suite.os.environ, VLLM_LOG_STATS_INTERVAL="2.5"), \
                patch.object(suite.time, "sleep") as pause:
            self.assertEqual(suite._probe_snapshot(path, worker_dispatch=True), b"original")
            pause.assert_not_called()
            self.assertEqual(suite._probe_snapshot(path, worker_dispatch=False), b"original")
            pause.assert_called_once_with(3.5)

    def test_single_arm_pass_does_not_hide_token_difference_or_skip_next_case(self):
        self.drift = True
        rc, out = self.execute("gfx936")
        self.assertEqual(rc, 1)
        report = gate.verify_report(out, "gfx936", "2,3")
        self.assertEqual([row["verdict"] for row in report["cases"]], ["FAIL", "PASS"])
        self.assertEqual(report["cases"][0]["gates"]["G5-graph"], "FAIL")
        self.assertTrue(report["cases"][0]["token_differences"])

    def test_wrong_hardware_and_stale_directory_do_not_launch(self):
        for index, mask in enumerate(("2,2", "2", "2,3,4", "2,3")):
            with self.subTest(mask=mask):
                self.root /= str(index)
                rc, _ = self.execute("gfx936", mask=mask, observed=["gfx936", "gfx938"])
                self.assertEqual(rc, 1)
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.execute("gfx936")
        self.assertFalse(self.calls)

    def test_recheck_rejects_stale_summary_and_substitutions(self):
        rc, out = self.execute("gfx938")
        self.assertEqual(rc, 0)
        record = out / "paired" / gate.LANES["gfx938"][1][1] / "default"
        original = json.loads((record / "result.json").read_text())
        # Matching diagnostic arms must not pass as the default graph gate.
        for flags in (None, {"FA_BATCH_INVARIANCE_ENABLE": "1"}, {"VLLM_BATCH_INVARIANT": "1"}, {}):
            for arm in ("eager", "default"):
                path = record.parent / arm / "result.json"
                run = json.loads(path.read_text())
                if flags is None:
                    del run["batch_invariance_env"]
                else:
                    run["batch_invariance_env"] = flags
                suite.write_json(path, run)
            if flags != {}:
                with self.subTest(flags=flags), self.assertRaises(ValueError):
                    gate.verify_report(out, "gfx938", "2,3")
        for mutation in ({"devices": [1, 2]}, {"architectures": ["gfx938", "gfx936"]},
                         {"kv_cache_dtype": "fp8_e5m2"}, {"weight_format": "fp8"},
                         {"command": original["command"] + ["--performance-mode", "interactivity"]},
                         {"speculation": dict(original["speculation"], accepted_tokens=0)},
                         {"speculation": dict(original["speculation"], accepted_by_position=[1, 2, 0])},
                         {"speculation": dict(original["speculation"], verified_by_position=[3, 3, 0])},
                         {"speculation": dict(original["speculation"], verified_by_position=[3, 3, 3.0])},
                         {"probe_receipts": None}, {"sampling": []}, {"rust_requested": False}):
            suite.write_json(record / "result.json", dict(original, **mutation))
            with self.subTest(key=next(iter(mutation))), self.assertRaises(ValueError):
                gate.verify_report(out, "gfx938", "2,3")
        suite.write_json(record / "result.json", original)
        log = (record / "server.log").read_text()
        for text in ("FLASHMLA", "PIECEWISE", "Launching Rust frontend", "v0.36.0+dtk", original["served_model_name"]):
            (record / "server.log").write_text(log.replace(text, "wrong"))
            with self.subTest(text=text), self.assertRaises(ValueError):
                gate.verify_report(out, "gfx938", "2,3")
        (record / "server.log").write_text(log)
        (record / "result.json").unlink()
        with self.assertRaises(ValueError):
            gate.verify_report(out, "gfx938", "2,3")

    def test_release_target_follows_line_card_and_rejects_missing_target(self):
        from tools import vllm_runtime_versions as runtime

        with tempfile.TemporaryDirectory() as root:
            line = Path(root) / "line_card.json"
            packages = {"vllm": "0.37.0+dtk2610", runtime.PLUGIN: "0.37.0"}
            with patch.object(runtime, "LINE_CARD", line):
                line.write_text(json.dumps({"targets": {"vllm": {"version": "0.37.0"}}}))
                runtime.check_versions(packages, require_plugin=True)
                with self.assertRaisesRegex(ValueError, "vllm"):
                    runtime.check_versions(dict(packages, vllm="0.36.0"), require_plugin=True)
                with self.assertRaisesRegex(ValueError, runtime.PLUGIN):
                    runtime.check_versions({"vllm": "0.37.0"}, require_plugin=True)
                line.write_text("{}")
                with self.assertRaises(KeyError):
                    runtime.check_versions(packages, require_plugin=True)

    def test_missing_or_stale_plugin_fails_before_model_load(self):
        for arch, version in (("gfx936", None), ("gfx938", "0.33.0")):
            rc, out = self.execute(arch, plugin=version)
            self.assertEqual(rc, 1)
            self.assertIn("hcu-vllm-das-plugin", json.loads((out / "g5.json").read_text())["error"])
        self.assertFalse(self.calls)

    def test_binary_looking_alias_preserves_exact_engine_identity(self):
        alias = "ci-q3-w8a8-tp2-triton-0b3dd860c17b4e76b9bc862121e9e2db"
        log = ("Initializing a V1 LLM engine (v0.36.0) with config: model='path', "
               f"served_model_name={alias}, tensor_parallel_size=2, enforce_eager=False")
        case = {"tp": 2, "eager": False}
        suite.paired_engine_config(log, case, "path", alias)
        for bad in (log.replace("0b3d", "0b4d"), log + ", served_model_name=other",
                    log + ", enforce_eager=True"):
            with self.subTest(log=bad), self.assertRaises(suite.SuiteError):
                suite.paired_engine_config(bad, case, "path", alias)

    def test_same_package_version_different_plugin_source(self):
        rc, out = self.execute("gfx936")
        self.assertEqual(rc, 0)
        report = gate.verify_report(out, "gfx936", "2,3")
        self.assertEqual(report["plugin_python"]["files"], 2)
        self.assertEqual(report["plugin_python"], gate._plugin_digest(dict(reversed(self.plugin.items()))))
        self.plugin["attention/flash_attn.py"] = "c"*64
        suite.write_json(out / "paired/plugin-python.json", self.plugin)
        with self.assertRaises(ValueError):
            gate.verify_report(out, "gfx936", "2,3")
