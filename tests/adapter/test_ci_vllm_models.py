# SPDX-License-Identifier: Apache-2.0
"""No model/GPU dependencies: exercise HTTP validation and owned processes."""
import json
import os
from pathlib import Path
import socket
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from tools import vllm_model_suite as suite


def _read_pid(path):
    """The pid written to ``path``, or None while the file is absent or still empty: the
    child creates the file before it writes, and the PR job of #388 (2026-12-19) read it
    in between."""
    try:
        text = path.read_text().strip()
    except FileNotFoundError:
        return None
    return int(text) if text else None


def _task_gone_or_zombie(stat):
    """True once the task behind a /proc/<pid>/stat is gone or a zombie. procfs answers a
    read with ESRCH when the task is reaped between stat() and read(): the task being gone,
    not a failed probe."""
    try:
        fields = stat.read_text().split() if stat.exists() else []
    except (FileNotFoundError, ProcessLookupError):
        return True
    return not fields or fields[2] == "Z"


class ModelSuiteTests(unittest.TestCase):
    def test_checkpoint_io_is_exclusive_and_does_not_disable_graphs(self):
        for loading in suite.WEIGHT_LOADING:
            with self.subTest(loading=loading):
                cmd = suite.server_argv(dict(tp=1, weight_loading=loading,
                                             linear_backend="boltops"), "/m", 1234, "m")
                self.assertNotIn("--enforce-eager", cmd)
                self.assertEqual(cmd[cmd.index("--linear-backend")+1], "boltops")
                mt, strategy = "--model-loader-extra-config", "--safetensors-load-strategy"
                self.assertEqual(mt in cmd, loading == "multithread")
                self.assertEqual(strategy in cmd, loading in ("eager", "lazy", "prefetch"))
                if mt in cmd:
                    self.assertEqual(json.loads(cmd[cmd.index(mt)+1]), {"enable_multithread_load": True})
                if strategy in cmd:
                    self.assertEqual(cmd[cmd.index(strategy)+1], loading)
        with self.assertRaises(suite.SuiteError):
            suite.server_argv(dict(tp=1, weight_loading="multithread+prefetch"), "/", 1, "m")

    def test_startup_metrics_distinguish_ranks_compile_and_incomplete_start(self):
        log = """Loading weights took 2.25 seconds
Loading weights took 1.2 seconds
Model loading took 12 GiB memory and 2.71 seconds
torch.compile took 1.7 s in total
Prefetching checkpoint files into page cache finished in 0.7s"""
        self.assertEqual(suite.startup_metrics(log, "prefetch", 8.1), {
            "requested": "prefetch", "observed": ["prefetch"], "weights_s": 2.25,
            "model_s": 2.71, "compile_s": 1.7, "ready_s": 8.1,
        })
        result = suite.startup_metrics("Multi-thread loading shards", "multithread", None)
        self.assertEqual(result["observed"], ["multithread"])
        self.assertIsNone(result["ready_s"])
        self.assertIsNone(result["weights_s"])


    def response(self, text="4", finish="stop", tokens=32):
        return {"choices": [{"message": {"content": text}, "finish_reason": finish}],
                "usage": {"prompt_tokens": tokens}}

    def test_kv_budget_is_explicit_and_positive(self):
        case = {"id": "small", "path": "small", "tp": 1}
        flag = "--kv-cache-memory-bytes"
        self.assertNotIn(flag, suite.server_argv(case, Path("small"), 8000, "probe"))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            for budget in (0, -1, True, "1024", 1.5, 8 << 30):
                case["kv_cache_memory_bytes"] = budget
                path.write_text(json.dumps({"schema_version": 1, "models": [case]}))
                if budget != 8 << 30:
                    with self.assertRaises(suite.SuiteError):
                        suite.load_models(path)
                else:
                    model, = suite.load_models(path)
                    cmd = suite.server_argv(model, Path("small"), 8000, "probe")
                    self.assertEqual(cmd[cmd.index(flag) + 1], str(budget))

    def test_parallel_manifest_admission_and_command(self):
        manifest = suite.DEFAULT_MANIFEST.with_name("vllm_parallel_models.json")
        cases = suite.load_models(manifest)
        self.assertEqual([case["id"] for case in cases], ["q3-32b-tp2", "q3-30b-a3b-ep2"])
        for case in cases:
            command = suite.server_argv(case, Path("/models/test"), 8000, "probe")
            self.assertEqual(command[command.index("--tensor-parallel-size") + 1], "2")
            self.assertEqual("--enable-expert-parallel" in command, case["id"].endswith("ep2"))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            for value, tp in ((True, 1), ("false", 2), (1, 2), (False, True)):
                bad = dict(cases[1], tp=tp, enable_expert_parallel=value)
                path.write_text(json.dumps({"schema_version": 1, "models": [bad]}))
                with self.assertRaises(suite.SuiteError):
                    suite.load_models(path)
        with self.assertRaises(SystemExit):
            suite.main(["--devices", "0,00", "--manifest", str(manifest)])

    def test_v036_matrix_rank_count_and_cli(self):
        manifest = suite.DEFAULT_MANIFEST.with_name("vllm_hcu_v036.json")
        cases = suite.load_models(manifest)
        self.assertEqual([suite.worker_count(c) for c in cases], [1, 1, 2, 1, 2, 2, 2, 2, 2, 1, 1])
        by_id = {case["id"]: case for case in cases}
        for axis in ("pcp", "dcp"):
            name = f"{axis}2-ep-mtp3"
            self.assertEqual(by_id[name]["attention_backend"], "TRITON_MLA")
            self.assertEqual(by_id[name + "-flashmla"], dict(
                by_id[name], id=name + "-flashmla", attention_backend="FLASHMLA"))
        for case in cases:
            cmd = suite.server_argv(case, "local", 8000, "test")
            self.assertNotIn("--compilation-config", cmd)
            self.assertEqual("--enforce-eager" in cmd, bool(case.get("eager")))
            self.assertEqual("--enable-expert-parallel" in cmd, bool(case.get("enable_expert_parallel")))
            if case.get("pcp") or case.get("dcp"):
                self.assertNotIn("--enforce-eager", cmd)
                self.assertNotIn("--no-async-scheduling", cmd)
                repeated = suite.server_argv(dict(case, no_async_scheduling=True),
                                             "local", 8000, "test")
                repeated.remove("--no-async-scheduling")
                self.assertEqual(repeated, cmd)
            if case["id"] == "pp2-mtp3":
                self.assertEqual(cmd[cmd.index("--pipeline-parallel-size") + 1], "2")
                self.assertNotIn("--tensor-parallel-size", cmd)
                self.assertNotIn("--enable-expert-parallel", cmd)
                self.assertNotIn("--enforce-eager", cmd)
                self.assertEqual(case["mtp"], 3)
            if case.get("mtp"):
                spec = json.loads(cmd[cmd.index("--speculative-config") + 1])
                self.assertEqual(spec, {"method": "mtp", "num_speculative_tokens": 3})
                self.assertIn("--attention-backend", cmd)
        self.assertEqual(suite.worker_count({"tp": 4, "dcp": 2}), 4)

    def test_rust_must_launch_and_match_its_request(self):
        selection = "Frontend selection: frontend=rust mode=forced"
        for text in ("--rust", selection, "Frontend selection: frontend=python"):
            with self.assertRaises(suite.SuiteError):
                suite.runtime_evidence({"rust": True}, text, {})
        self.assertEqual(suite.runtime_evidence({"rust": True},
                         selection + "\nLaunching Rust frontend", {}), {"frontend": "rust"})

    def test_pair_rejects_missing_wrong_or_mismatched_frontend_evidence(self):
        def result(frontend):
            return dict(runtime={"frontend": frontend}, gates=dict.fromkeys(suite.GATES, "PASS"),
                        model_config_sha256="same", verdict="PASS",
                        responses={g: {"usage": {"prompt_tokens": 20}, "choices": [frontend]}
                                   for g in suite.GATES[1:]})
        first, second = result("python"), result("rust")
        self.assertEqual(suite.compare_frontends(first, second)["verdict"], "PASS")
        left = dict(first, architectures=["gfx936"], devices=[4], kv_cache_dtype="fp8_e5m2")
        right = dict(second, architectures=["gfx936"], devices=[4], kv_cache_dtype="fp8_e5m2")
        self.assertEqual(suite.compare_frontends(left, right)["verdict"], "PASS")
        for delta in ({"architectures": ["gfx938"]}, {"devices": [0]}, {"kv_cache_dtype": "fp8_e4m3"}):
            self.assertEqual(suite.compare_frontends(left, dict(right, **delta))["verdict"], "FAIL")
        for gate in ("sampling", "MTP"):
            first["gates"][gate] = "PASS"
            self.assertEqual(suite.compare_frontends(first, second)["verdict"], "FAIL")
            second["gates"][gate] = "PASS"
            self.assertEqual(suite.compare_frontends(first, second)["gates"][gate], "PASS")
        for bad in (dict(second, runtime={}), first, dict(second, responses={}),
                    dict(second, model_config_sha256="other"), dict(second, verdict="FAIL")):
            self.assertEqual(suite.compare_frontends(first, bad)["verdict"], "FAIL")
        second["responses"]["G4-long"]["usage"]["prompt_tokens"] += 1
        self.assertEqual(suite.compare_frontends(first, second)["gates"]["G4-long"], "FAIL")

    def test_runtime_requires_backend_evidence(self):
        case = {"tp": 1, "numa_bind": True, "extensible_kv": True, "awq": True,
                "dtype": "half", "gpu_memory_utilization": 0.55}
        cmd = suite.server_argv(case, "local", 8000, "test")
        self.assertEqual(cmd[cmd.index("--dtype") + 1], "half")
        self.assertEqual(cmd[cmd.index("--gpu-memory-utilization") + 1], "0.55")
        self.assertIn("--numa-bind", cmd)
        self.assertIn("--enable-extensible-kv-cache", cmd)
        self.assertNotIn("--kv-cache-memory-bytes", cmd)
        config = {"quantization_config": {"quant_method": "awq", "bits": 4}}
        lines = ["Launching EngineCore subprocess with numactl --cpunodebind=3 --membind=3",
                 "Extended KV cache to 14,640 blocks (64.34 GiB).",
                 "linear    |   320 | TritonW4A16LinearKernel | model"]
        evidence = suite.runtime_evidence(case, "\n".join(lines), config)
        self.assertEqual(evidence, {"numa_cpu_nodes": "3", "numa_memory_nodes": "3",
                                   "extended_blocks": 14640, "triton_w4a16_layers": 320})
        for missing in [*lines, None]:
            with self.subTest(missing=missing), self.assertRaises(suite.SuiteError):
                suite.runtime_evidence(case, "\n".join(x for x in lines if x != missing),
                                       config if missing else {})

    def test_invalid_matrix_fails_before_serve(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            for opts in ({"extensible_kv": True, "kv_cache_memory_bytes": 1024},
                         {"numa_bind": "1"}, {"awq": 1}, {"dtype": "invalid"},
                         {"expected_dtype": "auto"}, {"expected_dtype": "bfloat16", "dtype": "half"},
                         {"max_model_len": 0}, {"max_model_len": -2}, {"max_model_len": True},
                         {"gpu_memory_utilization": True}, {"gpu_memory_utilization": 1.1},
                         {"pcp": True}, {"pp": 0}, {"dcp": 3}, {"mtp": -3},
                         {"pp": 4, "pcp": 2}, {"rust": "false"}, {"eager": 1},
                         {"no_async_scheduling": "false"},
                         {"moe_backend": "--port"}, {"attention_backend": "FAKE"},
                         {"attention_backend": "FLASHMLA_SPARSE", "kv_cache_dtype": "fp8_e5m2"}):
                case = {"id": "bad", "path": "local", "tp": 2, **opts}
                path.write_text(json.dumps({"schema_version": 1, "models": [case]}))
                with self.subTest(opts=opts), self.assertRaises(suite.SuiteError):
                    suite.load_models(path)

    def test_parallel_refuses_one_device_before_launch(self):
        case = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_parallel_models.json"))[1]
        with tempfile.TemporaryDirectory() as temp, patch.object(suite, "OwnedServer") as server:
            root = Path(temp)
            checkpoint = root / case["path"]
            checkpoint.mkdir(parents=True)
            (checkpoint / "config.json").write_text("{}")
            result = suite.run_case(case, root, root / "out", devices=[0])
            self.assertEqual(result["verdict"], "FAIL")
            self.assertIn("insufficient", result["error"])
            server.assert_not_called()

    def test_completion_rejects_errors_empty_truncated_and_reasoning_only(self):
        for response in ({"error": "bad"}, {}, self.response(""),
                         self.response("4", "length"),
                         {"choices": [{"message": {"reasoning_content": "4"}, "finish_reason": "stop"}]}):
            with self.subTest(response=response), self.assertRaises(suite.SuiteError):
                suite.completion_text(response)
        self.assertEqual(suite.completion_text(self.response()), "4")

    def test_truncation_reports_token_count_without_response_text(self):
        for count, expected in ((2048, "2048"), (None, "unknown"), (True, "unknown"),
                                (-1, "unknown"), ("private scratch", "unknown")):
            response = self.response("private scratch", "length")
            response["usage"] = {"completion_tokens": count}
            with self.subTest(count=count), patch.object(suite, "http_json", return_value=response):
                with self.assertRaises(suite.SuiteError) as caught:
                    suite.chat("base", "model", "prompt", thinking=True, max_tokens=2048)
                self.assertIn("finish_reason=length, completion_tokens=" + expected, str(caught.exception))
                self.assertNotIn("private scratch", str(caught.exception))

    def test_length_diagnostics_separate_reasoning_and_final_without_logging_text(self):
        cycle = "sensitive " * 220
        for message, reasoning, final in (
            ({"reasoning": cycle, "content": None}, "repeated_tail", "empty"),
            ({"reasoning_content": "sensitive", "content": cycle}, "present", "repeated_tail"),
            ({"reasoning": None, "reasoning_content": cycle, "content": "4"}, "repeated_tail", "present"),
            ({"reasoning": " " * 3000, "content": " "}, "empty", "empty"),
            ({"reasoning": cycle[:2047], "content": "sensitive"}, "present", "present"),
            ({"reasoning": 1, "content": {"text": cycle}}, "invalid", "invalid"),
            (None, "unknown", "unknown"),
        ):
            response = {"choices": [{"finish_reason": "length", "message": message}],
                        "usage": {"completion_tokens": 8192}}
            with self.subTest(reasoning=reasoning, final=final):
                with self.assertRaises(suite.SuiteError) as caught:
                    suite.completion_text(response)
                error = str(caught.exception)
                self.assertIn(f"completion_tokens=8192, reasoning={reasoning}, content={final}", error)
                self.assertNotIn("sensitive", error)
                with patch.object(suite, "http_json", return_value=response):
                    with self.assertRaises(suite.SuiteError):
                        suite.chat("base", "test", "prompt", thinking=False)

    def test_unrequested_reasoning_is_not_saved(self):
        response = self.response()
        response["choices"][0]["message"]["reasoning"] = "private scratch"
        response["choices"].append({"message": {"reasoning_content": "private scratch"}})
        with patch.object(suite, "http_json", return_value=response):
            result = suite.chat("base", "test", "sum")
        self.assertEqual(suite.completion_text(result), "4")
        self.assertNotIn("private scratch", json.dumps(result))

    def test_arithmetic_rejects_equations_explanations_and_truncation(self):
        for text in ("4", "4.", "4!"):
            self.assertTrue(suite.arithmetic_answer_ok(self.response(text)))
        for text in ("2 + 2 = 4", "The answer is 4.", "14", "4 because 2 + 2 = 4"):
            self.assertFalse(suite.arithmetic_answer_ok(self.response(text)))
        with self.assertRaises(suite.SuiteError):
            suite.arithmetic_answer_ok(self.response("4", "length"))

    def test_model_sampling_preserves_seed_and_does_not_override_checkpoint(self):
        for native in (True, False):
            with patch.object(suite, "http_json", return_value=self.response()) as http:
                suite.chat("base", "test", "sum", model_sampling=native)
                request = http.call_args.args[2]
                self.assertEqual(request["seed"], 0)
                self.assertEqual(request.get("temperature"), None if native else 0)
                self.assertEqual("temperature" in request, not native)
                self.assertFalse({"top_p", "top_k"} & request.keys())

    def test_graph_observation_preserves_core_defaults_across_model_manifests(self):
        for path in sorted(suite.DEFAULT_MANIFEST.parent.glob("vllm_*.json")):
            if "models" not in json.loads(path.read_text(encoding="utf-8")):
                continue
            for case in suite.load_models(path):
                with self.subTest(manifest=path.name, model=case["id"]):
                    # The graph arm of --compare-graphs clears the eager fixture flag.
                    native = dict(case, eager=False, verify_graphs=False)
                    observed = dict(native, verify_graphs=True)
                    args = (case["path"], 8000, "test")
                    cmd = suite.server_argv(native, *args)
                    graph = suite.server_argv(observed, *args)
                    self.assertEqual(graph.count("--cudagraph-metrics"), 1)
                    graph.remove("--cudagraph-metrics")
                    if case.get("rust"):
                        idx = graph.index("--worker-extension-cls")
                        del graph[idx:idx+2]
                    self.assertEqual(graph, cmd)
                    for flag in ("--enforce-eager", "--compilation-config", "--cudagraph-mode",
                                 "--mm-encoder-attn-backend"):
                        self.assertNotIn(flag, cmd)
                    self.assertEqual(cmd.count("--attention-backend"), int("attention_backend" in case))
                    self.assertEqual(cmd.count("--speculative-config"), int("mtp" in case))
                    if "mtp" in case:
                        spec = json.loads(cmd[cmd.index("--speculative-config") + 1])
                        self.assertEqual(spec, {"method": "mtp", "num_speculative_tokens": case["mtp"]})

    def test_q35_mtp_uses_native_sampling_and_reserves_fp8_for_explicit_runs(self):
        cases = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_q35_mtp_v036.json"))
        self.assertEqual([suite.worker_count(c) for c in cases], [2, 4, 2, 2, 2, 2])
        for case in cases:
            self.assertTrue(case["model_sampling"])
            self.assertEqual(case["mtp"], 3)
            self.assertTrue(case["enable_expert_parallel"])
            self.assertFalse(case.get("eager"))
        self.assertTrue(cases[-1]["explicit_only"])
        self.assertEqual(cases[-1]["expected_weight_format"], "fp8")
        flash = [c for c in cases if c.get("verify_mtp_attention")]
        self.assertEqual({c["path"] for c in flash},
                         {"Qwen3.5-35B-A3B", "Qwen3.5-35B-A3B-Channel-INT8-w8a8"})
        for case in flash:
            self.assertTrue(case["explicit_only"])
            cmd = suite.server_argv(case, "/model", 8000, "test")
            self.assertEqual(cmd[cmd.index("--attention-backend") + 1], "FLASH_ATTN")

    def test_mtp_attention_requires_target_and_draft_rows(self):
        case = dict(mtp=3, verify_mtp_attention=True, attention_backend="FLASH_ATTN")
        prefix = "(Worker_TP0_EP0 pid=17) INFO [utils.py:486]   attention | "
        visual = prefix + "27 | FLASH_ATTN | visual.blocks.[0-26].attn.attn\n"
        gdn = prefix + "30 | GDN_ATTN | language_model.model.layers.[0-38 (30)].linear_attn\n"
        target = prefix + "10 | FLASH_ATTN | language_model.model.layers.[3-39 (10)].self_attn.attn\n"
        draft = prefix + "1 | FLASH_ATTN | model.layers.[0].self_attn.attn\n"
        for log in ("", "--attention-backend FLASH_ATTN", visual + gdn, visual + draft,
                    target, target + draft.replace("FLASH_ATTN", "TRITON_ATTN"),
                    target.replace("FLASH_ATTN", "TRITON_ATTN") + draft,
                    target + draft + draft.replace("FLASH_ATTN", "TRITON_ATTN"),
                    target + draft.replace("pid=17", "pid=18")):
            with self.subTest(log=log), self.assertRaisesRegex(suite.SuiteError, "MTP attention"):
                suite.runtime_evidence(case, log, {})
        evidence = suite.runtime_evidence(case, visual + gdn + target + draft, {})
        self.assertEqual(evidence["mtp_attention"], {"target": "FLASH_ATTN", "draft": "FLASH_ATTN"})
        grouped = prefix + "37 | FLASH_ATTN | visual.blocks.[0-26].attn.attn, " + target.split("|")[-1].strip()
        self.assertEqual(suite.runtime_evidence(case, grouped + "\r\n" + gdn + draft, {}), evidence)
        for kv in ("fp8_e5m2", "fp8_e4m3"):
            tagged = (target + draft).replace("FLASH_ATTN", f"FLASH_ATTN [kv_cache={kv}]")
            self.assertEqual(suite.runtime_evidence(case, tagged, {}), evidence)
            single = tagged.replace("Worker_TP0_EP0", "EngineCore")
            self.assertEqual(suite.runtime_evidence(case, single, {}), evidence)
            for bad in (single.replace("pid=17", "pid=18", 1),
                        single.replace("EngineCore", "Worker_TP0_EP0", 1),
                        single.replace("EngineCore", "APIServer")):
                with self.assertRaisesRegex(suite.SuiteError, "MTP attention"):
                    suite.runtime_evidence(case, bad, {})
            with self.assertRaisesRegex(suite.SuiteError, "observed TRITON_ATTN"):
                suite.runtime_evidence(case, tagged.replace("FLASH_ATTN", "TRITON_ATTN", 1), {})
        self.assertNotIn("mtp_attention", suite.runtime_evidence({"mtp": 3}, visual, {}))

    def test_mtp_attention_needs_explicit_dense_backend_and_positive_width(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            for change in (dict(attention_backend="FLASH_ATTN"), dict(mtp=3),
                           dict(mtp=3, attention_backend="TRITON_MLA"), dict(verify_mtp_attention="yes")):
                model = dict(id="probe", path="local", tp=1, verify_mtp_attention=True)
                model.update(change)
                path.write_text(json.dumps({"schema_version": 1, "models": [model]}))
                with self.subTest(change=change), self.assertRaisesRegex(suite.SuiteError, "verify_mtp_attention"):
                    suite.load_models(path)

    def test_model_sampling_must_be_boolean(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            model = dict(id="probe", path="local", tp=1, model_sampling="false")
            path.write_text(json.dumps({"schema_version": 1, "models": [model]}))
            with self.assertRaisesRegex(suite.SuiteError, "model_sampling"):
                suite.load_models(path)

    def test_chat_budget_is_a_request_setting(self):
        cases = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_hcu_v036.json"))
        for case in cases:
            if case["id"] not in {"pp2", "rust-triton"}:
                continue
            self.assertEqual(case["chat_max_tokens"], 2048)
            cmd = suite.server_argv(case, "/model", 8000, "test")
            self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "qwen3")
            self.assertNotIn("--max-tokens", cmd)
        with patch.object(suite, "http_json", return_value=self.response()) as http:
            suite.chat("base", "test", "sum")
            self.assertEqual(http.call_args.args[2]["max_tokens"], 128)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            for n in (0, -1, 8192, True, 1.5, "2048"):
                model = dict(id="probe", path="local", tp=1, chat_max_tokens=n)
                path.write_text(json.dumps({"schema_version": 1, "models": [model]}))
                with self.subTest(budget=n), self.assertRaisesRegex(suite.SuiteError, "chat_max_tokens"):
                    suite.load_models(path)

    def test_chat_timeout_preserves_budget_seed_and_reasoning(self):
        for thinking, budget, timeout in (
            (False, 128, 120), (True, 128, 120), (False, 8192, 120), (True, 8192, 600)
        ):
            reply = self.response()
            if thinking:
                reply["choices"][0]["message"]["reasoning_content"] = "calculation"
            with self.subTest(thinking=thinking), patch.object(suite, "http_json", return_value=reply) as http:
                result = suite.chat("base", "test", "sum", thinking=thinking, max_tokens=budget)
                http.assert_called_once()
                self.assertEqual(http.call_args.kwargs["timeout"], timeout)
                payload = http.call_args.args[2]
                self.assertEqual((payload["seed"], payload["max_tokens"]), (0, budget))
                self.assertIs(payload["chat_template_kwargs"]["enable_thinking"], thinking)
                self.assertEqual(result["choices"][0]["message"], {"content": "4"})
        with patch.object(suite, "http_json", return_value=self.response()):
            with self.assertRaisesRegex(suite.SuiteError, "reasoning"):
                suite.chat("base", "test", "sum", thinking=True, max_tokens=8192)

    def test_long_gate_requires_real_prompt_token_count_and_needle(self):
        self.assertFalse(suite.long_answer_ok(self.response("BLUEBIRD42", tokens=12)))
        self.assertFalse(suite.long_answer_ok(self.response("wrong", tokens=3000)))
        self.assertTrue(suite.long_answer_ok(self.response("BLUEBIRD42", tokens=3000)))
        response = self.response("BLUEBIRD42")
        response["usage"] = None
        self.assertFalse(suite.long_answer_ok(response))

    def test_launch_is_vllm_serve_with_graph_and_owned_model_name(self):
        argv = suite.server_argv({"tp": 1}, Path("/models/qwen"), 49123, "ci-owned")
        self.assertEqual(argv[:2], ["vllm", "serve"])
        self.assertIn("--served-model-name", argv)
        self.assertIn("ci-owned", argv)
        self.assertNotIn("--enforce-eager", argv)
        self.assertNotIn("--compilation-config", argv)
        for eager in (False, True):
            cmd = suite.server_argv({"tp": 1, "verify_graphs": True, "eager": eager},
                                    "/models/qwen", 49123, "ci-owned")
            self.assertEqual("--enforce-eager" in cmd, eager)
            self.assertEqual("--cudagraph-metrics" in cmd, not eager)
            self.assertNotIn("--compilation-config", cmd)

    def test_serve_respects_core_defaults_and_explicit_overrides(self):
        basic = suite.server_argv({"tp": 1}, "model", 8888, "x")
        for flag in ("--trust-remote-code", "--enable-prefix-caching", "--tensor-parallel-size",
                     "--dtype", "--gpu-memory-utilization", "--max-num-batched-tokens",
                     "--compilation-config", "--enforce-eager", "--cudagraph-metrics"):
            self.assertNotIn(flag, basic)
        cmd = suite.server_argv({"tp": 4, "trust_remote_code": True}, "model", 8888, "x")
        self.assertIn("--trust-remote-code", cmd)
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "4")

    def test_cli_detects_shadowed_vllm_in_a_virtualenv(self):
        with tempfile.TemporaryDirectory() as prefix, patch.object(sys, "prefix", prefix):
            root = Path(prefix)
            package = root / "lib" / "vllm"
            package.mkdir(parents=True)
            init = package / "__init__.py"
            init.touch()
            binary = str(root / "bin/vllm")
            with patch.object(sys, "executable", str(root / "bin/python")), \
                    patch.object(suite.shutil, "which", return_value=binary), \
                    patch("sysconfig.get_path", return_value=str(package.parent)), \
                    patch("importlib.util.find_spec") as lookup:
                lookup.return_value.origin = "/system/vllm/__init__.py"
                with self.assertRaisesRegex(suite.SuiteError, "shadowed"):
                    suite.serve_entrypoint()
                lookup.return_value.origin = str(init)
                self.assertEqual(suite.serve_entrypoint(), binary)

    def test_copied_console_script_keeps_stale_interpreter(self):
        with tempfile.TemporaryDirectory() as prefix, patch.object(sys, "prefix", prefix):
            cli = Path(prefix) / "bin/vllm"
            cli.parent.mkdir()
            python = cli.with_name("python")
            with patch.object(sys, "executable", str(python)), \
                    patch.object(suite.shutil, "which", return_value=str(cli)), \
                    patch("sysconfig.get_path", return_value=prefix):
                cli.write_text(f"#!{prefix}/old/bin/python3.12\n")
                with self.assertRaisesRegex(suite.SuiteError, "interpreter"):
                    suite.serve_entrypoint()
                cli.write_text(f"#!{python}\n")
                self.assertEqual(suite.serve_entrypoint(), str(cli))

    def test_cli_must_belong_to_current_venv(self):
        with patch.object(sys, "prefix", "/env/new"), patch.object(sys, "base_prefix", "/base"), \
                patch.object(sys, "executable", "/env/new/bin/python"):
            with patch.object(suite.shutil, "which", return_value="/env/new/bin/vllm"):
                self.assertEqual(suite.serve_entrypoint(), str(Path("/env/new/bin/vllm").absolute()))
            for candidate in (None, "/env/old/bin/vllm"):
                with patch.object(suite.shutil, "which", return_value=candidate), self.assertRaises(suite.SuiteError):
                    suite.serve_entrypoint()

    def test_serve_uses_installed_entry_points_with_neutral_ci_parent(self):
        parent = {"HCU_ADAPTER_HOST": "none", "VLLM_PLUGINS": "none",
                  "VLLM_HCU_USE_CUSTOM_OPS": "0"}
        with patch.dict(os.environ, parent):
            server = suite.OwnedServer(["vllm", "serve", "local"], Path("unused"), {})
            self.assertNotIn("HCU_ADAPTER_HOST", server.env)
            self.assertNotIn("VLLM_PLUGINS", server.env)
            self.assertEqual(server.env["VLLM_HCU_USE_CUSTOM_OPS"], "0")
            self.assertEqual(os.environ["HCU_ADAPTER_HOST"], "none")
            self.assertEqual(os.environ["VLLM_PLUGINS"], "none")

    def test_pp_mtp_weight_pair_changes_only_the_checkpoint(self):
        path = suite.DEFAULT_MANIFEST.with_name("vllm_pp_mtp_v036.json")
        cases = suite.load_models(path)
        self.assertEqual(len(cases), 8)
        for case in cases:
            fmt = case["expected_weight_format"]
            variant = fmt + ("-rust" if case.get("rust") else "")
            self.assertEqual(case["id"], f"q36-{variant}-pp2-tp2-ep-mtp3")
        bf16, fp8 = cases[:2]
        self.assertNotEqual(bf16["path"], fp8["path"])
        self.assertEqual(suite.worker_count(bf16), 4)
        commands = [suite.server_argv(c, "/model", 8000, "test") for c in (bf16, fp8)]
        self.assertEqual(*commands)
        for arg in ("--pipeline-parallel-size", "--tensor-parallel-size"):
            self.assertEqual(commands[0][commands[0].index(arg) + 1], "2")
        self.assertIn("--enable-expert-parallel", commands[0])
        self.assertNotIn("--enforce-eager", commands[0])
        self.assertEqual(bf16["chat_max_tokens"], fp8["chat_max_tokens"])
        self.assertEqual(bf16["mtp"], 3)
        self.assertIn("--enable-auto-tool-choice", commands[0])
        self.assertEqual(commands[0][commands[0].index("--tool-call-parser") + 1], "qwen3_coder")
        self.assertNotIn("--presence-penalty", commands[0])

    def test_pp_mtp_standalone_rust_worker_can_import_probe(self):
        observer = ["--worker-extension-cls", "tools.vllm_graph_worker.GraphDispatchWorker"]
        root = str(Path(suite.__file__).resolve().parents[1])
        for extension in ([], observer, ["--worker-extension-cls", "other.Worker"]):
            command = ["vllm", "serve", "checkpoint", *extension]
            for original in ("", "vendor", os.pathsep.join([root, "vendor"])):
                server = suite.OwnedServer(command, "unused", {"PYTHONPATH": original})
                paths = server.env["PYTHONPATH"].split(os.pathsep)
                if extension == observer:
                    self.assertEqual(paths[0], root)
                    self.assertEqual(paths.count(root), 1)
                    self.assertNotIn("", paths)
                    if original:
                        self.assertIn("vendor", paths)
                else:
                    self.assertEqual(server.env["PYTHONPATH"], original)

    def test_pp_mtp_graph_observer_only_on_measured_rust_run(self):
        cases = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_pp_mtp_v036.json"))
        for case in cases:
            for eager in (True, False):
                cmd = suite.server_argv(dict(case, verify_graphs=True, eager=eager), "/model", 8000, "test")
                self.assertEqual("--cudagraph-metrics" in cmd, not eager)
                observe = not eager and case.get("rust", False)
                self.assertEqual("--worker-extension-cls" in cmd, observe)
                if observe:
                    self.assertEqual(cmd[cmd.index("--worker-extension-cls") + 1],
                                     "tools.vllm_graph_worker.GraphDispatchWorker")

    def test_pp_mtp_defaults_cannot_replace_model_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            for defaults in ([], {"id": "bad"}, {"path": "bad"}, {"expected_weight_format": "bad"}):
                path.write_text(json.dumps(dict(schema_version=1, defaults=defaults,
                                                models=[dict(id="test", path="checkpoint", tp=2)])))
                with self.subTest(defaults=defaults), self.assertRaises(suite.SuiteError):
                    suite.load_models(path)

    def test_weight_format_mislabeled_checkpoint_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            bf16 = [("layers.0.mlp.experts.0.down_proj.weight", "BF16")]
            with patch.object(suite, "_tensor_dtypes", return_value=bf16):
                self.assertFalse(suite.check_placement(root, {}, 4, expected="bf16"))
                with self.assertRaisesRegex(suite.SuiteError, "expected w4a8"):
                    suite.check_placement(root, {}, 4, expected="w4a8")
            with patch.object(suite, "_tensor_dtypes", return_value=bf16 + [("other.weight", "F8_E4M3")]):
                with self.assertRaisesRegex(suite.SuiteError, "FP8 present"):
                    suite.check_placement(root, {}, 4, expected="bf16")

    def test_weight_format_requires_matching_quantization_and_storage(self):
        group = {"weights": {"num_bits": 4, "type": "int"},
                 "input_activations": {"num_bits": 8, "type": "int"}}
        compressed = {"quant_method": "compressed-tensors", "config_groups": {"g": group}}
        for config, seen, expected in (
            ({}, {"BF16"}, "bf16"),
            ({}, {"F8_E4M3"}, "fp8"),
            ({"quantization_config": compressed}, {"packed:I32", "BF16"}, "w4a8"),
            ({"text_config": {"quantization_config": {"quant_method": "slimquant_w4a8"}}},
             {"I8", "BF16"}, "slimquant"),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(suite.expert_weight_format(config, seen), expected)
        for config, seen in (
            ({}, set()), ({}, {"BF16", "packed:I32"}), ({}, {"I8"}),
            ({"quantization_config": compressed}, {"BF16"}),
            ({"quantization_config": {"quant_method": "slimquant_w4a8"}}, {"packed:I32"}),
        ):
            with self.subTest(seen=seen), self.assertRaises(suite.SuiteError):
                suite.expert_weight_format(config, seen)
        group["weights"]["num_bits"] = 8
        with self.assertRaises(suite.SuiteError):
            suite.expert_weight_format({"quantization_config": compressed}, {"packed:I32"})

    def test_dense_bf16_requires_real_projection_headers_without_expert_fallback(self):
        from ci import vllm_kv_report as kv

        dense = [("model.layers.0.self_attn.q_proj.weight", "BF16"),
                 ("model.layers.0.mlp.down_proj.weight", "BF16"),
                 ("model.norm.weight", "BF16"), ("model.rotary_emb.inv_freq", "F32")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite.write_json(root / "config.json", {"torch_dtype": "bfloat16"})
            with patch.object(suite, "_tensor_dtypes", side_effect=lambda _: iter(dense)) as read:
                self.assertFalse(suite.has_fp8_weights(root, expected="bf16"))
                read.assert_called_once_with(root)
                self.assertEqual(kv._bf16_weights(root), 3)
            for extra, headers in (
                ({}, []), ({}, dense[2:]),
                ({"num_experts": 8}, dense),
                ({"text_config": {"n_routed_experts": 8}}, dense),
                ({"text_config": {"quantization_config": {"quant_method": "awq"}}}, dense),
                ({}, dense + [("linear.weight", "I8")]),
                ({}, dense + [("linear.weight_packed", "I32")]),
                ({}, dense + [("linear.qweight", "I32")]),
                ({}, dense + [("linear.weight_scale", "BF16")]),
                ({}, dense + [("other", "F8_E4M3")]),
            ):
                suite.write_json(root / "config.json", dict(extra, torch_dtype="bfloat16"))
                with self.subTest(config=extra, headers=headers), \
                        patch.object(suite, "_tensor_dtypes", side_effect=lambda _: iter(headers)):
                    with self.assertRaises(suite.SuiteError):
                        suite.has_fp8_weights(root, expected="bf16")
                    with self.assertRaises(suite.SuiteError):
                        kv._bf16_weights(root)

    def test_w8a8_requires_channel_int8_with_matching_scales_before_launch(self):
        weights = dict(type="int", num_bits=8, strategy="channel", dynamic=False, symmetric=True)
        inputs = dict(type="int", num_bits=8, strategy="token", dynamic=True, symmetric=True)
        group = dict(format="int-quantized", targets=["Linear"], weights=weights, input_activations=inputs)
        quant = dict(quant_method="compressed-tensors", format="int-quantized",
                     quantization_status="compressed", ignore=["lm_head"], config_groups={"g": group})
        layer = "model.layers.0.self_attn.q_proj"
        pair = [(layer + ".weight", "I8"), (layer + ".weight_scale", "BF16")]
        other = [("model.norm.weight", "BF16"), ("lm_head.weight", "BF16"), (layer + ".bias", "F32")]
        with tempfile.TemporaryDirectory() as tmp, patch.object(suite, "_device_arches") as probe:
            root = Path(tmp)
            manifest = root / "manifest.json"
            case = dict(id="int8", path="checkpoint", tp=1, expected_weight_format="w8a8")
            manifest.write_text(json.dumps(dict(schema_version=1, models=[case])))
            self.assertEqual(suite.load_models(manifest), [case])

            def check(declared, tensors, expected="w8a8"):
                (root / "config.json").write_text(json.dumps(declared))
                with patch.object(suite, "_tensor_dtypes", return_value=tensors):
                    return suite.check_placement(root, {}, 1, expected=expected)

            config = {"quantization_config": quant}
            self.assertFalse(check(config, other + pair))
            self.assertFalse(check({"text_config": config}, other + pair))
            projection = "model.layers.0.self_attn.o_proj"
            mixed = other + pair + [(projection + ".weight", "BF16")]
            declared = {"quantization_config": dict(quant, ignore=[projection, "lm_head"])}
            self.assertFalse(check(declared, mixed))
            for ignore, tensors in (
                (["lm_head"], mixed),
                ([projection, "lm_head"], other + pair),
                ([layer, "lm_head"], other + pair),
                ([projection, projection, "lm_head"], mixed),
                (["re:.*_proj", "lm_head"], mixed),
                ([None, "lm_head"], mixed),
                ([projection], mixed),
                ([projection, "lm_head"], other + pair + [(projection + ".weight", "I8"),
                                                          (projection + ".weight_scale", "BF16")]),
            ):
                with self.subTest(ignore=ignore, tensors=tensors), self.assertRaises(suite.SuiteError):
                    check({"quantization_config": dict(quant, ignore=ignore)}, tensors)
            int4 = dict(group, weights=dict(weights, num_bits=4), format="pack-quantized")
            for bad in (dict(quant, quant_method="other"), dict(quant, format="pack-quantized"),
                        dict(quant, quantization_status="frozen"), dict(quant, config_groups={}),
                        dict(quant, config_groups={"g": group, "experts": int4})):
                with self.subTest(bad=bad), self.assertRaises(suite.SuiteError):
                    check({"quantization_config": bad}, other + pair)
            for bad in (int4, dict(group, targets=["Embedding"]), dict(group, format="pack-quantized"),
                        dict(group, weights=dict(weights, strategy="tensor")),
                        dict(group, weights=dict(weights, symmetric=False)),
                        dict(group, input_activations=dict(inputs, dynamic=False)),
                        dict(group, input_activations=dict(inputs, type="float"))):
                with self.subTest(group=bad), self.assertRaises(suite.SuiteError):
                    check({"quantization_config": dict(quant, config_groups={"g": bad})}, pair)
            for bad in ([], pair[:1], pair[1:], [(pair[0][0], "U8"), pair[1]],
                        [pair[0], (pair[1][0], "F32")], [pair[0], ("wrong.weight_scale", "BF16")],
                        pair + [("layers.0.experts.1.down_proj.weight_packed", "I32")],
                        pair + [("other.weight", "F8_E4M3")]):
                with self.subTest(tensors=bad), self.assertRaises(suite.SuiteError):
                    check(config, other + bad)
            with self.assertRaises(suite.SuiteError):
                check({}, other, expected="bf16")
            probe.assert_not_called()

    def test_qwen4_and_qwen38_use_checkpoint_parsers_and_core_mtp(self):
        cases = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_qwen_mtp_v036.json"))
        self.assertEqual({case["tp"] for case in cases}, {2, 4})
        self.assertTrue(any(c["path"].startswith("Qwen4-") for c in cases))
        for case in cases:
            cmd = suite.server_argv(case, case["path"], 8000, "test")
            self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "64")
            prefix = case["id"] == "q38-27b-prefix"
            self.assertEqual("--prefix-match-unit" in cmd, prefix)
            self.assertEqual("--enable-mamba-shared-prefix-checkpoint" in cmd, prefix)
            if prefix:
                self.assertEqual(cmd[cmd.index("--prefix-match-unit") + 1], "64")
            q4 = case["path"].startswith("Qwen4-")
            self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "qwen4" if q4 else "qwen3")
            self.assertEqual(cmd[cmd.index("--tool-call-parser") + 1], "qwen4" if q4 else "qwen3_coder")
            self.assertEqual("--trust-remote-code" in cmd, q4)
            if q4:
                self.assertTrue(case["explicit_only"])
            self.assertEqual("--enable-expert-parallel" in cmd, "27B" not in case["path"])
            self.assertEqual(case["mtp"], 3)
            self.assertNotIn("--attention-backend", cmd)

    def test_native_concurrency_and_prefix_options(self):
        case = dict(id="test", path="local", tp=1)
        self.assertNotIn("--max-num-seqs", suite.server_argv(case, "/m", 8000, "test"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            for change in (dict(max_num_seqs=0), dict(max_num_seqs=True), dict(prefix_match_unit=-1),
                           dict(prefix_match_unit="64"), dict(enable_mamba_shared_prefix_checkpoint=1),
                           dict(max_num_seqs=64, verify_sampling=True)):
                path.write_text(json.dumps({"schema_version": 1, "models": [dict(case, **change)]}))
                with self.subTest(change=change), self.assertRaises(suite.SuiteError):
                    suite.load_models(path)

    def test_tool_gate_accepts_decoder_ids_without_executing_custom_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            token = {"content": "<tool_call>"}
            cfg = path / "tokenizer_config.json"
            cfg.write_text(json.dumps({"added_tokens_decoder": {"12345": token}}))
            self.assertEqual(suite.tool_start_id(path, "<tool_call>"), 12345)
            for bad in ({}, {"-1": token}, {"1": token, "2": token}, {"x": token},
                        {"012": token}, {"42": {"content": "other"}}, []):
                cfg.write_text(json.dumps({"added_tokens_decoder": bad}))
                with self.subTest(bad=bad), self.assertRaises(suite.SuiteError):
                    suite.tool_start_id(path, "<tool_call>")
            cfg.write_text(json.dumps({"added_tokens_decoder": {"12345": token}}))
            (path / "tokenizer.json").write_text('{"added_tokens": []}')
            with self.assertRaises(suite.SuiteError):
                suite.tool_start_id(path, "<tool_call>")

    def test_tool_gate_uses_checkpoint_marker_and_checks_both_transports(self):
        case = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_pp_mtp_v036.json"))[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data = {"added_tokens": [{"id": 12345, "content": "<tool_call>"}]}
            (path / "tokenizer.json").write_text(json.dumps(data))
            with patch("tools.vllm_tool_probe.run_probe", side_effect=[
                {"tool_ok": False}, {"tool_ok": True},
            ]) as probe:
                evidence = suite.exercise_tools(case["tool_probe"], path, 8000, "ci-model")
            self.assertFalse(evidence["normal"]["tool_ok"])
            self.assertTrue(evidence["stream"]["tool_ok"])
            self.assertEqual(probe.call_count, 2)
            for stream, call in enumerate(probe.call_args_list):
                argv = call.args[0]
                self.assertEqual(argv[:2], ["8000", "ci-model"])
                self.assertEqual("--stream" in argv, bool(stream))
                self.assertNotIn("--no-parallel-tool-calls", argv)
                for key, value in (("--tool-start-token-id", "12345"), ("--presence-penalty", "1.5"),
                                   ("--top-p", "0.95"), ("--top-k", "20"), ("--seed", "0")):
                    self.assertEqual(argv[argv.index(key) + 1], value)
            data["added_tokens"].append({"id": 56789, "content": "<tool_call>"})
            (path / "tokenizer.json").write_text(json.dumps(data))
            with self.assertRaises(suite.SuiteError):
                suite.exercise_tools(case["tool_probe"], path, 8000, "ci-model")
        failed = suite._paired_gates({"gates": {"tools": "PASS"}}, {"gates": {}})
        self.assertEqual(failed["tools"], "FAIL")

    @staticmethod
    def _mtp_metrics(drafts=6, positions=(5, 3, 1), name="ci-test"):
        labels = f'engine="0",model_name="{name}"'
        counts = {"drafts": drafts, "draft_tokens": drafts * 3, "accepted_tokens": sum(positions)}
        rows = [f"vllm:spec_decode_num_{key}_total{{{labels}}} {n}" for key, n in counts.items()]
        rows += [f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{{labels},position="{i}"}} {n}'
                 for i, n in enumerate(positions)]
        rows += [f"vllm:num_requests_{key}{{{labels}}} 0" for key in ("running", "waiting")]
        return "\n".join(rows)

    def test_pp_mtp_requires_live_ranks_and_verified_drafts(self):
        case = {"tp": 1, "pp": 2, "mtp": 3}
        log = ("Initializing a V1 LLM engine (v0.36.0) with config: "
               "speculative_config=SpeculativeConfig(method='mtp', model='GLM', num_spec_tokens=3), "
               "pipeline_parallel_size=2, dtype=torch.bfloat16\n(Worker_PP0 pid=1) INFO\n(Worker_PP1 pid=2) INFO")
        before = suite._mtp_snapshot(self._mtp_metrics(2, (2, 1, 0)), "ci-test", 3)
        metrics = self._mtp_metrics()
        after = suite._mtp_snapshot(metrics, "ci-test", 3)
        receipt = suite.mtp_evidence(case, log, before, after)
        self.assertEqual((receipt["drafts"], receipt["draft_tokens"], receipt["accepted_tokens"]), (4, 12, 6))
        self.assertEqual(receipt["accepted_by_position"], [3, 2, 1])
        self.assertEqual(receipt["pp_ranks"], [0, 1])
        config = log.splitlines()[0] + "\n"
        workers = "\n".join(f"(Worker_PP{pp}_TP{tp}_EP{tp} pid={100 + pp * 2 + tp}) INFO"
                            for pp in range(2) for tp in range(2))
        parallel = dict(case, tp=2, enable_expert_parallel=True)
        for evidence in (workers, "DP rank 0, PP rank 0, PCP rank 0\nPP rank 1, TP rank 0",
                         "(Worker_DP0_PP0_PCP0_TP1_DCP1_EP1 pid=1)\n(Worker_DP0_PP1_EP0 pid=2)"):
            with self.subTest(evidence=evidence):
                self.assertEqual(suite.mtp_evidence(parallel, config + evidence, before, after)["pp_ranks"], [0, 1])
        for bad in (workers.replace("PP1", "PP0"), workers.replace("PP1", "PP2"),
                    workers.replace("PP1", "PP1_BAD"), workers.replace("PP1_TP", "PP1_TPx"),
                    workers.replace("PP1", "PP1_EP0"), workers.replace("PP1", "PP1_TP0")):
            with self.subTest(bad=bad), self.assertRaisesRegex(suite.SuiteError, "missing pipeline ranks"):
                suite.mtp_evidence(parallel, config + bad, before, after)
        for bad in (log.replace("PP1", "PP0"), log.replace("tokens=3", "tokens=1"),
                    log.replace("size=2", "size=1"), log.replace("'mtp'", "'draft_model'")):
            with self.assertRaises(suite.SuiteError):
                suite.mtp_evidence(case, bad, before, after)
        for end, reason in (
            (self._mtp_metrics(2, (2, 1, 0)), "no speculative decoding"),
            (self._mtp_metrics(1, (1, 0, 0)), "counter reset"),
            (metrics.replace("} 18", "} 17"), "draft width"),
            (self._mtp_metrics(6, (2, 1, 0)), "missing acceptance"),
            (self._mtp_metrics(6, (5, 0, 0)), "invalid MTP position"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                suite.mtp_evidence(case, log, before, suite._mtp_snapshot(end, "ci-test", 3))

    def test_mtp_snapshot_requires_one_idle_served_engine_and_all_positions(self):
        metrics = self._mtp_metrics()
        for bad in ("", metrics.rsplit("\n", 1)[0], metrics.replace("} 0", "} 1"),
                    metrics.replace("ci-test", "other"), metrics.replace('engine="0"', 'engine="1"'),
                    metrics + "\n" + metrics.replace('engine="0"', 'engine="1"'),
                    metrics.replace('position="2"', 'position="1"'),
                    metrics.replace('ci-test",position', 'other",position'),
                    self._mtp_metrics(6, (5, 3)), metrics.replace("} 9", "} 8"),
                    metrics.replace("} 6", "} NaN"), metrics.replace("} 6", "} 6.5")):
            with self.subTest(metrics=bad), self.assertRaises(ValueError):
                suite._mtp_snapshot(bad, "ci-test", 3)

    def test_mtp_waits_for_warmup_and_fresh_drafts_but_never_retries_resets(self):
        case = {"mtp": 3}
        server, output = MagicMock(), MagicMock()
        server.process.poll.return_value = None
        (output / "server.log").read_text.return_value = (
            "Initializing a V1 LLM engine speculative_config=SpeculativeConfig(method='mtp', "
            "num_spec_tokens=3), pipeline_parallel_size=1")
        empty = self._mtp_metrics(0, (0, 0, 0)).encode()
        warm = self._mtp_metrics(2, (2, 1, 0)).encode()
        with patch.object(suite.urllib.request, "urlopen") as request, patch.object(suite.time, "sleep") as wait:
            request.return_value.__enter__.return_value.read.side_effect = [
                empty, warm, warm, self._mtp_metrics().encode(), empty,
            ]
            args = (case, server, output, "http://localhost", "ci-test")
            before = suite.check_mtp(*args)
            result = suite.check_mtp(*args, before=before)
            self.assertEqual(result["accepted_by_position"], [3, 2, 1])
            with self.assertRaisesRegex(ValueError, "counter reset"):
                suite.check_mtp(*args, before=before)
            self.assertEqual(wait.call_count, 2)

    def test_general_fp8_cases_select_by_assigned_architecture(self):
        cases = [case for name in ("vllm_hcu_v036.json", "vllm_frontends_v036.json")
                 for case in suite.load_models(suite.DEFAULT_MANIFEST.with_name(name))
                 if case.get("kv_cache_dtype")]
        self.assertEqual({c["id"] for c in cases},
                         {"q3-extensible-numa", "pp2-mtp3", "q3-17b-frontend", "q3-w8a8-kv8"})
        for case in cases:
            n = suite.worker_count(case)
            for arch in ("gfx928", "gfx936", "gfx92a", "gfx938", "gfx946"):
                kv = "fp8_e5m2" if arch in ("gfx928", "gfx936") else "fp8_e4m3"
                chosen = suite.resolve_fp8_kv(case, [arch] * n, n)
                cmd = suite.server_argv(chosen, "local", 8000, "test")
                self.assertEqual(cmd[cmd.index("--kv-cache-dtype") + 1], kv)
                self.assertEqual(case["kv_cache_dtype"], "fp8")

    def test_fp8_kv_placement_rejects_incompatible_requests_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(suite, "OwnedServer") as server, \
                patch.object(suite.subprocess, "run") as probe:
            root = Path(tmp)
            (root / "config.json").write_text('{"dtype":"bfloat16"}')
            case = {"id": "glm", "path": ".", "tp": 2, "kv_cache_dtype": "fp8_e4m3"}
            for devices in (["gfx936"] * 2, ["gfx936", "gfx938"], ["gfx938"], ["gfx999"] * 2):
                probe.return_value = subprocess.CompletedProcess([], 0, json.dumps(devices))
                result = suite.run_case(case, root, root / "out", devices=[2, 3])
                self.assertEqual(result["verdict"], "FAIL")
                self.assertIn("KV", result["error"])
                self.assertEqual(probe.call_args.kwargs["env"]["HIP_VISIBLE_DEVICES"], "2,3")
            server.assert_not_called()
        with self.assertRaisesRegex(suite.SuiteError, "packed sparse MLA"):
            suite.resolve_fp8_kv(dict(case, kv_cache_dtype="fp8", attention_backend="FLASHMLA_SPARSE"),
                                 ["gfx936"] * 2, 2)

    def test_fp8_weights_require_gfx938_before_serve(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(suite, "OwnedServer") as server, \
                patch.object(suite, "serve_entrypoint", return_value="vllm"), patch.object(suite.subprocess, "run") as probe:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps({
                "dtype": "bfloat16", "text_config": {"quantization_config": {"quant_method": "fp8"}},
            }))
            probe.return_value = subprocess.CompletedProcess([], 0, '["gfx938","gfx936"]')
            result = suite.run_case({"id": "mixed", "path": ".", "tp": 2},
                                    root, root / "out", devices=[2, 3])
            self.assertIn("FP8 weights require gfx938", result["error"])
            self.assertEqual(probe.call_args.kwargs["env"]["HIP_VISIBLE_DEVICES"], "2,3")
            server.assert_not_called()
            probe.return_value = subprocess.CompletedProcess([], 0, '["gfx938","gfx938"]')
            self.assertTrue(suite.check_placement(root, {}, 2))

    def test_integer_weights_and_kv_do_not_restrict_gfx936(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(suite.subprocess, "run") as probe:
            root = Path(tmp)
            group = {"input_activations": {"type": "float", "num_bits": 8}}
            for kind, bits, fp8 in (("int", 4, False), ("int", 8, False), ("float", 8, True)):
                group["weights"] = {"type": kind, "num_bits": bits}
                (root / "config.json").write_text(json.dumps({
                    "quantization_config": {"config_groups": {"default": group}},
                }))
                self.assertEqual(suite.has_fp8_weights(root), fp8)
            (root / "config.json").write_text('{"dtype":"bfloat16","kv_cache_dtype":"fp8_e5m2"}')
            self.assertFalse(suite.check_placement(root, {}, 1))
            probe.assert_not_called()

    def test_fp8_weight_shard_overrides_bfloat16_compute_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text('{"dtype":"bfloat16"}')
            header = b'{"layer.weight":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]}}'
            header += b" " * (-len(header) % 8)
            (root / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"0")
            self.assertTrue(suite.has_fp8_weights(root))

    def test_default_sweeps_do_not_pin_an_architecture_specific_kv_format(self):
        for path in suite.DEFAULT_MANIFEST.parent.glob("vllm*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            for entry in data.get("models", []):
                case = {**data.get("defaults", {}), **entry}
                if case.get("kv_cache_dtype") in ("fp8_e4m3", "fp8_e5m2"):
                    self.assertIs(case.get("explicit_only"), True, (path.name, case["id"]))

    def test_fp8_profiles_check_model_dtype_without_forcing_it(self):
        manifest = suite.DEFAULT_MANIFEST.with_name("vllm_fp8_v036.json")
        cases = suite.load_models(manifest)
        self.assertEqual(suite.select_models(cases, []), ["q3-fp8", "glm53-sparse"])
        for mid in ("q3-e4m3", "q3-e5m2"):
            self.assertEqual(suite.select_models(cases, [mid]), [mid])
        with self.assertRaises(suite.SuiteError):
            suite.select_models([c for c in cases if c.get("explicit_only")], [])
        self.assertEqual({c["kv_cache_dtype"] for c in cases}, {"fp8", "fp8_e4m3", "fp8_e5m2", "fp8_ds_mla"})
        for case in cases:
            cmd = suite.server_argv(case, "/model", 8000, "test")
            self.assertEqual(case["expected_dtype"], "bfloat16")
            self.assertNotIn("--dtype", cmd)
            self.assertNotIn("--enforce-eager", cmd)
            self.assertEqual(cmd[cmd.index("--kv-cache-dtype") + 1], case["kv_cache_dtype"])

    def test_sparse_reasoning_must_be_separate_from_final_answer(self):
        manifest = suite.DEFAULT_MANIFEST.with_name("vllm_fp8_v036.json")
        case = next(c for c in suite.load_models(manifest) if c["id"] == "glm53-sparse")
        cmd = suite.server_argv(case, "/model", 8000, "test")
        self.assertEqual(cmd[cmd.index("--reasoning-parser") + 1], "glm47")
        self.assertNotIn("--limit-mm-per-prompt", cmd)
        pycmd = suite.server_argv(dict(case, rust=False), "/model", 8000, "test")
        self.assertEqual(json.loads(pycmd[pycmd.index("--limit-mm-per-prompt") + 1]),
                         {"image": 0, "video": 0})
        self.assertNotIn("--reasoning-parser", suite.server_argv({"tp": 1}, "/m", 8000, "test"))
        message = {"content": "4", "reasoning": "calculation"}
        reply = {"choices": [{"finish_reason": "stop", "message": message}]}
        with patch.object(suite, "http_json", return_value=reply) as http:
            got = suite.chat("base", "test", "sum", thinking=True)
            self.assertTrue(http.call_args.args[2]["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(suite.completion_text(got), "4")
            self.assertEqual(got["choices"][0]["message"], {"content": "4"})
            for bad in ({"content": "4"}, {"content": "text</think>4", "reasoning": "x"},
                        {"content": "4", "reasoning": "  "}):
                reply["choices"][0]["message"] = bad
                with self.subTest(bad=bad), self.assertRaises(suite.SuiteError):
                    suite.chat("base", "test", "sum", thinking=True)

    def test_model_precision_requires_engine_config_and_exact_kv_dtype(self):
        for kv in ("fp8_e4m3", "fp8_e5m2", "fp8_ds_mla"):
            case = {"tp": 1, "expected_dtype": "bfloat16", "kv_cache_dtype": kv}
            cmd = suite.server_argv(case, "/model", 8000, "test")
            self.assertNotIn("--dtype", cmd)
            self.assertEqual(cmd[cmd.index("--kv-cache-dtype") + 1], kv)
            line = ("Initializing a V1 LLM engine (v0.36.0) with config: "
                    f"dtype=torch.bfloat16, max_seq_len=4096, kv_cache_dtype={kv}, seed=0")
            self.assertEqual(suite.runtime_evidence(case, line, {}),
                             {"dtype": "bfloat16", "kv_cache_dtype": kv})
            for bad in (" ".join(cmd), line.replace(kv, "auto"), line.replace(kv, kv + "_extra"),
                        line.replace("bfloat16", "float16"), line.replace(" dtype=", " other_dtype="),
                        line + "\n" + line.replace(kv, "auto")):
                with self.subTest(log=bad), self.assertRaises(suite.SuiteError):
                    suite.runtime_evidence(case, bad, {})

    def test_sampling_probe_uses_default_concurrency_and_validates_every_row(self):
        nightly = {c["id"]: c for c in suite.load_models(suite.DEFAULT_MANIFEST)}
        self.assertTrue(nightly["q25-05b"]["verify_sampling"])
        case = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_autofit_v036.json"))[1]
        self.assertTrue(case["verify_sampling"])
        cmd = suite.server_argv(case, "model", 8888, "q")
        self.assertNotIn("--max-num-seqs", cmd)
        self.assertNotIn("--enforce-eager", cmd)
        self.assertIn("--enable-extensible-kv-cache", cmd)
        calls = []

        def complete(base, path, body):
            self.assertEqual(path, "/v1/completions")
            self.assertEqual((body["top_k"], body["top_p"], body["seed"]), (20, 0.95, 0))
            count = len(body["prompt"])
            calls.append(count)
            return {"choices": [{"index": i, "finish_reason": "length", "text": "ok"}
                                for i in reversed(range(count))],
                    "usage": {"completion_tokens": count * body["max_tokens"]}}

        with patch.object(suite, "http_json", side_effect=complete):
            evidence = suite.exercise_sampling("base", "q")
        self.assertEqual(calls, [8, 7, 6, 1, 8])
        self.assertEqual([row["prompts"] for row in evidence], calls)
        for fault in ("missing", "duplicate", "short", "empty"):
            def broken(*args):
                response = complete(*args)
                row = response["choices"][-1]
                if fault == "missing":
                    response["choices"].pop()
                elif fault == "duplicate":
                    row["index"] = 1
                elif fault == "short":
                    response["usage"]["completion_tokens"] -= 1
                else:
                    row["text"] = ""
                return response

            with self.subTest(fault=fault), patch.object(suite, "http_json", side_effect=broken):
                with self.assertRaises(suite.SuiteError):
                    suite.exercise_sampling("base", "q")

    def test_auto_fit_uses_final_served_length(self):
        case = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_autofit_v036.json"))[0]
        cmd = suite.server_argv(case, "model", 8888, "q")
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "-1")
        dump = "Auto-fit max_model_len: reduced from 40960 to 32768 to fit in available KV cache memory"
        dump += "\n--max-model-len auto reduced max_model_len from 40960 to 16384 (2 GiB)."
        models = {"data": [{"id": "other", "max_model_len": 7}, {"id": "q", "max_model_len": 16384}]}
        evidence = suite.auto_fit_evidence(models, "q", dump)
        self.assertEqual(evidence["served"], 16384)
        self.assertEqual(len(evidence["decisions"]), 2)
        with self.assertRaises(suite.SuiteError):
            suite.auto_fit_evidence(models, "q", "--max-model-len -1")
        for value in (None, -1, 0, True, "16384"):
            models["data"][1]["max_model_len"] = value
            with self.assertRaises(suite.SuiteError):
                suite.auto_fit_evidence(models, "q", dump)

    def test_graph_evidence_requires_both_runtime_modes(self):
        config = ("Graph capturing finished in 2 secs, took 0.2 GiB\n"
                  "- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n")
        full = "| 1 | 1 | 0 | FULL | 7 |\n"
        pw = "| 5 | 8 | 3 | CUDAGraphMode.PIECEWISE | 2 |\n"
        for log in (config, config + full, config + pw, full + pw,
                    config + full + pw.replace("| 2 |", "| 0 |"),
                    config + full + pw.replace("| 3 |", "| 4 |"),
                    config.replace("FULL_AND_PIECEWISE", "FULL") + full + pw):
            self.assertEqual(suite.graph_evidence(log)["verdict"], "FAIL")
        report = suite.graph_evidence(config + full + pw + full)
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["dispatches"], {"FULL": 14, "PIECEWISE": 2, "NONE": 0})

    def test_graph_coverage_explains_the_requested_mode(self):
        config = ("Graph capturing finished in 2 secs\n"
                  "- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n")
        full = "| 1 | 1 | 0 | FULL | 7 |\n"
        pw = "| 5 | 8 | 3 | PIECEWISE | 2 |\n"
        none = "| 86 | 86 | 0 | NONE | 25 |\n"
        for rows, missing in ((full, ["PIECEWISE"]), (pw, ["FULL"]),
                              ("", ["FULL", "PIECEWISE"]), (full + pw, [])):
            report = suite.graph_evidence(config + rows + none)
            self.assertEqual(report.get("coverage_issues", []),
                             [f"no {mode} dispatch observed" for mode in missing])
            self.assertEqual(report["verdict"], "FAIL" if missing else "PASS")
        for mode, rows in (("PIECEWISE", pw), ("FULL", full)):
            single = config.replace("FULL_AND_PIECEWISE", mode)
            report = suite.graph_evidence(single + rows, expected_mode=mode)
            self.assertEqual(report["verdict"], "PASS")
            self.assertNotIn("coverage_issues", report)
            report = suite.graph_evidence(single + full + pw, expected_mode=mode)
            other = "FULL" if mode == "PIECEWISE" else "PIECEWISE"
            self.assertEqual(report["coverage_issues"], [f"unexpected {other} dispatch"])
        report = suite.graph_evidence(config.split("\n", 1)[1] + full + pw)
        self.assertEqual(report["coverage_issues"], ["no capture completion recorded"])
        report = suite.graph_evidence(config.replace("FULL_AND_PIECEWISE", "FULL") + full + pw)
        self.assertEqual(report["coverage_issues"], ["expected FULL_AND_PIECEWISE, logged FULL"])

    def test_graph_window_keeps_rows_with_their_server_and_table(self):
        start = "Graph capturing finished in 2 secs\n"
        prefix = "(APIServer pid=42) INFO 12-27 16:12:35 [cuda_graph.py:122] "
        header = prefix + "- Mode: FULL_AND_PIECEWISE\r\n" + prefix + "**CUDAGraph Stats:**\r\n"
        full = prefix + "| 6 | 6 | 0 | FULL | 23 |\r\n"
        pw = prefix + "| 28 | 32 | 4 | PIECEWISE | 1 |\r\n"
        window = start + header + prefix + "\r\n" + prefix + "| Unpadded Tokens |\r\n" + full
        self.assertEqual(suite.graph_evidence(window + pw, previous_log=start)["verdict"], "PASS")
        for tail in ("other statistics\n" + pw, pw.replace("pid=42", "pid=43"),
                     header.replace("pid=42", "pid=43") + pw.replace("pid=42", "pid=43"),
                     "**CUDAGraph Stats:**\n" + pw, pw.removeprefix(prefix)):
            with self.subTest(tail=tail):
                self.assertEqual(suite.graph_evidence(window + tail, previous_log=start)["verdict"], "FAIL")

    def test_graph_pcp_restriction_requires_core_warning_and_live_topology(self):
        prefix = "(APIServer pid=42) INFO 12-27 22:01:09 [cuda_graph.py:121] "
        warning = ("(APIServer pid=42) WARNING 12-27 21:59:29 [rocm.py:1188] Prefill context parallel (PCP) "
                   "is enabled, which is incompatible with full CUDA graphs. "
                   "Overriding cudagraph_mode to PIECEWISE.\n")
        capture = "Graph capturing finished in 2 secs\n"
        table = (prefix + "- Mode: PIECEWISE\n" + prefix + "**CUDAGraph Stats:**\n"
                 + prefix + "| 4 | 4 | 0 | PIECEWISE | 94 |\n")
        log = warning + capture + table

        def observe(text, pcp=2, rust=False):
            command = suite.server_argv(dict(tp=1, pcp=pcp, rust=rust, verify_graphs=True), "/m", 1, "m")
            source = MagicMock()
            source.read_text.return_value = text
            return suite.wait_graph_metrics(source, MagicMock(args=command), timeout=0)

        evidence = observe(log)
        diagnostic = evidence.pop("pcp_restriction")
        self.assertEqual(evidence, suite.graph_evidence(log))
        self.assertEqual(evidence["verdict"], "FAIL")
        self.assertEqual(diagnostic["verdict"], "PASS")
        self.assertEqual(diagnostic["pcp"], 2)
        self.assertIn("incompatible with full CUDA graphs", diagnostic["reason"])
        self.assertEqual(evidence["dispatches"], {"FULL": 0, "PIECEWISE": 94, "NONE": 0})
        self.assertNotIn("pcp_restriction", observe(log, pcp=1))
        worker = ("(Worker_PCP0_EP0 pid=61) INFO [vllm_graph_worker.py:46] HCU worker dispatch "
                  "dp=0 rank=0 - Mode: PIECEWISE **CUDAGraph Stats:** | 4 | 4 | 0 | PIECEWISE | 1 |\n")
        rust_log = warning.replace("APIServer", "MainProcess") + capture + worker
        self.assertNotIn("pcp_restriction", observe(rust_log))
        self.assertNotIn("pcp_restriction", observe(log, rust=True))
        with self.assertRaisesRegex(suite.SuiteError, "mixed"):
            observe(rust_log + table, rust=True)
        self.assertEqual(observe(rust_log, rust=True)["pcp_restriction"]["verdict"], "PASS")
        self.assertEqual(observe(rust_log, rust=True)["verdict"], "FAIL")
        for bad in (capture + table, log.replace("rocm.py", "other.py"),
                    log.replace("to PIECEWISE.", "to NONE."), log.replace("pid=42", "pid=43", 1)):
            with self.subTest(log=bad):
                self.assertNotIn("pcp_restriction", observe(bad))
        for bad in (warning + table, warning + capture, log + prefix + "| 1 | 1 | 0 | FULL | 1 |\n",
                    log.replace("Mode: PIECEWISE", "Mode: FULL_AND_PIECEWISE")):
            with self.subTest(log=bad):
                self.assertEqual(observe(bad)["pcp_restriction"]["verdict"], "FAIL")

    def test_graph_window_preserves_worker_backend_decision(self):
        warning = ("CUDAGraphMode.FULL_AND_PIECEWISE is not supported with Step5CSABackend "
                   "backend (support: AttentionCGSupport.NEVER); setting cudagraph_mode="
                   "PIECEWISE because attention is compiled piecewise\n")
        start = warning * 2 + "Graph capturing finished in 7 secs\n"
        window = ("- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n"
                  "| 4 | 4 | 0 | PIECEWISE | 32 |\n")
        report = suite.graph_evidence(start + window, previous_log=start)
        self.assertEqual(report["worker_adjustments"], [
            dict(requested="FULL_AND_PIECEWISE", backend="Step5CSABackend", resolved="PIECEWISE")
        ])
        self.assertEqual(report["coverage_issues"], [
            "no FULL dispatch observed", "Step5CSABackend changed FULL_AND_PIECEWISE to PIECEWISE"
        ])
        self.assertEqual(report["verdict"], "FAIL")
        full = "| 1 | 1 | 0 | FULL | 1 |\n"
        self.assertEqual(suite.graph_evidence(start + window + full)["verdict"], "FAIL")
        pw = window.replace("FULL_AND_PIECEWISE", "PIECEWISE")
        self.assertEqual(suite.graph_evidence(start + pw, expected_mode="PIECEWISE")["verdict"], "PASS")
        disabled = start.replace("mode=PIECEWISE", "mode=NONE")
        self.assertEqual(suite.graph_evidence(disabled + pw, expected_mode="PIECEWISE")["verdict"], "FAIL")

    def test_compiler_diagnostic_is_separate_from_default_and_eager(self):
        case = {"id": "demo", "tp": 1}
        record = {"verdict": "PASS", "model_config_sha256": "a", "graph_probes": [" 3", " 9"],
                  "gates": dict.fromkeys(suite.GATES, "PASS"), "graphs": {"verdict": "PASS"},
                  "responses": {k: {"usage": {"prompt_tokens": 7}} for k in suite.GATES[1:]}}
        for backend in (None, "eager", "inductor"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(suite, "load_models", return_value=[case]), \
                    patch.object(suite.importlib.metadata, "version", return_value="test"), \
                    patch.object(suite, "run_case", return_value=record) as run:
                args = ["--compare-graphs", "--out", tmp]
                if backend:
                    args += ["--compilation-config", json.dumps({"backend": backend})]
                self.assertEqual(suite.main(args), 0)
                reference, graph = run.call_args_list
                self.assertEqual(reference.args[2].name, "eager")
                self.assertEqual(graph.args[2].name, "graph-" + backend if backend else "default")
                ref = suite.server_argv(reference.args[0], "/m", 1, "m")
                cmd = suite.server_argv(graph.args[0], "/m", 1, "m")
                self.assertIn("--enforce-eager", ref)
                self.assertNotIn("--compilation-config", ref)
                self.assertNotIn("--performance-mode", ref + cmd)
                self.assertNotIn("--enforce-eager", cmd)
                self.assertIn("--cudagraph-metrics", cmd)
                self.assertEqual("--compilation-config" in cmd, bool(backend))
                if backend:
                    self.assertEqual(json.loads(cmd[cmd.index("--compilation-config")+1]), {"backend": backend})
                for file in ("summary.json", "demo/result.json"):
                    report = json.loads((Path(tmp)/file).read_text())
                    self.assertEqual(report.get("compilation_config"), {"backend": backend} if backend else None)
                    if file == "summary.json":
                        self.assertEqual(report["packages"]["hcu-vllm-das-plugin"], "test")
        for args in ([], ["--compare-frontends"]):
            with self.assertRaises(SystemExit):
                suite.main(args + ["--compilation-config", '{"backend":"eager"}'])
        for raw in ("null", "{", '{"backend":"other"}', '{"backend":"eager","mode":0}'):
            with self.assertRaises(SystemExit):
                suite.main(["--compare-graphs", "--compilation-config", raw])

    def test_optional_plugin_version_does_not_gate_adapter_only_run(self):
        def version(name):
            if name == "hcu-vllm-das-plugin":
                raise suite.importlib.metadata.PackageNotFoundError(name)
            return "test"

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(suite, "load_models", return_value=[{"id": "demo", "tp": 1}]), \
                patch.object(suite.importlib.metadata, "version", side_effect=version), \
                patch.object(suite, "run_case", return_value={"gates": {}, "verdict": "PASS"}):
            self.assertEqual(suite.main(["--out", tmp]), 0)
            report = json.loads((Path(tmp)/"summary.json").read_text())
            self.assertEqual(report["packages"], dict.fromkeys(("vllm", "hcu-adapter", "torch"), "test"))

    def test_prefill_capture_diagnostic_checks_engine_and_preserves_decode(self):
        key = suite.PREFILL_SIZES
        sizes = [1, 2, 3, 4, 5, 6, 7, 8, 16]
        config = {key: sizes}
        self.assertTrue(suite._graph_diagnostic(config))
        for invalid in (None, False, [], [0], [True], [1, 3.0], [4, 3], [1, 1], [1, "2"]):
            self.assertFalse(suite._graph_diagnostic({key: invalid}))
        for extra in ({"backend": "eager"}, {"cudagraph_mode": "NONE"}):
            self.assertFalse(suite._graph_diagnostic({**config, **extra}))
        case = {"id": "short", "tp": 1, "compilation_config": config, "verify_graphs": True}
        self.assertNotIn("--compilation-config", suite.server_argv(dict(case, eager=True), "/m", 1, "m"))
        command = suite.server_argv(case, "/m", 1, "m")
        self.assertEqual(json.loads(command[command.index("--compilation-config") + 1]), config)
        header = "Initializing a V1 LLM engine: compilation_config="
        valid = header + repr({"mode": "VLLM_COMPILE", key: sizes})
        self.assertEqual(suite.runtime_evidence(case, valid, {})[key], sizes)
        core = (header + "{'mode': <CompilationMode.VLLM_COMPILE: 3>, "
                "'passes': {'nested': [1, 2], 'note': 'brace }'}, "
                f"'{key}': {sizes}, 'backend': 'inductor'" + "}, kernel_config=KernelConfig()")
        self.assertEqual(suite.runtime_evidence(case, core, {})[key], sizes)
        for invalid in (repr(config), header + "{}", header + repr({key: [1, 2, 4, 8]}),
                        header + repr({"nested": config}),
                        header + repr({key: None}) + ", kernel_config=" + repr(config),
                        header + repr({key: [1]}) + ", kernel_config=" + repr(config),
                        header + repr(config)[:-1], header + f"{{'{key}': {sizes}, '{key}': {sizes}}}",
                        valid + "\n" + header + repr({key: []})):
            with self.assertRaises(suite.SuiteError):
                suite.runtime_evidence(case, invalid, {})

    def test_graph_operator_diagnostics_pair_launches_and_keep_default_results(self):
        case = {"id": "demo", "tp": 1, "path": "demo"}
        rms = {"ir_op_priority": {"rms_norm": ["vllm_c"], "fused_add_rms_norm": ["vllm_c"]}}
        silu = {"custom_ops": ["+silu_and_mul"]}
        silu_rope = {"custom_ops": ["+silu_and_mul", "+rotary_embedding"]}
        prefill = {suite.PREFILL_SIZES: list(range(1, 17))}
        interactive = {"performance_mode": "interactivity"}
        for label, options in (
            ("rms-vllm-c", {"kernel_config": rms}),
            ("rms-only-vllm-c", {"kernel_config": {"ir_op_priority": {"rms_norm": ["vllm_c"]}}}),
            ("fused-rms-only-vllm-c", {"kernel_config": {"ir_op_priority": {"fused_add_rms_norm": ["vllm_c"]}}}),
            ("silu", {"compilation_config": silu}),
            ("rms-vllm-c-silu", {"kernel_config": rms, "compilation_config": silu}),
            ("silu-rope", {"compilation_config": silu_rope}),
            ("rms-vllm-c-silu-rope", {"kernel_config": rms, "compilation_config": silu_rope}),
            ("silu-prefill-sizes", {"compilation_config": silu | prefill}),
            ("rms-vllm-c-silu-prefill-sizes", {"kernel_config": rms, "compilation_config": silu | prefill}),
            ("silu-rope-prefill-sizes", {"compilation_config": silu_rope | prefill}),
            ("rms-vllm-c-silu-rope-prefill-sizes", {"kernel_config": rms, "compilation_config": silu_rope | prefill}),
            ("interactivity", interactive),
            ("rms-vllm-c-interactivity", {**interactive, "kernel_config": rms}),
            ("silu-interactivity", {**interactive, "compilation_config": silu}),
            ("rms-vllm-c-silu-rope-interactivity", {**interactive, "kernel_config": rms,
                                                    "compilation_config": silu_rope}),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(suite, "load_models", return_value=[case]), \
                    patch.object(suite.importlib.metadata, "version", return_value="test"), \
                    patch.object(suite, "run_case", return_value={}) as run, \
                    patch.object(suite, "compare_graphs", return_value={"verdict": "FAIL",
                                                                       "gates": {"G5-graph": "FAIL"}}):
                original = Path(tmp) / "summary.json"
                original.write_text("baseline")
                args = ["--compare-graphs", "--probe-logprobs", "--out", tmp]
                for key, value in options.items():
                    args.extend(["--" + key.replace("_", "-"), value if isinstance(value, str) else json.dumps(value)])
                self.assertEqual(suite.main(args), 1)
                self.assertEqual(original.read_text(), "baseline")
                out = Path(tmp) / ("diag-" + label)
                self.assertEqual(run.call_count, 2)
                has_sizes = suite.PREFILL_SIZES in options.get("compilation_config", {})
                graph_name = "graph-prefill-sizes" if has_sizes else "default"
                for name, call in zip(("eager", graph_name), run.call_args_list):
                    self.assertEqual(call.args[2], out / "demo" / name)
                    cmd = suite.server_argv(call.args[0], "/m", 1, "m")
                    self.assertEqual("--enforce-eager" in cmd, name == "eager")
                    self.assertEqual("--cudagraph-metrics" in cmd, name == graph_name)
                    self.assertEqual(cmd.count("--performance-mode"), int("performance_mode" in options))
                    if "performance_mode" in options:
                        self.assertEqual(cmd[cmd.index("--performance-mode") + 1], "interactivity")
                    for key in ("kernel_config", "compilation_config"):
                        flag = "--" + key.replace("_", "-")
                        self.assertEqual(cmd.count(flag), int(key in options))
                        if key in options:
                            expected = options[key].copy()
                            if name == "eager":
                                expected.pop(suite.PREFILL_SIZES, None)
                            self.assertEqual(json.loads(cmd[cmd.index(flag) + 1]), expected)
                for path in (out / "summary.json", out / "demo/result.json"):
                    report = json.loads(path.read_text())
                    self.assertEqual(report["verdict"], "FAIL")
                    self.assertTrue(report["probe_logprobs"])
                    for key in options:
                        self.assertEqual(report[key], options[key])

    def test_single_rms_requires_probe_and_no_other_diagnostics(self):
        pair = ["--compare-graphs", "--probe-logprobs"]
        for op in ("rms_norm", "fused_add_rms_norm"):
            kernel = ["--kernel-config", json.dumps({"ir_op_priority": {op: ["vllm_c"]}})]
            for args in (
                [], ["--compare-graphs"], ["--probe-logprobs"], ["--compare-frontends"],
                [*pair, "--compilation-config", json.dumps(suite.SILU_CONFIG)],
                [*pair, "--compilation-config", '{"backend":"inductor"}'],
                [*pair, "--performance-mode", "interactivity"],
                [*pair, "--hf-overrides", '{"head_dtype":"float32"}'],
                [*pair, "--no-async-scheduling"], [*pair, "--weight-loading", "prefetch"],
                [*pair, "--observe"],
            ):
                with self.subTest(op=op, args=args), self.assertRaises(SystemExit):
                    suite.main([*args, *kernel])
        for config in ({"ir_op_priority": {"rms_norm": ["native"]}},
                       {"ir_op_priority": {"fused_add_rms_norm": ["vllm_c", "native"]}},
                       {"ir_op_priority": {"rotary_embedding": ["vllm_c"]}},
                       {"ir_op_priority": {"rms_norm": ["vllm_c"]}, "moe_backend": "auto"}):
            with self.subTest(config=config), self.assertRaises(SystemExit):
                suite.main([*pair, "--kernel-config", json.dumps(config)])

    def test_single_rms_gates_requested_operator_and_observes_both(self):
        header = "Initializing a V1 LLM engine: kernel_config=KernelConfig(ir_op_priority="
        for op, other in (("rms_norm", "fused_add_rms_norm"), ("fused_add_rms_norm", "rms_norm")):
            for eager in (False, True):
                case = {"eager": eager, "kernel_config": {"ir_op_priority": {op: ["vllm_c"]}}}
                requested = ["vllm_c", "native"]
                default = requested if eager else ["native"]
                policy = f"IrOpPriorityConfig({op}={requested}, {other}={default})"
                final = "Final IR op priority after setting platform defaults: " + policy
                engine = header + policy + ")"
                evidence = suite.runtime_evidence(case, final + "\n" + engine, {})
                self.assertEqual(evidence["ir_op_priority"], {op: requested})
                self.assertEqual(evidence["observed_config"]["ir_op_priority"], {op: requested, other: default})
                for bad in (engine.replace(f"{op}={requested}", f"{op}=['native']"),
                            engine.replace(f"{op}={requested}, ", ""),
                            engine + "\n" + engine.replace(f"{op}={requested}", f"{op}=['vllm_c']")):
                    with self.subTest(op=op, eager=eager, bad=bad), self.assertRaises(suite.SuiteError):
                        suite.runtime_evidence(case, final + "\n" + bad, {})

    def test_graph_operator_diagnostics_reject_mixed_or_partial_settings(self):
        kernel = ["--kernel-config", json.dumps(suite.RMS_KERNEL)]
        compile_arg = "--compilation-config"
        paired = ["--compare-graphs"]
        combined = {**suite.SILU_ROPE_CONFIG, suite.PREFILL_SIZES: [1, 2]}
        interactive = ["--performance-mode", "interactivity"]
        for args in (
            interactive, ["--compare-frontends", *interactive],
            [*paired, "--performance-mode", "throughput"], [*paired, "--performance-mode", "balanced"],
            [*paired, *interactive, "--hf-overrides", '{"head_dtype":"float32"}'],
            [*paired, *interactive, compile_arg, '{"backend":"inductor"}'],
            [*paired, *interactive, compile_arg, json.dumps({suite.PREFILL_SIZES: [1, 2]})],
            [*paired, *interactive, *kernel, compile_arg, json.dumps(combined)],
            kernel, ["--compare-frontends", *kernel], [compile_arg, json.dumps(suite.SILU_CONFIG)],
            [*paired, *kernel, compile_arg, '{"backend":"inductor"}'],
            [*paired, *kernel, compile_arg, json.dumps({suite.PREFILL_SIZES: [1, 2]})],
            [*paired, *kernel, "--hf-overrides", '{"head_dtype":"float32"}'],
            [*paired, "--kernel-config", '{"ir_op_priority":{"rms_norm":["vllm_c"]}}'],
            [*paired, "--kernel-config", json.dumps(suite.RMS_KERNEL).replace("vllm_c", "native")],
            [*paired, compile_arg, '{"custom_ops":["+silu_and_mul","all"]}'],
            [*paired, compile_arg, '{"custom_ops":["+silu_and_mul"],"backend":"inductor"}'],
            [compile_arg, json.dumps(suite.SILU_ROPE_CONFIG)],
            [*paired, *kernel, compile_arg, '{"custom_ops":["+rotary_embedding"]}'],
            [*paired, *kernel, compile_arg, '{"custom_ops":["+rotary_embedding","+silu_and_mul"]}'],
            [*paired, *kernel, compile_arg, '{"custom_ops":["+silu_and_mul","-rotary_embedding"]}'],
            [*paired, *kernel, compile_arg, '{"custom_ops":["+silu_and_mul","+rotary_embedding","all"]}'],
            [*paired, *kernel, compile_arg, json.dumps({**suite.SILU_ROPE_CONFIG, "backend": "inductor"})],
            [*paired, *kernel, compile_arg, json.dumps({**combined, "backend": "inductor"})],
            [*paired, compile_arg, json.dumps({**combined, "cudagraph_capture_sizes": [1, 2]})],
            [*paired, compile_arg, json.dumps({**combined, "custom_ops": ["+rotary_embedding"]})],
            [*paired, compile_arg, json.dumps({**combined, suite.PREFILL_SIZES: [1, True]})],
            [*paired, compile_arg, json.dumps(combined), "--hf-overrides", '{"head_dtype":"float32"}'],
            [*paired, *kernel, compile_arg, json.dumps(suite.SILU_ROPE_CONFIG),
             "--hf-overrides", '{"head_dtype":"float32"}'],
        ):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                suite.main(args)

    def test_interactivity_requires_core_log_and_resolved_graph_sizes(self):
        key = suite.PREFILL_SIZES
        header = "Initializing a V1 LLM engine (v0.36.0) with config: compilation_config="
        case = dict(performance_mode="interactivity")
        marker = "INFO [vllm.py:1834] Performance mode set to 'interactivity'.\n"
        args = f"non-default args: {{'performance_mode': 'interactivity', '{key}': None}}\n"
        sizes = [1, 2, 3, 4, 5, 6, 7, 8, 16]
        graph = header + repr({key: sizes})
        eager = header + repr({key: None})
        self.assertEqual(suite.runtime_evidence(case, args + marker + graph, {}), {**case, key: sizes})
        self.assertEqual(suite.runtime_evidence(dict(case, eager=True), args + marker + eager, {}), case)
        for arm, line in ((case, graph), (dict(case, eager=True), eager)):
            for invalid in (args, marker.replace("interactivity", "throughput"),
                            marker + marker.replace("interactivity", "throughput")):
                with self.assertRaises(suite.SuiteError):
                    suite.runtime_evidence(arm, invalid + line, {})
        for invalid in (args, eager, header + repr({"nested": {key: sizes}}),
                        "non-default args: " + repr({key: sizes}) + "\n" + eager,
                        graph + "\n" + header + repr({key: sizes[:-1]}),
                        header + repr({key: [True, 2]}), header + repr({key: []})):
            with self.assertRaises(suite.SuiteError):
                suite.runtime_evidence(case, marker + invalid, {})
        paired = dict(case, compilation_config=suite.SILU_CONFIG)
        with self.assertRaisesRegex(suite.SuiteError, "silu_and_mul"):
            suite.runtime_evidence(paired, marker + graph, {})

    def test_combined_diagnostic_checks_ops_on_both_arms_and_prefill_on_graph_only(self):
        header = "Initializing a V1 LLM engine: compilation_config="
        key = suite.PREFILL_SIZES
        sizes = list(range(1, 17))
        order = "['vllm_c', 'native']"
        policy = (f", kernel_config=KernelConfig(ir_op_priority=IrOpPriorityConfig(rms_norm={order}, "
                  f"fused_add_rms_norm={order}, rotary_embedding={order}))")
        for paired in (suite.SILU_CONFIG, suite.SILU_ROPE_CONFIG):
            case = dict(compilation_config={**paired, key: sizes}, kernel_config=suite.RMS_KERNEL)
            for eager in (False, True):
                arm = dict(case, eager=eager)
                ops = paired["custom_ops"] + ["all" if eager else "none"]
                engine = {"custom_ops": ops, key: None if eager else sizes}
                line = header + repr(engine) + policy
                evidence = suite.runtime_evidence(arm, line, {})
                self.assertEqual(evidence["custom_ops"], ops)
                self.assertEqual(evidence.get(key), engine[key])
                self.assertEqual("rotary_embedding" in evidence["ir_op_priority"], paired == suite.SILU_ROPE_CONFIG)
                for invalid in (line.replace(repr(ops), repr(ops[1:])),
                                line.replace("rms_norm=" + order, "rms_norm=['native']")):
                    with self.assertRaises(suite.SuiteError):
                        suite.runtime_evidence(arm, invalid, {})
                if not eager:
                    for other in (None, [1, 2], [True, *sizes[1:]]):
                        invalid = header + repr({**engine, key: other}) + policy
                        with self.assertRaises(suite.SuiteError):
                            suite.runtime_evidence(arm, line + "\n" + invalid, {})

    def test_graph_operator_evidence_requires_engine_priorities_and_top_level_custom_ops(self):
        header = "Initializing a V1 LLM engine (v0.36.0) with config: "
        order = "['vllm_c', 'native']"
        policy = (f"kernel_config=KernelConfig(ir_op_priority=IrOpPriorityConfig(rms_norm={order}, "
                  f"fused_add_rms_norm={order}, rotary_embedding=['native']), moe_backend='auto')")
        for eager in (True, False):
            case = dict(eager=eager, kernel_config=suite.RMS_KERNEL, compilation_config=suite.SILU_CONFIG)
            ops = ["+silu_and_mul", "+sparse_attn_indexer", "all" if eager else "none"]
            line = (header + "compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, "
                    f"'custom_ops': {ops}, 'other': {{}}}}, " + policy)
            evidence = suite.runtime_evidence(case, line, {})
            self.assertEqual(evidence["custom_ops"], ops)
            self.assertEqual(evidence["ir_op_priority"], {
                "rms_norm": ["vllm_c", "native"], "fused_add_rms_norm": ["vllm_c", "native"]})
            for bad in (
                line.removeprefix(header), line.replace(policy, ""), line.replace("kernel_config=", "other="),
                line.replace(order, "['native', 'vllm_c']", 1),
                line.replace("fused_add_rms_norm=" + order, "fused_add_rms_norm=['native']"),
                line.replace("rms_norm=", "other=", 1),
                line.replace(repr(ops), repr(ops[1:])), line.replace(repr(ops), repr(ops + ["-silu_and_mul"])),
                line.replace("'custom_ops': " + repr(ops), "'nested': " + repr({"custom_ops": ops})),
                line + "\n" + line.replace("+silu_and_mul", "+silu_and_mul_extra"),
            ):
                with self.subTest(eager=eager, bad=bad), self.assertRaises(suite.SuiteError):
                    suite.runtime_evidence(case, bad, {})

    def test_silu_rope_requires_both_ops_and_rotary_priority_on_both_launches(self):
        header = "Initializing a V1 LLM engine (v0.36.0) with config: "
        order = "['vllm_c', 'native']"
        policy = (f"kernel_config=KernelConfig(ir_op_priority=IrOpPriorityConfig(rms_norm={order}, "
                  f"fused_add_rms_norm={order}, rotary_embedding={order}, rotary_embedding_query_only={order}))")
        for eager in (True, False):
            case = dict(eager=eager, kernel_config=suite.RMS_KERNEL, compilation_config=suite.SILU_ROPE_CONFIG)
            ops = ["+silu_and_mul", "+rotary_embedding", "all" if eager else "none"]
            line = header + f"compilation_config={{'custom_ops': {ops}}}, " + policy
            evidence = suite.runtime_evidence(case, line, {})
            self.assertEqual(evidence["custom_ops"], ops)
            self.assertEqual(evidence["ir_op_priority"]["rotary_embedding"], ["vllm_c", "native"])
            standalone = dict(eager=eager, compilation_config=suite.SILU_ROPE_CONFIG)
            self.assertEqual(suite.runtime_evidence(standalone, line, {})["ir_op_priority"],
                             {"rotary_embedding": ["vllm_c", "native"]})
            for bad in (
                line.replace(repr(ops), repr(ops[1:])),
                line.replace(repr(ops), repr(ops[:1] + ops[2:])),
                line.replace(repr(ops), repr(ops + ["+rotary_embedding"])),
                line.replace(repr(ops), repr(ops + ["-rotary_embedding"])),
                line.replace("rotary_embedding=" + order, "rotary_embedding=['native']"),
                line.replace("rotary_embedding=" + order, "rotary_embedding=['native', 'vllm_c']"),
                line.replace("rotary_embedding=" + order + ", ", ""),
                line.replace("fused_add_rms_norm=" + order, "fused_add_rms_norm=['native']"),
                line + "\n" + line.replace("rotary_embedding=" + order, "rotary_embedding=['vllm_c']"),
            ):
                with self.subTest(eager=eager, bad=bad), self.assertRaises(suite.SuiteError):
                    suite.runtime_evidence(case, bad, {})

    def test_output_head_override_applies_to_both_launches_only_by_explicit_request(self):
        case = {"id": "demo", "tp": 1, "path": "demo"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.json"
            for key in ("hf_overrides", "compilation_config", "kernel_config", "performance_mode", "probe_logprobs"):
                path.write_text(json.dumps({"schema_version": 1, "defaults": {key: {}}, "models": [case]}))
                with self.assertRaises(suite.SuiteError):
                    suite.load_models(path)
            path.write_text(json.dumps({"schema_version": 1, "models": [case]}))
            args = ["--out", tmp, "--manifest", str(path), "--hf-overrides"]
            for dtype in ("float32", "model"):
                head = {"head_dtype": dtype}
                with patch.object(suite.importlib.metadata, "version", return_value="test"), \
                        patch.object(suite, "run_case") as run, \
                        patch.object(suite, "compare_graphs", return_value={"verdict": "FAIL", "gates": {}}):
                    self.assertEqual(suite.main([*args, json.dumps(head), "--compare-graphs"]), 1)
                    self.assertEqual(run.call_count, 2)
                    for launch, mode in zip(run.call_args_list, ("eager", "graph")):
                        self.assertEqual(launch.args[2].name, f"{mode}-head-{dtype}")
                        cmd = suite.server_argv(launch.args[0], "/m", 1, "m")
                        self.assertEqual(json.loads(cmd[cmd.index("--hf-overrides")+1]), head)
                        self.assertNotIn("--compilation-config", cmd)
                        self.assertEqual("--enforce-eager" in cmd, mode == "eager")
                    for file in ("summary.json", "demo/result.json"):
                        report = json.loads((Path(tmp)/file).read_text())
                        self.assertEqual(report["hf_overrides"], head)
                        self.assertEqual(report["verdict"], "FAIL")
            for raw in ("null", '{"head_dtype":"float16"}', '{"head_dtype":"float32","hidden_size":1}'):
                with self.assertRaises(SystemExit):
                    suite.main([*args, raw, "--compare-graphs"])
            for extra in ([], ["--compare-graphs", "--compilation-config", '{"backend":"eager"}']):
                with self.assertRaises(SystemExit):
                    suite.main([*args, '{"head_dtype":"float32"}', *extra])

    def test_observed_defaults_record_priority_and_compiler_separately_from_gates(self):
        final = ("(APIServer pid=1644640) INFO 12-28 07:51:40 [kernel.py:707] "
                 "Final IR op priority after setting platform defaults: ")
        header = "Initializing a V1 LLM engine (v0.36.0) with config: "
        for eager in (False, True):
            order = ["vllm_c", "native"] if eager else ["native"]
            policy = {"rms_norm": order, "fused_add_rms_norm": order, "gelu_and_mul_sparse": ["native"],
                      "rotary_embedding": order, "rotary_embedding_query_only": order}
            text = "IrOpPriorityConfig(" + ", ".join(f"{key}={v!r}" for key, v in policy.items()) + ")"
            mode = "NONE: 0" if eager else "VLLM_COMPILE: 3"
            ops = ["+sparse_attn_indexer", "+rms_norm_gated", "all" if eager else "none"]
            engine = (header + "compilation_config={'mode': <CompilationMode." + mode + ">, "
                      "'debug_dump_path': None, 'cache_dir': '', 'compile_cache_save_format': 'binary', "
                      f"'backend': 'inductor', 'custom_ops': {ops}, 'ir_enable_torch_wrap': {not eager}, "
                      "'splitting_ops': ['vllm::unified_attention']}, "
                      f"kernel_config=KernelConfig(ir_op_priority={text}, moe_backend='auto')")
            expected = dict(ir_op_priority=policy, compilation_backend="inductor",
                            compilation_mode=mode.split(":")[0], custom_ops=ops, ir_enable_torch_wrap=not eager)
            for log in (engine, "\n".join([final + text, final + text, engine])):
                with self.subTest(eager=eager, log=log):
                    self.assertEqual(suite.runtime_evidence({"eager": eager}, log, {}),
                                     {"observed_config": expected})
            self.assertEqual(suite.runtime_evidence({}, final + text, {}),
                             {"observed_config": {"ir_op_priority": policy}})
            # A platform log cannot substitute for explicit engine verification.
            with self.assertRaisesRegex(suite.SuiteError, "engine configuration"):
                suite.runtime_evidence({"kernel_config": suite.RMS_KERNEL}, final + text, {})

    def test_ir_wrap_only_accepts_consistent_outer_booleans(self):
        key = "ir_enable_torch_wrap"
        header = "Initializing a V1 LLM engine: compilation_config="
        for value in (False, True):
            log = header + repr({"nested": {key: not value}, key: value})
            self.assertEqual(suite.runtime_evidence({}, log, {}), {"observed_config": {key: value}})
        for malformed in (repr({key: 1}), repr({key: "True"}), repr({key: None}),
                          repr({"nested": {key: True}}), "{'ir_enable_torch_wrap': True, 'ir_enable_torch_wrap': True}",
                          repr({key: True}) + "\n" + header + repr({key: False})):
            with self.subTest(malformed=malformed):
                self.assertEqual(suite.runtime_evidence({}, header + malformed, {}), {})

    def test_observed_config_omits_ambiguous_or_malformed_fields_without_changing_verdict(self):
        header = "Initializing a V1 LLM engine: dtype=torch.bfloat16, compilation_config="
        final = "Final IR op priority after setting platform defaults: IrOpPriorityConfig(rms_norm=['native'])"
        case = {"expected_dtype": "bfloat16"}
        basic = {"dtype": "bfloat16"}
        fields = {"backend": "inductor", "custom_ops": ["none"]}
        engine = header + repr(fields)
        for log in (
            header + repr({"other": fields}),
            header + "{'backend': 'eager', 'backend': 'inductor', 'custom_ops': [False]}",
            engine + "\n" + header + repr({"backend": "eager", "custom_ops": ["all"]}),
            header + "{}\n" + final + "\n" + final.replace("native", "vllm_c"),
            header + "{}\n" + final.replace("['native']", "lookup()"),
            header + "{}\n" + final.replace("['native']", "['native'], rms_norm=['vllm_c']"),
            header + "{}\nnon-default args: " + repr(fields),
        ):
            with self.subTest(log=log):
                self.assertEqual(suite.runtime_evidence(case, log, {}), basic)
        # A discrepancy between engine and platform logs affects only priority reporting.
        conflict = engine + ", kernel_config=KernelConfig(ir_op_priority=IrOpPriorityConfig(rms_norm=['aiter']))"
        self.assertEqual(suite.runtime_evidence(case, final + "\n" + conflict, {}),
                         {**basic, "observed_config": {"compilation_backend": "inductor", "custom_ops": ["none"]}})

    def test_compiler_requires_consistent_engine_evidence(self):
        case = {"compilation_config": {"backend": "eager"}}
        header = "Initializing a V1 LLM engine (v0.36.0) with config: "
        good = header + "compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, 'backend': 'eager'}"
        self.assertEqual(suite.runtime_evidence(case, good, {}), {
            "compilation_backend": "eager",
            "observed_config": {"compilation_backend": "eager", "compilation_mode": "VLLM_COMPILE"},
        })
        self.assertEqual(suite.runtime_evidence(dict(case, eager=True), "", {}), {})
        for bad in (good.removeprefix(header), header + "other_config={'backend':'eager'}",
                    header + "compilation_config={'nested': {'backend':'eager'}}",
                    good + "\n" + good.replace("eager", "inductor")):
            with self.assertRaises(suite.SuiteError):
                suite.runtime_evidence(case, bad, {})

    def test_graph_pair_rejects_changed_inputs_outputs_and_missing_evidence(self):
        r = {"verdict": "PASS", "model_config_sha256": "a", "graph_probes": [" 3", " 9"],
             "gates": dict.fromkeys(suite.GATES, "PASS"),
             "responses": {k: {"usage": {"prompt_tokens": 7}, "choices": ["a"]}
                           for k in suite.GATES[1:]}}
        default = dict(r, graphs={"verdict": "PASS"})
        self.assertEqual(suite.compare_graphs(r, default)["verdict"], "PASS")
        for changed in (r, dict(default, model_config_sha256="b"), dict(default, responses={}),
                        dict(default, graph_probes=[" 4", " 9"]), dict(default, verdict="FAIL")):
            self.assertEqual(suite.compare_graphs(r, changed)["verdict"], "FAIL")

    def test_graph_probe_diagnostics_preserve_exact_parity(self):
        eager = {"verdict": "PASS", "model_config_sha256": "a",
                 "gates": dict.fromkeys(suite.GATES, "PASS"),
                 "graph_probes": [" 3\n1", " 9\n9"],
                 "responses": {k: {"usage": {"prompt_tokens": 7}, "choices": ["ok"]}
                               for k in suite.GATES[1:]}}
        default = dict(eager, graphs={"verdict": "PASS"})
        self.assertEqual(suite.compare_graphs(eager, default)["probe_differences"], [])
        for value, offset in [(" 9, ", 2), (" 9", 2), (" 8\n9", 1), ("9\n9", 0)]:
            result = suite.compare_graphs(eager, dict(default, graph_probes=[" 3\n1", value]))
            self.assertEqual(result["gates"]["G5-graph"], "FAIL")
            self.assertEqual(result["probe_differences"], [
                {"prompt": "4 + 5 =", "first_diff_char": offset,
                 "eager": " 9\n9", "default": value}])
        for invalid in (None, "39", [" ", "9"], ["3", None], ["3"], ["3", "9", ""]):
            result = suite.compare_graphs(dict(eager, graph_probes=invalid),
                                          dict(default, graph_probes=invalid))
            self.assertFalse(result["probe_parity"])
            self.assertIsNone(result["probe_differences"])
            self.assertEqual(result["verdict"], "FAIL")

    def test_graph_probe_accepts_budget_and_early_stop_without_trimming(self):
        replies = [
            {"choices": [{"index": 0, "text": " 3\n1", "finish_reason": "length"}],
             "usage": {"completion_tokens": 4}},
            {"choices": [{"index": 0, "text": " 9 ", "finish_reason": "stop"}],
             "usage": {"completion_tokens": 2}},
        ]
        with patch.object(suite, "http_json", side_effect=replies) as request:
            self.assertEqual(suite.exercise_graphs("unused", "test"), [" 3\n1", " 9 "])
        self.assertEqual([call.args for call in request.call_args_list], [
            ("unused", "/v1/completions", {"model": "test", "prompt": prompt,
                                          "temperature": 0, "max_tokens": 4})
            for prompt in suite.GRAPH_PROMPTS])

    def test_graph_probe_rejects_partial_or_malformed_completions(self):
        choice = {"index": 0, "text": " 3", "finish_reason": "length"}
        good = {"choices": [choice], "usage": {"completion_tokens": 4}}
        invalid = [dict(good, choices=value) for value in (
            [], [None], [choice, dict(choice, index=1)], [dict(choice, index=False)],
            [dict(choice, index=1)], [dict(choice, text=" \n")],
            [dict(choice, finish_reason="error")], [dict(choice, finish_reason=None)])]
        invalid.extend(({"choices": [choice]}, dict(good, usage=[]),
                        dict(good, usage={"completion_tokens": 3})))
        invalid.extend({"choices": [dict(choice, finish_reason="stop")],
                        "usage": {"completion_tokens": count}} for count in (0, 5, True, 2.0))
        for reply in invalid:
            with self.subTest(reply=reply), patch.object(suite, "http_json", side_effect=[good, reply]):
                with self.assertRaises(suite.SuiteError):
                    suite.exercise_graphs("unused", "test")

    def test_probe_logprobs_requires_graph_pair_and_reproduced_text(self):
        with self.assertRaises(SystemExit):
            suite.main(["--probe-logprobs"])
        score = {"tokens": [" 9", "\n"], "token_logprobs": [-0.1, -1.5],
                 "top_logprobs": [{" 9": -0.1, "B": -5, "C": -6, "D": -7, "E": -8},
                                   {"\n": -1.5, ".": -1.5, ",": -2, "A": -3, "B": -4}]}
        choice = {"index": 0, "text": " 9\n", "finish_reason": "stop", "logprobs": score}
        response = {"choices": [choice], "model": "test",
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}
        receipts = {}
        with patch.object(suite, "http_json", return_value=response):
            original = suite.exercise_graphs("unused", "test", receipts=receipts)
        with patch.object(suite, "http_json", return_value=response) as request:
            replay = suite.exercise_graphs("unused", "test", replay_of=original, receipts=receipts)
            self.assertTrue(all(call.args[2]["logprobs"] == 5 for call in request.call_args_list))
            self.assertEqual(replay[0][1]["top_logprobs"]["."], -1.5)
            self.assertEqual(receipts["original"], receipts["replay"])
            with self.assertRaisesRegex(suite.SuiteError, "did not reproduce"):
                suite.exercise_graphs("unused", "test", replay_of=[" 9\n", " 9."], receipts=receipts)
        for invalid in (
            None, {}, dict(score, tokens=[" 9", "."]), dict(score, token_logprobs=[True, -1.5]),
            dict(score, top_logprobs=[{}, {}]), dict(score, top_logprobs=[None, None]),
            dict(score, top_logprobs=[dict(score["top_logprobs"][0], B=-0.05),
                                      score["top_logprobs"][1]]),
            dict(score, token_logprobs=[float("nan"), -1.5]),
            dict(score, token_logprobs=[-0.1, -1.6]),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(suite.SuiteError):
                suite._probe_scores(dict(choice, logprobs=invalid), 2)

    def test_probe_receipts_reject_foreign_or_changed_replay_even_with_same_text(self):
        usage = {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}
        choice = {"index": 0, "text": " 9\n.", "finish_reason": "length"}
        response = {"choices": [choice], "model": "test", "usage": usage}
        receipts = {}
        with patch.object(suite, "http_json", return_value=response):
            original = suite.exercise_graphs("unused", "test", receipts=receipts)
        self.assertEqual([row["prompt"] for row in receipts["original"]], list(suite.GRAPH_PROMPTS))
        for bad in (dict(response, model="other"), dict(response, model=None),
                    dict(response, choices=[dict(choice, finish_reason="stop")]),
                    dict(response, choices=[dict(choice, finish_reason="stop")],
                         usage=dict(usage, completion_tokens=3, total_tokens=8)),
                    dict(response, usage=dict(usage, prompt_tokens=8, total_tokens=12)),
                    dict(response, usage=dict(usage, prompt_tokens=5.0)),
                    dict(response, usage=dict(usage, total_tokens=9.0)),
                    dict(response, usage=dict(usage, total_tokens=8)),
                    dict(response, usage={"completion_tokens": 4})):
            with self.subTest(bad=bad), patch.object(suite, "http_json", return_value=bad):
                with self.assertRaisesRegex(suite.SuiteError, "receipt"):
                    suite.exercise_graphs("unused", "test", replay_of=original, receipts=receipts)
        for bad in (dict(response, model="foreign"), dict(response, usage=dict(usage, total_tokens=8)),
                    dict(response, usage=dict(usage, prompt_tokens=True, total_tokens=5))):
            with self.subTest(bad=bad), patch.object(suite, "http_json", return_value=bad):
                with self.assertRaisesRegex(suite.SuiteError, "receipt"):
                    suite.exercise_graphs("unused", "test", receipts={})

    def test_probe_pair_matches_prompts_across_aliases_and_rejects_retokenization(self):
        def arm(model, first, prompt_tokens=5):
            replies = []
            for tokens in (first, [" 9"]):
                score = {"tokens": tokens, "token_logprobs": [-0.5] * len(tokens),
                         "top_logprobs": [self._top5_step(t)["top_logprobs"] for t in tokens]}
                choice = {"index": 0, "text": "".join(tokens), "finish_reason": "stop", "logprobs": score}
                replies.append({"choices": [choice], "model": model, "usage": {
                    "prompt_tokens": prompt_tokens, "completion_tokens": len(tokens),
                    "total_tokens": prompt_tokens + len(tokens)}})
            receipts = {}
            with patch.object(suite, "http_json", side_effect=replies * 2):
                original = suite.exercise_graphs("unused", model, receipts=receipts)
                replay = suite.exercise_graphs("unused", model, replay_of=original, receipts=receipts)
            return {"verdict": "PASS", "model_config_sha256": "a", "served_model_name": model,
                    "gates": dict.fromkeys((*suite.GATES, "probe-logprobs"), "PASS"),
                    "responses": {k: {"usage": {"prompt_tokens": 5}} for k in suite.GATES[1:]},
                    "graphs": {"verdict": "PASS"}, "graph_probes": original,
                    "probe_logprobs": replay, "probe_receipts": receipts}

        eager = arm("eager-alias", [" 3"])
        graph = json.loads(json.dumps(arm("graph-alias", [" 3"])))
        self.assertEqual(suite.compare_graphs(eager, graph)["verdict"], "PASS")
        wrong = arm("graph-alias", [" 3"])
        for rows in wrong["probe_receipts"].values():
            rows.reverse()
        legacy = dict(graph)
        legacy.pop("probe_receipts")
        second = graph["probe_logprobs"][1]
        for other in (
            arm("graph-alias", [" 3"], 6), wrong, legacy, dict(graph, probe_receipts={}),
            dict(graph, probe_logprobs=[]), dict(graph, probe_logprobs=[[{"token": " 3"}], second]),
            dict(graph, probe_logprobs=[[self._top5_step(" 4")], second]),
            dict(graph, probe_logprobs=[[self._top5_step(" "), self._top5_step("3")], second]),
        ):
            with self.subTest(other=other):
                result = suite.compare_graphs(eager, other)
                self.assertEqual(result["verdict"], "FAIL")
                self.assertEqual(result["gates"]["probe-logprobs"], "FAIL")
                self.assertNotIn("top5_diagnostics", result)
        split = suite.compare_graphs(eager, arm("graph-alias", [" ", "3"]))
        self.assertEqual(split["verdict"], "FAIL")
        self.assertEqual(split["gates"]["G5-graph"], "FAIL")
        self.assertEqual(split["probe_differences"], [])
        self.assertEqual(split["token_differences"][0]["first_diff_token"], 0)
        self.assertEqual(split["top5_diagnostics"]["excluded_steps"], 1)

    def test_logprob_diagnostic_preserves_strict_g5_and_counts_tokens(self):
        gates = dict.fromkeys((*suite.GATES, "probe-logprobs"), "PASS")
        response = {k: {"usage": {"prompt_tokens": 5}} for k in suite.GATES[1:]}
        record = {"verdict": "PASS", "model_config_sha256": "a", "gates": gates,
                  "responses": response, "graphs": {"verdict": "PASS"},
                  "graph_probes": [" 3", " 9."],
                  "probe_logprobs": [[{"token": " 3"}], [{"token": " 9"}, {"token": "."}]]}
        other = dict(record, graph_probes=[" 3", " 9\n"],
                     probe_logprobs=[[{"token": " 3"}], [{"token": " 9"}, {"token": "\n"}]])
        result = suite.compare_graphs(record, other)
        self.assertEqual(result["probe_differences"][0]["first_diff_char"], 2)
        self.assertEqual(result["token_differences"][0]["first_diff_token"], 1)
        self.assertEqual(result["gates"]["G5-graph"], "FAIL")
        self.assertEqual(result["verdict"], "FAIL")
        shorter = dict(record, graph_probes=[" 3", " 9"],
                       probe_logprobs=[[{"token": " 3"}], [{"token": " 9"}]])
        diff = suite.compare_graphs(record, shorter)["token_differences"][0]
        self.assertEqual(diff["first_diff_token"], 1)
        self.assertIsNone(diff["default"])
        missing = dict(record, gates=dict.fromkeys(suite.GATES, "PASS"))
        missing.pop("probe_logprobs")
        result = suite.compare_graphs(record, missing)
        self.assertEqual(result["gates"]["G5-graph"], "PASS")
        self.assertEqual(result["gates"]["probe-logprobs"], "FAIL")
        self.assertNotIn("token_differences", result)
        self.assertEqual(result["verdict"], "FAIL")

    @staticmethod
    def _top5_step(token, *, tail="E", score=-6.0):
        return {"token": token, "logprob": -0.5,
                "top_logprobs": {token: -0.5, "B": -3.0, "C": -4.0, "D": -5.0, tail: score}}

    def test_top5_drift_is_independent_of_strict_g5(self):
        first, second = self._top5_step(" 3"), self._top5_step(" 9")
        eager = {"verdict": "PASS", "model_config_sha256": "a",
                 "gates": dict.fromkeys((*suite.GATES, "probe-logprobs"), "PASS"),
                 "responses": {k: {"usage": {"prompt_tokens": 5}} for k in suite.GATES[1:]},
                 "graph_probes": [" 3", " 9"], "probe_logprobs": [[first], [second]]}
        graph = dict(eager, graphs={"verdict": "PASS"},
                     probe_logprobs=[[self._top5_step(" 3", tail="F")],
                                     [self._top5_step(" 9", score=-6.25)]])
        eager["runtime"] = {"observed_config": {"custom_ops": ["all"], "ir_enable_torch_wrap": False}}
        graph["runtime"] = {"observed_config": {"custom_ops": ["none"], "ir_enable_torch_wrap": True}}
        result = suite.compare_graphs(eager, graph)
        self.assertEqual(result["gates"]["G5-graph"], "PASS")
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(result["top5_diagnostics"], {
            "compared_steps": 2, "exact_steps": 0, "candidate_set_changes": 1,
            "excluded_steps": 0, "max_abs_logprob_delta": 0.25,
            "max_delta_at": {"prompt_index": 1, "token_index": 0, "candidate": "E"},
        })
        for change in ({"model_config_sha256": "other"}, {"devices": [1]}):
            self.assertNotIn("top5_diagnostics", suite.compare_graphs(eager, dict(graph, **change)))
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(suite, "load_models", return_value=[{"id": "demo", "tp": 1, "path": "demo"}]), \
                patch.object(suite.importlib.metadata, "version", return_value="test"), \
                patch.object(suite, "run_case", side_effect=[eager, graph]):
            self.assertEqual(suite.main(["--compare-graphs", "--probe-logprobs", "--out", tmp]), 0)
            summary = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(summary["top5_diagnostics"], {"demo": result["top5_diagnostics"]})
            self.assertEqual(summary["graph_policies"]["demo"], {
                "eager": eager["runtime"]["observed_config"], "default": graph["runtime"]["observed_config"],
            })
            self.assertEqual(summary["items"], {"demo": "PASS"})
        reordered = dict(first, top_logprobs=dict(reversed(list(first["top_logprobs"].items()))))
        graph["probe_logprobs"] = [[reordered], [second]]
        graph["graphs"] = {"verdict": "FAIL"}
        result = suite.compare_graphs(eager, graph)
        self.assertEqual(result["gates"]["G5-graph"], "FAIL")
        self.assertEqual(result["top5_diagnostics"], {
            "compared_steps": 2, "exact_steps": 2, "candidate_set_changes": 0,
            "excluded_steps": 0, "max_abs_logprob_delta": 0.0, "max_delta_at": None,
        })
        graph["gates"] = {**graph["gates"], "probe-logprobs": "FAIL"}
        self.assertNotIn("top5_diagnostics", suite.compare_graphs(eager, graph))

    def test_top5_compares_first_divergence_but_excludes_changed_context_and_extra_steps(self):
        step = self._top5_step
        eager = [[step(" 3")], [step(" 9"), step("."), step("A"), step("!")]]
        graph = [[step(" 3"), step("!")],
                 [step(" 9"), step("\n", score=-7.5), step("A", score=-40.0)]]
        # A repeated token after the first divergence no longer has the same prefix.
        self.assertEqual(suite._top5_diagnostics(eager, graph), {
            "compared_steps": 3, "exact_steps": 2, "candidate_set_changes": 1,
            "excluded_steps": 3, "max_abs_logprob_delta": 1.5,
            "max_delta_at": {"prompt_index": 1, "token_index": 1, "candidate": "E"},
        })

    def test_top5_disjoint_candidates_have_no_measured_logprob_delta(self):
        first = self._top5_step("A")
        second = {"token": "a", "logprob": -0.5,
                  "top_logprobs": {k.lower(): v for k, v in first["top_logprobs"].items()}}
        self.assertEqual(suite._top5_diagnostics([[first], [first]], [[second], [second]]), {
            "compared_steps": 2, "exact_steps": 0, "candidate_set_changes": 2,
            "excluded_steps": 0, "max_abs_logprob_delta": None, "max_delta_at": None,
        })

    def test_missing_weights_emits_four_failed_gates(self):
        with tempfile.TemporaryDirectory() as temp:
            result = suite.run_case({"id": "missing", "path": "missing", "tp": 1},
                                    Path(temp), Path(temp) / "out", devices=[0], startup_timeout=2)
            self.assertEqual(set(result["gates"]), set(suite.GATES))
            self.assertEqual(set(result["gates"].values()), {"FAIL"})
            self.assertEqual(result["verdict"], "FAIL")

    def test_busy_port_rejected_without_touching_existing_listener(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            with self.assertRaises(suite.SuiteError):
                suite.require_free_port(port)
            self.assertGreaterEqual(listener.fileno(), 0)

    def test_process_cleanup_only_stops_owned_process(self):
        with tempfile.TemporaryDirectory() as temp:
            unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            try:
                with suite.OwnedServer([sys.executable, "-c", "import time; time.sleep(60)"],
                                       Path(temp)/"server.log", {} ) as server:
                    owned = server.process
                    self.assertIsNone(owned.poll())
                self.assertIsNotNone(owned.poll())
                self.assertIsNone(unrelated.poll())
            finally:
                unrelated.terminate()
                unrelated.wait(timeout=5)

    def test_real_http_process_four_gates_and_failure_artifacts(self):
        fake = Path(__file__).parent / "cases/ci_vllm_http_server.py"
        for mode, expected in (("good", "PASS"), ("thinking", "PASS"), ("short-context", "FAIL"),
                               ("truncated", "FAIL"), ("foreign", "FAIL")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root/"weights").mkdir()
                (root/"weights/config.json").write_text("{}")
                def builder(case, path, port, model_name):
                    return [sys.executable, str(fake), str(port), model_name, mode]
                owned_server = suite.OwnedServer
                def cpu_server(command, log_path, env):
                    return owned_server(command, log_path, {**env, "HCU_ADAPTER_HOST": "none"})
                with patch.object(suite, "OwnedServer", cpu_server):
                    case = {"id": "fake", "path": "weights", "tp": 1}
                    if mode == "thinking":
                        case.update(reasoning_parser="qwen3", chat_max_tokens=2048)
                    result = suite.run_case(case, root, root/"out",
                                            devices=[0], startup_timeout=2, _command_builder=builder)
                self.assertEqual(result["verdict"], expected, result)
                saved = json.loads((root/"out/result.json").read_text(encoding="utf-8"))
                self.assertEqual(saved, result)
                if mode == "truncated":
                    self.assertIn("finish_reason=length", saved["error"])
                if mode == "thinking":
                    self.assertEqual(saved["chat_options"], {"thinking": True, "max_tokens": 2048})
                    self.assertNotIn("private scratch", json.dumps(saved))
                self.assertTrue((root/"out/server.log").exists())
                if mode == "short-context":
                    self.assertEqual(result["gates"]["G4-long"], "FAIL")
                    self.assertEqual(result["gates"]["G1-launch"], "PASS")

    @unittest.skipUnless(os.name == "posix", "HCU controllers use POSIX process groups")
    def test_sigterm_cleans_actual_model_cli_and_upstream_owned_process(self):
        root_module = Path(__file__).resolve().parents[2]
        for kind in ("models", "upstream"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                pid_file = root/"owned.pid"
                (root/"weights").mkdir()
                (root/"weights/config.json").write_text("{}")
                manifest = root/"models.json"
                manifest.write_text(json.dumps({"schema_version": 1, "models": [{"id": "cpu", "path": "weights", "tp": 1}]}))
                child = "import os,time;from pathlib import Path;Path(os.environ['CI_OWNED_PID']).write_text(str(os.getpid()));time.sleep(60)"
                if kind == "models":
                    wrapper = """
import importlib.metadata, os, runpy, shutil, subprocess, sys
from pathlib import Path
# There is no vLLM distribution in CPU CI. Match the stub process below
# with a console entry in this interpreter's bin directory only.
which = shutil.which
def resolve(name, *args, **kwargs):
    if name == 'vllm':
        return str(Path(sys.executable).with_name('vllm'))
    return which(name, *args, **kwargs)
shutil.which = resolve
importlib.metadata.version = lambda name: 'cpu-fixture'
original = subprocess.Popen
def launch(command, *args, **kwargs):
    if command[0] == 'vllm':
        command = [sys.executable, '-c', os.environ['CI_CHILD_SCRIPT']]
        kwargs['env'] = dict(kwargs.get('env', os.environ), HCU_ADAPTER_HOST='none')
    return original(command, *args, **kwargs)
subprocess.Popen = launch
runpy.run_module('tools.vllm_model_suite', run_name='__main__')
"""
                    args = ["--manifest", str(manifest), "--model-root", str(root), "--out", str(root/"out")]
                else:
                    wrapper = """
import os, sys
from pathlib import Path
from tools.vllm_gate_process import install_sigterm_handler
from tools.vllm_upstream_gate import execute
install_sigterm_handler()
with open(os.devnull, 'w') as log:
    execute([sys.executable, '-c', os.environ['CI_CHILD_SCRIPT']], Path.cwd(), dict(os.environ), log, 60)
"""
                    args = []
                env = {**os.environ, "HCU_ADAPTER_HOST": "none", "PYTHONPATH": str(root_module),
                       "CI_CHILD_SCRIPT": child, "CI_OWNED_PID": str(pid_file)}
                unrelated = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"], env=env)
                owned_pid = None
                with (root/"controller.log").open("w") as log:
                    controller = subprocess.Popen([sys.executable, "-c", wrapper, *args], env=env, cwd=root,
                                                  stdout=log, stderr=subprocess.STDOUT)
                    try:
                        deadline = time.monotonic()+10
                        while (owned_pid is None and time.monotonic() < deadline
                               and controller.poll() is None):
                            owned_pid = _read_pid(pid_file)
                            if owned_pid is None:
                                time.sleep(.05)
                        if owned_pid is None:
                            result = root/"out/cpu/result.json"
                            self.fail((root/"controller.log").read_text() + (
                                result.read_text() if result.is_file() else ""
                            ))
                        controller.send_signal(signal.SIGTERM)
                        controller.wait(timeout=12)
                        self.assertNotEqual(controller.returncode, 0)
                        self.assertIsNone(unrelated.poll())
                        stat = Path(f"/proc/{owned_pid}/stat")
                        self.assertTrue(_task_gone_or_zombie(stat))
                        if kind == "models":
                            self.assertEqual(json.loads((root/"out/summary.json").read_text())["verdict"], "FAIL")
                    finally:
                        if controller.poll() is None:
                            controller.kill()
                            controller.wait()
                        if owned_pid:
                            try:
                                os.killpg(owned_pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                        unrelated.terminate()
                        unrelated.wait(timeout=5)

    def test_owned_pid_is_read_once_the_file_carries_it(self):
        # The PR job of #388 read the pid file between its creation and its write.
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"owned.pid"
            self.assertIsNone(_read_pid(path))
            path.touch()
            self.assertIsNone(_read_pid(path))
            path.write_text("4242\n")
            self.assertEqual(_read_pid(path), 4242)

    def test_task_probe_reads_a_reaped_task_as_gone(self):
        class StatOf:
            def __init__(self, exists, text=None, error=None):
                self._exists, self._text, self._error = exists, text, error
            def exists(self):
                return self._exists
            def read_text(self):
                if self._error:
                    raise self._error
                return self._text
        with tempfile.TemporaryDirectory() as temp:
            self.assertTrue(_task_gone_or_zombie(Path(temp)/"stat"))
        self.assertTrue(_task_gone_or_zombie(
            StatOf(True, error=ProcessLookupError(3, "No such process"))))
        self.assertTrue(_task_gone_or_zombie(StatOf(True, "7 (python) Z 1 0 0")))
        self.assertFalse(_task_gone_or_zombie(StatOf(True, "7 (python) R 1 0 0")))

    def test_selected_devices_override_both_parent_visibility_masks(self):
        fake = Path(__file__).parent / "cases/ci_vllm_http_server.py"
        for tp, devices, expected in ((1, [0, 1, 2, 3], "0"), (2, [3, 5, 7], "3,5")):
            with self.subTest(tp=tp), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root/"weights").mkdir()
                (root/"weights/config.json").write_text("{}")
                captured = []
                def builder(case, path, port, model_name):
                    return [sys.executable, str(fake), str(port), model_name, "good"]
                owned_server = suite.OwnedServer
                def cpu_server(command, log_path, env):
                    server = owned_server(command, log_path, {**env, "HCU_ADAPTER_HOST": "none"})
                    captured.append(server.env)
                    return server
                with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3", "HIP_VISIBLE_DEVICES": "7,6,5,4"}), \
                        patch.object(suite, "OwnedServer", cpu_server):
                    result = suite.run_case({"id": "fake", "path": "weights", "tp": tp}, root, root/"out",
                                            devices=devices, startup_timeout=2, _command_builder=builder)
                    self.assertEqual(result["verdict"], "PASS", result)
                    self.assertEqual(captured[0]["HIP_VISIBLE_DEVICES"], expected)
                    self.assertEqual(captured[0]["CUDA_VISIBLE_DEVICES"], expected)
                    self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0,1,2,3")
                    self.assertEqual(os.environ["HIP_VISIBLE_DEVICES"], "7,6,5,4")


if __name__ == "__main__":
    unittest.main()
