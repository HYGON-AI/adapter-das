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
from unittest.mock import patch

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
        self.assertEqual([suite.worker_count(c) for c in cases], [1, 1, 2, 1, 2, 2, 2, 1])
        for case in cases:
            cmd = suite.server_argv(case, "local", 8000, "test")
            self.assertNotIn("--compilation-config", cmd)
            self.assertEqual("--enforce-eager" in cmd, bool(case.get("eager")))
            self.assertEqual("--enable-expert-parallel" in cmd, bool(case.get("enable_expert_parallel")))
            if case["id"] in ("pcp2-ep-mtp3", "dcp2-ep-mtp3"):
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
                self.assertEqual(suite.serve_entrypoint(), "/env/new/bin/vllm")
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

    def test_pp_mtp_requires_live_ranks_and_verified_drafts(self):
        case = {"tp": 1, "pp": 2, "mtp": 3}
        log = ("Initializing a V1 LLM engine (v0.36.0) with config: "
               "speculative_config=SpeculativeConfig(method='mtp', model='GLM', num_spec_tokens=3), "
               "pipeline_parallel_size=2, dtype=torch.bfloat16\n(Worker_PP0 pid=1) INFO\n(Worker_PP1 pid=2) INFO")
        prefix = "vllm:spec_decode_num_"
        rows = [prefix + key + '_total{engine="0"} ' + str(n)
                for key, n in (("drafts", 4), ("draft_tokens", 11), ("accepted_tokens", 6))]
        rows += [prefix + 'accepted_tokens_per_pos_total{engine="0",position="%d"} %d' % (i, 3 - i)
                 for i in range(3)]
        metrics = "\n".join(rows)
        receipt = suite.mtp_evidence(case, log, metrics)
        self.assertEqual(receipt["accepted_by_position"], [3, 2, 1])
        self.assertEqual(receipt["pp_ranks"], [0, 1])
        for bad in (log.replace("PP1", "PP0"), log.replace("tokens=3", "tokens=1"),
                    log.replace("size=2", "size=1"), log.replace("'mtp'", "'draft_model'")):
            with self.assertRaises(suite.SuiteError):
                suite.mtp_evidence(case, bad, metrics)
        for bad in ("", "\n".join(rows[:-1]), metrics.replace("} 11", "} 0"),
                    metrics.replace("} 6", "} 8"), metrics.replace("} 6", "} NaN")):
            with self.assertRaises(suite.SuiteError):
                suite.mtp_evidence(case, log, bad)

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

    def test_fp8_profiles_check_model_dtype_without_forcing_it(self):
        manifest = suite.DEFAULT_MANIFEST.with_name("vllm_fp8_v036.json")
        cases = suite.load_models(manifest)
        self.assertEqual({c["kv_cache_dtype"] for c in cases}, {"fp8_e4m3", "fp8_e5m2", "fp8_ds_mla"})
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
        for mode, expected in (("good", "PASS"), ("short-context", "FAIL"),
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
                    result = suite.run_case({"id": "fake", "path": "weights", "tp": 1}, root, root/"out",
                                            devices=[0], startup_timeout=2, _command_builder=builder)
                self.assertEqual(result["verdict"], expected, result)
                saved = json.loads((root/"out/result.json").read_text())
                self.assertEqual(saved, result)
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
