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


class RelayShutdownTests(unittest.TestCase):
    def test_only_publish_after_clean_interpreter_exit(self):
        from tools import vllm_pp_relay as relay

        tokens = [[relay.expected(n) for n in batch] for batch in relay.BATCHES]
        for message in (
            "",
            "nanobind: leaked 4 instances!",
            "[shutdown] Executor: workers still running after grace period",
            "Invalid address access: 0x1234, Error code: 1.",
        ):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "relay.json"

                def finish(command, *, env, stdout, stderr, check):
                    self.assertTrue(check)
                    self.assertEqual(stderr, subprocess.STDOUT)
                    self.assertEqual(env[suite._WORKER_TIMEOUT], "17")
                    raw = Path(command[command.index("--out") + 1])
                    raw.write_text(json.dumps({"pp": 3, "tokens": tokens}), encoding="utf-8")
                    self.assertFalse(out.exists())
                    print(message, file=stdout)

                with patch.dict(os.environ, {suite._WORKER_TIMEOUT: "17"}), \
                        patch.object(sys, "argv", ["relay", "--pp", "3", "--out", str(out)]), \
                        patch.object(relay.subprocess, "run", side_effect=finish):
                    if message:
                        with self.assertRaisesRegex(RuntimeError, "PP shutdown failed"):
                            relay.main()
                        self.assertFalse(out.exists())
                    else:
                        relay.main()
                        self.assertEqual(json.loads(out.read_text())["tokens"], tokens)
                    self.assertIn(message, out.with_suffix(".log").read_text())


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
        self.assertEqual([suite.worker_count(c) for c in cases if not c.get("explicit_only")],
                         [1, 1, 2, 1, 2, 2, 2, 2, 2, 1, 1])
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
                 "(EngineCore pid=33) INFO [extensible_kv_cache.py:577] Extended KV cache to 14,640 blocks (64.34 GiB).",
                 "linear    |   320 | TritonW4A16LinearKernel | model"]
        evidence = suite.runtime_evidence(case, "\n".join(lines), config)
        self.assertEqual(evidence, {"numa_cpu_nodes": "3", "numa_memory_nodes": "3",
                                   "extended_blocks": 14640, "triton_w4a16_layers": 320})
        for missing in [*lines, None]:
            with self.subTest(missing=missing), self.assertRaises(suite.SuiteError):
                suite.runtime_evidence(case, "\n".join(x for x in lines if x != missing),
                                       config if missing else {})

    def test_kv_allocation_checks_every_worker_and_separates_fallback(self):
        auto = {"tp": 2, "expected_kv_allocation": "extended"}
        fallback = dict(auto, expected_kv_allocation="address_fallback")
        off = {"tp": 2, "extensible_kv": False}
        for case in (auto, fallback):
            self.assertFalse(any("extensible-kv-cache" in s for s in suite.server_argv(case, "x", 8000, "x")))
        self.assertIn("--no-enable-extensible-kv-cache", suite.server_argv(off, "x", 8000, "x"))
        first = ("(Worker_TP0 pid=12) INFO [extensible_kv_cache.py:577] "
                 "Extended KV cache to 11792 blocks (51.82 GiB).\n")
        second = first.replace("TP0 pid=12", "TP1 pid=13")
        reason = ("(EngineCore pid=11) WARNING [abstract.py:177] Disabling the extensible KV cache: "
                  "HCU could not reserve 60500029440 virtual bytes for the KV budget "
                  "(GPU driver error 2: out of memory).\n")
        for case in (auto, {"tp": 2, "extensible_kv": True}):
            self.assertEqual(suite.runtime_evidence(case, first + second, {}), {"extended_blocks": 11792})
            for bad in ("", first, first + first, reason + first + second,
                        first + second.replace("pid=13", "pid=12"), first + second.replace("TP1", "TP2"),
                        first.replace("_TP0", "") + second, first + second.replace("11792", "11791"),
                        first + second.replace("11792", "1,1"), (first + second).replace("11792", "0")):
                with self.subTest(bad=bad), self.assertRaises(suite.SuiteError):
                    suite.runtime_evidence(case, bad, {})
        self.assertEqual(suite.runtime_evidence(fallback, reason, {}), {"kv_allocation": "address_fallback"})
        for case, bad in ((fallback, reason + first), (fallback, reason * 2), (off, reason), (off, second),
                          (fallback, reason.replace("error 2:", "error 3:")), (fallback, "")):
            with self.subTest(case=case, bad=bad), self.assertRaises(suite.SuiteError):
                suite.runtime_evidence(case, bad, {})

    def test_invalid_matrix_fails_before_serve(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            for opts in ({"extensible_kv": True, "kv_cache_memory_bytes": 1024},
                         {"expected_kv_allocation": "unknown"},
                         {"expected_kv_allocation": "extended", "extensible_kv": False},
                         {"expected_kv_allocation": "address_fallback", "kv_cache_memory_bytes": 1024},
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

    def test_graceful_teardown_keeps_short_cancellation_path(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(suite, "terminate_owned_group") as stop:
            log = Path(tmp) / "server.log"
            log.write_text("[shutdown] Executor: all workers exited gracefully")
            with patch.dict(os.environ, {}, clear=True):
                server = suite.OwnedServer(["vllm", "serve", "test"], log, {})
            self.assertEqual(server.env[suite._WORKER_TIMEOUT], "90")
            server.process = MagicMock(pid=98765, returncode=0)
            server.process.poll.return_value = None
            with patch.object(os, "killpg", create=True, side_effect=ProcessLookupError):
                server.__exit__(None, None, None)
            server.process.terminate.assert_called_once_with()
            server.process.wait.assert_called_once_with(timeout=150)
            self.assertEqual(server.shutdown["returncode"], 0)
            self.assertIsNone(server.shutdown["escalation"])
            stop.assert_not_called()
            server.__exit__(KeyboardInterrupt, KeyboardInterrupt(), None)
            stop.assert_called_once_with(server.process)

    def test_zero_parent_cannot_mask_internal_force_kill(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            for role, message in [
                ("frontend", "Subprocess manager: force killing remaining processes count=1"),
                ("engine", "Process manager: force killing remaining processes count=1"),
                ("engine", "Process manager: force killing remaining process EngineCore"),
                ("worker", "Executor: workers still running after SIGTERM"),
            ]:
                with self.subTest(role=role):
                    log.write_text("[shutdown] " + message)
                    server = suite.OwnedServer(["vllm", "serve", "test"], log,
                                               {suite._WORKER_TIMEOUT: "47"})
                    server.process = MagicMock(pid=98765, returncode=0)
                    server.process.poll.return_value = None
                    with patch.object(os, "killpg", create=True, side_effect=ProcessLookupError):
                        with self.assertRaisesRegex(suite.SuiteError, "shutdown failed"):
                            server.__exit__(None, None, None)
                    self.assertEqual(server.shutdown["worker_timeout"], "47")
                    self.assertEqual(server.shutdown["escalation"], role)

    def test_zero_parent_cannot_mask_nanobind_leaks(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            for message, role in [
                ("nanobind: leaked 4 instances!", None),
                ("(EngineCore pid=123) nanobind: leaked 1 type!", None),
                ("nanobind: leaked 565 functions!\n"
                 "[shutdown] Process manager: force killing remaining process EngineCore", "engine"),
            ]:
                with self.subTest(message=message):
                    log.write_text(message)
                    server = suite.OwnedServer(["vllm", "serve", "test"], log, {})
                    server.process = MagicMock(pid=98765, returncode=0)
                    server.process.poll.return_value = None
                    with patch.object(os, "killpg", create=True, side_effect=ProcessLookupError):
                        with self.assertRaisesRegex(suite.SuiteError, "nanobind_leak"):
                            server.__exit__(None, None, None)
                    self.assertEqual(server.shutdown["escalation"], role)
                    self.assertTrue(server.shutdown["nanobind_leak"])
            log.write_text("prompt='nanobind: leaked 4 instances!'\nnanobind: leaked 0 instances!")
            self.assertEqual(suite._shutdown_diagnostics(log), (None, False, False))

    def test_zero_parent_cannot_mask_device_memory_faults(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            for message in (">>>>>>>> KERNEL VMFault !!!! <<<<<<",
                            "(Worker_TP0 pid=23) Invalid address access: 0xABCD, Error code: 3."):
                with self.subTest(message=message):
                    log.write_text(message)
                    server = suite.OwnedServer(["vllm", "serve", "test"], log, {})
                    server.process = MagicMock(pid=98765, returncode=0)
                    server.process.poll.return_value = None
                    with patch.object(os, "killpg", create=True, side_effect=ProcessLookupError):
                        with self.assertRaisesRegex(suite.SuiteError, "device_fault"):
                            server.__exit__(None, None, None)
                    self.assertTrue(server.shutdown["device_fault"])
            log.write_text("prompt='>>>>>>>> KERNEL VMFault !!!! <<<<<<'\nNo VMFault observed")
            self.assertEqual(suite._shutdown_diagnostics(log), (None, False, False))

    def test_failed_probe_preserves_error_and_records_service_teardown(self):
        for reason in ("normal", "premature_exit", "controller_timeout", "worker"):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(suite, "serve_entrypoint", return_value="vllm"), \
                    patch.object(suite, "check_placement", return_value=False), \
                    patch.object(suite, "require_idle"), \
                    patch.object(suite, "terminate_owned_group") as stop, \
                    patch.object(subprocess, "Popen") as launch, \
                    patch.object(os, "killpg", create=True, side_effect=ProcessLookupError):
                root = Path(tmp)
                (root / "config.json").write_text("{}")
                proc = launch.return_value
                proc.pid = 98765
                proc.returncode = 1 if reason == "premature_exit" else 0
                proc.poll.return_value = proc.returncode if reason == "premature_exit" else None
                if reason == "controller_timeout":
                    proc.wait.side_effect = subprocess.TimeoutExpired("vllm", 150)
                    proc.returncode = -9

                def fail(server, *_):
                    if reason in ("worker", "controller_timeout"):
                        server.log.write("[shutdown] Executor: workers still running after 90 seconds\n")
                    if reason == "premature_exit":
                        server.log.write(">>>>>>>> KERNEL VMFault !!!! <<<<<<\n")
                    server.log.flush()
                    raise suite.SuiteError("server readiness timeout")

                with patch.object(suite, "wait_ready", side_effect=fail):
                    result = suite.run_case({"id": "test", "path": ".", "tp": 1}, root,
                                            root / "out", devices=[0])
                saved = json.loads((root / "out" / "result.json").read_text())
                self.assertEqual(saved, result)
                self.assertEqual(result["verdict"], "FAIL")
                self.assertEqual(result["error"], "server readiness timeout")
                evidence = saved["shutdown"]
                self.assertEqual(evidence["returncode"], proc.returncode)
                self.assertEqual(evidence["escalation"], None if reason == "normal" else reason)
                self.assertIs(evidence["device_fault"], reason == "premature_exit")
                self.assertEqual("error" in evidence, reason != "normal")
                if reason == "controller_timeout":
                    self.assertEqual(evidence["log_escalation"], "worker")
                if reason != "premature_exit":
                    proc.terminate.assert_called_once_with()
                    proc.wait.assert_called_once_with(timeout=150)
                self.assertEqual(stop.call_count, int(reason in ("premature_exit", "controller_timeout")))

    def test_missing_shutdown_log_fails_without_hiding_process_error(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(os, "killpg", create=True, side_effect=ProcessLookupError), \
                patch.object(suite, "terminate_owned_group"):
            for code, message in ((None, "diagnostics_error"), (1, "exited before shutdown")):
                server = suite.OwnedServer(["vllm", "serve", "test"], Path(tmp) / "missing", {})
                server.process = MagicMock(pid=98765, returncode=code or 0)
                server.process.poll.return_value = code
                with self.assertRaisesRegex(suite.SuiteError, message):
                    server.__exit__(None, None, None)
                self.assertIn("diagnostics_error", server.shutdown)

    def test_shutdown_failure_reaps_owned_group(self):
        for reason in ("premature_exit", "controller_timeout", "remaining_group"):
            if reason == "remaining_group" and os.name != "posix":
                continue
            with self.subTest(reason=reason), patch.object(suite, "terminate_owned_group") as stop:
                server = suite.OwnedServer(["vllm", "serve", "test"], "unused.log", {})
                server.process = MagicMock(pid=98765)
                server.process.poll.return_value = 1 if reason == "premature_exit" else None
                if reason == "controller_timeout":
                    server.process.wait.side_effect = subprocess.TimeoutExpired("vllm", 150)
                with patch.object(os, "killpg", create=True):
                    with self.assertRaises((suite.SuiteError, subprocess.TimeoutExpired)):
                        server.__exit__(None, None, None)
                stop.assert_called_once_with(server.process)
                self.assertEqual(server.shutdown["escalation"], reason)

    def test_recheck_selected_cards_before_each_real_launch(self):
        # The first server exited, but another service took card 3 before graph replay.
        idle = "2 0 0 0 0 0% 0%\n3 0 0 0 0 0% 0%\n4 0 0 0 0 99% 0%"
        busy = idle.replace("3 0 0 0 0 0%", "3 0 0 0 0 69%")
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(suite, "serve_entrypoint", return_value="vllm"), \
                patch.object(suite, "check_placement", return_value=False), \
                patch.object(suite, "OwnedServer", side_effect=OSError("mock launch")) as server, \
                patch("tools.hcu_ci_preflight.time.sleep") as pause, \
                patch.object(suite.subprocess, "run") as smi:
            root = Path(tmp)
            (root / "config.json").write_text('{"dtype":"bfloat16"}')
            smi.return_value = subprocess.CompletedProcess([], 0, busy)
            smi.side_effect = [subprocess.CompletedProcess([], 0, row) for row in (busy, idle)]
            case = {"id": "tp", "path": ".", "tp": 2}
            first = suite.run_case(case, root, root / "eager", devices=[2, 3, 4])
            self.assertEqual(first["error"], "mock launch")
            pause.assert_called_once()
            smi.side_effect = None
            second = suite.run_case(case, root, root / "default", devices=[2, 3, 4])
            self.assertEqual(second["verdict"], "FAIL")
            self.assertIn("device 3 is busy", second["error"])
            self.assertNotIn("pid", second)
            server.assert_called_once()
            self.assertGreater(smi.call_count, 2)
            smi.reset_mock()
            smi.return_value = subprocess.CompletedProcess([], 0, "invalid")
            malformed = suite.run_case(case, root, root / "bad", devices=[2, 3, 4])
            self.assertIn("absent", malformed["error"])
            smi.assert_called_once()
            server.assert_called_once()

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
            self.assertEqual(case["chat_presence_penalty"], 1.5)
            self.assertNotIn("--presence-penalty", suite.server_argv(case, "local", 8000, "ci"))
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

    def test_rust_attention_matrix_checks_worker_tables(self):
        cases = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_hcu_v036.json"))
        selected = {c["id"]: c for c in cases if c.get("verify_dense_attention")}
        self.assertEqual(set(selected), {"rust-triton", "rust-flash", "rust-triton-graph", "rust-flash-graph"})
        for mid, case in selected.items():
            backend = "FLASH_ATTN" if "flash" in mid else "TRITON_ATTN"
            self.assertTrue(case["rust"])
            self.assertEqual(case["attention_backend"], backend)
            self.assertEqual(bool(case.get("eager")), not mid.endswith("-graph"))
            self.assertEqual(suite.worker_count(case), 1)
            self.assertEqual(case["path"], selected["rust-triton"]["path"])
            base = ("Frontend selection: frontend=rust mode=forced\nLaunching Rust frontend\n"
                    "Initializing a V1 LLM engine dtype=torch.bfloat16,\n"
                    f"(EngineCore pid=17) INFO attention | 4 | {backend} | visual.blocks.[0-3].attn.attn\n")
            row = f"(EngineCore pid=17) INFO attention | 28 | {backend} | model.layers.[0-27].self_attn.attn\n"
            self.assertEqual(suite.runtime_evidence(case, base + row, {})["dense_attention"], backend)
            for bad in ("", row.replace(backend, "OTHER"), row + row.replace(backend, "OTHER")):
                with self.assertRaisesRegex(suite.SuiteError, "dense attention"):
                    suite.runtime_evidence(case, base + bad, {})

    def test_explicit_attention_uses_language_rows_and_resolved_kv(self):
        case = dict(attention_backend="FLASH_ATTN", kv_cache_dtype="fp8_e5m2")
        base = ("Initializing a V1 LLM engine kv_cache_dtype=fp8_e5m2\n"
                "--attention-backend FLASH_ATTN\n"
                "(EngineCore pid=9) attention | 4 | FLASH_ATTN [kv_cache=fp8_e5m2] | visual.blocks.[0-3].attn\n"
                "(EngineCore pid=9) attention | 3 | GDN_ATTN | language_model.model.layers.[2-4].linear_attn\n")
        row = ("(EngineCore pid=9) attention | 5 | FLASH_ATTN [kv_cache=fp8_e5m2] | "
               "visual.blocks.[0].attn, language_model.model.layers.[0-1, 5-6].self_attn.attn\n")
        other = "  attention | 1 | FLASH_ATTN | model.layers.7.self_attn.attn\n"
        # Mixed caches (e.g. --kv-cache-dtype-skip-layers) keep the general
        # contract. Uniform target KV does not constrain vision, GDN or draft.
        suite.runtime_evidence(case, base + row + other, {})
        draft = other.replace(".self_attn.", ".mtp_block.self_attn.")
        mixed = base.replace(" [kv_cache=fp8_e5m2]", "") + row + draft
        suite.runtime_evidence(case, mixed, {}, uniform_target_kv=True)
        with self.assertRaisesRegex(suite.SuiteError, "target expected KV fp8_e5m2, observed auto"):
            suite.runtime_evidence(case, mixed + other, {}, uniform_target_kv=True)
        for invalid in ("", other, row.replace("FLASH_ATTN", "TRITON_ATTN"),
                        row + other.replace("FLASH_ATTN", "TRITON_ATTN"),
                        row + row.replace("fp8_e5m2", "fp8_e4m3"),
                        row.replace("5 |", "0 |"), row.replace("self_attn.attn", "self_attn.indexer")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(suite.SuiteError, "attention"):
                suite.runtime_evidence(case, base + invalid, {})

    def test_native_and_mla_inventory_can_be_partial_across_pipeline_stages(self):
        for backend in ("TRITON_ATTN", "TRITON_MLA", "FLASHMLA", "FLASHMLA_SPARSE"):
            with self.subTest(backend=backend):
                case = dict(pp=2, attention_backend=backend)
                leaf = "attn" if backend == "TRITON_ATTN" else "mla_attn.mla_attn"
                log = ""
                label = ""
                if backend == "FLASHMLA_SPARSE":
                    case["kv_cache_dtype"] = "fp8_ds_mla"
                    log = "Initializing a V1 LLM engine kv_cache_dtype=fp8_ds_mla\n"
                    label = " [kv_cache=fp8_ds_mla]"
                row = (f"(Worker_PP0_TP0_EP0 pid=17) INFO attention | 16 | {backend}{label} | "
                       f"model.layers.[0-15].self_attn.{leaf}\r\n")
                draft = row.replace("PP0", "PP1").replace("].self_attn", "].mtp_block.self_attn")
                suite.runtime_evidence(case, log + row, {})
                suite.runtime_evidence(case, log + row + draft, {})
                for invalid in (draft, row + draft.replace(backend, "WRONG"),
                                row + row.replace("PP0", "PP1").replace(backend, "WRONG")):
                    with self.assertRaisesRegex(suite.SuiteError, "attention"):
                        suite.runtime_evidence(case, log + invalid, {})

    def test_packed_mla_requires_kv_on_every_target_and_verified_draft(self):
        case = dict(attention_backend="FLASHMLA_SPARSE", kv_cache_dtype="fp8_ds_mla")
        config = "Initializing a V1 LLM engine kv_cache_dtype=fp8_ds_mla\n"
        row = "(Worker_TP0_EP0 pid=17) INFO attention | "
        backend = "FLASHMLA_SPARSE [kv_cache=fp8_ds_mla] | model.layers."
        target = row + "78 | " + backend + "[0-77].self_attn\n"
        draft = row + "1 | " + backend + "[78].mtp_block.self_attn\n"
        untagged = target.replace(" [kv_cache=fp8_ds_mla]", "")
        suite.runtime_evidence(case, config + target, {})
        for text in (target + untagged, untagged + target, untagged + draft, draft):
            with self.subTest(text=text), self.assertRaisesRegex(suite.SuiteError, "attention"):
                suite.runtime_evidence(case, config + text, {})
        case.update(id="packed", path="local", tp=2, mtp=3, verify_mtp_attention=True)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            for kv in ("auto", "fp8_ds_mla"):
                manifest.write_text(json.dumps({"schema_version": 1, "models": [dict(case, kv_cache_dtype=kv)]}))
                if kv == "auto":
                    with self.assertRaisesRegex(suite.SuiteError, "verify_mtp_attention"):
                        suite.load_models(manifest)
                else:
                    suite.load_models(manifest)
        prefixed = target.replace("model.layers.", "language_model.model.layers.")
        for text in (target + draft, draft + target, prefixed + draft):
            self.assertEqual(suite.runtime_evidence(case, config + text, {})["mtp_attention"],
                             {"target": "FLASHMLA_SPARSE", "draft": "FLASHMLA_SPARSE"})
        for text in (target, draft, target + untagged + draft,
                     target + draft + untagged.replace(row, "  attention | "),
                     target + draft + draft.replace(" [kv_cache=fp8_ds_mla]", ""),
                     target + draft.replace("pid=17", "pid=18"), target + draft.replace("mtp_block.", ""),
                     target + draft.replace("fp8_ds_mla", "fp8_e4m3")):
            with self.subTest(text=text), self.assertRaisesRegex(suite.SuiteError, "attention"):
                suite.runtime_evidence(case, config + text, {})

    def test_requested_moe_backend_must_match_engine_not_draft_or_cli(self):
        case = dict(moe_backend="aiter")
        line = ("Initializing a V1 LLM engine (v0.36.0) with config: "
                "speculative_config=SpeculativeConfig(moe_backend='aiter'), "
                "kernel_config=KernelConfig(ir_op_priority=IrOpPriorityConfig(), "
                "moe_backend='aiter', step5_attention_backend='native')\n")
        self.assertEqual(suite.runtime_evidence(case, line, {}), case)
        prefix = line.partition("kernel_config=")[0]
        kernel = "kernel_config=KernelConfig(moe_backend='aiter')"
        nested = "kernel_config=KernelConfig(other=Config(x=1, moe_backend='triton'), moe_backend='aiter')"
        self.assertEqual(suite.runtime_evidence(case, prefix + nested, {}), case)
        for bad in ("--moe-backend aiter", line.partition("kernel_config=")[0],
                    line.replace(", moe_backend='aiter'", ", moe_backend='triton'"),
                    prefix + "other=Extra(" + kernel + "), kernel_config=None",
                    prefix + kernel + ", kernel_config=None",
                    prefix + "kernel_config=KernelConfig(other=Config(x=1, moe_backend='aiter'))",
                    prefix + "kernel_config=KernelConfig(), moe_backend='aiter', x=None",
                    prefix + "kernel_config=KernelConfig(moe_backend='aiter', moe_backend='aiter')",
                    line + line,
                    line + line.replace("aiter", "auto")):
            with self.subTest(bad=bad), self.assertRaisesRegex(suite.SuiteError, "MoE"):
                suite.runtime_evidence(case, bad, {})

    def test_aiter_experts_require_complete_target_and_draft_worker_inventories(self):
        wk = "(Worker_TP0 pid=17) INFO 12-29 18:46:37 [utils.py:486] "
        config = ("Initializing a V1 LLM engine (v0.36.0) with config: model='/m', "
                  "speculative_config=SpeculativeConfig(method='mtp', model='/m', num_spec_tokens=3), "
                  "tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1, "
                  "decode_context_parallel_size=1, "
                  "kernel_config=KernelConfig(moe_backend='aiter')\n")
        header = "  layer | count | backend | modules\n"
        target = (wk + "Backends selected for Qwen4ExpForConditionalGeneration (/m):\n" + wk + header +
                  wk + "  moe | 40 | CTTPAiterW4A8Method | "
                  "language_model.model.layers.[0-39].mlp.experts.routed_experts\n")
        draft = (wk + "Backends selected for Qwen4ExpMTP (/m):\n" + wk + header +
                 wk + "  moe | 1 | HcuAiterInt8Experts [w=int8, a=int8] | "
                 "model.layers.[0].mlp.experts.routed_experts\n")
        spec = dict(target="CTTPAiterW4A8Method", layers=40, draft="HcuAiterInt8Experts")
        case = dict(tp=2, mtp=3, moe_backend="aiter", aiter_experts=spec)
        valid = target + draft
        expected = dict(moe_backend="aiter", aiter_experts=spec)
        for old, new in (("v0.36.0", "v0.33.0"), ("method='mtp'", "method='ngram'"),
                         ("tensor_parallel_size=2", "model='/other', tensor_parallel_size=2"),
                         ("method='mtp'", "method='mtp', method='ngram'"),
                         ("tensor_parallel_size=2", "extra=Config(tensor_parallel_size=2), tensor_parallel_size=4"),
                         ("speculative_config=", "speculative_config=None, speculative_config="),
                         ("num_spec_tokens=3", "num_spec_tokens=2"), ("tensor_parallel_size=2", "tensor_parallel_size=4"),
                         ("pipeline_parallel_size=1", "pipeline_parallel_size=2"),
                         ("data_parallel_size=1", "data_parallel_size=2"),
                         ("decode_context_parallel_size=1", "decode_context_parallel_size=2"),
                         ("Worker_TP0", "EngineCore"), ("Worker_TP0", "Worker_TP0_EP0")):
            with self.subTest(field=old), self.assertRaisesRegex(suite.SuiteError, "AITER"):
                suite.runtime_evidence(case, (config + valid).replace(old, new), {})
        with self.assertRaisesRegex(suite.SuiteError, "AITER"):
            suite.runtime_evidence(case, config + valid, {}, served_path="/different")
        self.assertEqual(suite.runtime_evidence(case, config + valid, {}, served_path="/m"), expected)
        placed = dict(gates={"aiter-experts": "PASS"}, tp=2, enable_expert_parallel=False,
                      fp8_weights=True, devices=[0, 1], architectures=["gfx938"] * 2)
        self.assertEqual(suite._placement(placed), {k: v for k, v in placed.items() if k != "gates"})
        for text in (valid, draft + target, valid.replace("\n", "\r\n")):
            self.assertEqual(suite.runtime_evidence(case, config + text, {}), expected)
        for impl, tag in (("HcuAiterInt8Experts", "int8"), ("CTChannelFp8Experts", "float8_e4m3fn")):
            descriptor = f"{impl} [w={tag}, a={tag}]"
            text = valid.replace("CTTPAiterW4A8Method", descriptor).replace(
                "HcuAiterInt8Experts [w=int8, a=int8]", descriptor)
            text = text.replace("| 40 |", "| 48 |").replace("[0-39]", "[0-47]")
            selection = dict(target=impl, layers=48, draft=impl)
            observed = suite.runtime_evidence(dict(case, aiter_experts=selection), config + text, {})
            self.assertEqual(observed["aiter_experts"], selection)
        for bad in ("", target, draft, valid + draft, target + draft.replace("pid=17", "pid=18"),
                    valid.replace("Worker_TP0", "APIServer"), valid.replace("40 |", "39 |"),
                    valid.replace("0-39", "1-40"), valid.replace("w=int8", "w=int4"),
                    valid.replace("HcuAiterInt8Experts", "TritonExperts"),
                    valid.replace("CTTPAiterW4A8Method", "UnquantizedFusedMoEMethod"),
                    valid.replace("Qwen4ExpMTP", "Qwen4ExpForConditionalGeneration"),
                    valid.replace("(/m)", "(/other)"), valid.replace("(/m):", "(/m) before loading failed:")):
            with self.subTest(bad=bad), self.assertRaisesRegex(suite.SuiteError, "AITER"):
                suite.runtime_evidence(case, config + bad, {})

    def test_aiter_experts_manifest_and_installed_plugin_before_launch(self):
        from tools.vllm_runtime_versions import LINE_CARD, PLUGIN

        spec = dict(target="CTTPAiterW4A8Method", layers=40, draft="HcuAiterInt8Experts")
        case = dict(id="tp", path="checkpoint", tp=2, mtp=3, moe_backend="aiter", aiter_experts=spec)
        version = json.loads(LINE_CARD.read_bytes())["targets"]["vllm"]["version"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"manifest.json"
            for change in (dict(moe_backend="auto"), dict(mtp=2), dict(enable_expert_parallel=True),
                           dict(pp=2), dict(pcp=2), dict(dcp=2), dict(aiter_experts=None),
                           dict(aiter_experts=dict(spec, layers=True)),
                           dict(aiter_experts=dict(spec, draft="TritonExperts")),
                           dict(aiter_experts=dict(spec, target=""))):
                path.write_text(json.dumps({"schema_version": 1, "models": [dict(case, **change)]}))
                with self.subTest(change=change), self.assertRaises(suite.SuiteError):
                    suite.load_models(path)
            path.write_text(json.dumps({"schema_version": 1, "models": [case]}))
            for plugin in (None, "0.0.1", version):
                def installed(name):
                    if name == PLUGIN and plugin is None:
                        raise suite.importlib.metadata.PackageNotFoundError(name)
                    return plugin if name == PLUGIN else version

                with self.subTest(plugin=plugin), \
                        patch.object(suite.importlib.metadata, "version", side_effect=installed), \
                        patch.object(suite, "run_case", return_value={"gates": {}, "verdict": "PASS"}) as launch:
                    code = suite.main(["--manifest", str(path), "--out", tmp, "--devices", "0,1"])
                    self.assertEqual(code, int(plugin != version))
                    self.assertEqual(launch.call_count, int(plugin == version))

    def test_aiter_experts_gate_requires_matching_evidence_in_each_arm(self):
        spec = dict(target="CTTPAiterW4A8Method", layers=40, draft="HcuAiterInt8Experts")
        gates = dict.fromkeys((*suite.GATES, "aiter-experts"), "PASS")
        arm = dict(gates=gates, runtime=dict(moe_backend="aiter", aiter_experts=spec))
        self.assertEqual(suite._paired_gates(arm, arm)["aiter-experts"], "PASS")
        for other in (dict(arm, runtime={}), dict(arm, gates=dict.fromkeys(suite.GATES, "PASS")),
                      dict(arm, runtime=dict(aiter_experts=dict(spec, layers=39)))):
            self.assertEqual(suite._paired_gates(arm, other)["aiter-experts"], "FAIL")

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

    def test_dense_attention_requires_explicit_backend_and_no_mtp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            for change in ({}, dict(mtp=3, attention_backend="FLASH_ATTN"),
                           dict(attention_backend="TRITON_MLA"), dict(verify_dense_attention="yes")):
                model = dict(id="probe", path="local", tp=1, verify_dense_attention=True)
                model.update(change)
                path.write_text(json.dumps({"schema_version": 1, "models": [model]}))
                with self.subTest(change=change), self.assertRaisesRegex(suite.SuiteError, "verify_dense_attention"):
                    suite.load_models(path)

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

    def test_chat_presence_penalty_only_changes_requested_field(self):
        with patch.object(suite, "http_json", return_value=self.response()) as http:
            suite.chat("base", "chat", "hi", model_sampling=True)
            baseline = http.call_args.args[2]
            self.assertNotIn("presence_penalty", baseline)
            suite.chat("base", "chat", "hi", model_sampling=True, presence_penalty=1.5)
            self.assertEqual(http.call_args.args[2], dict(baseline, presence_penalty=1.5))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "models.json"
            for val in (None, "1.5", True, -2.1, 2.01, float("nan")):
                model = dict(id="probe", path="local", tp=1, model_sampling=True, chat_presence_penalty=val)
                path.write_text(json.dumps({"schema_version": 1, "models": [model]}))
                with self.subTest(value=val), self.assertRaisesRegex(suite.SuiteError, "presence_penalty"):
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

    def test_service_rejects_image_packages_ahead_of_local_wheels(self):
        for module in ("hcu_adapter/__init__.py", "hcu_vllm_das/__init__.py", "sitecustomize.py"):
            with self.subTest(module=module), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(sys, "prefix", tmp), patch("sysconfig.get_path", return_value=tmp):
                image = Path(tmp) / "image"
                for root in (image, Path(tmp)):
                    path = root / module
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                with self.assertRaisesRegex(suite.SuiteError, "shadowed"):
                    suite.isolate_service_path({"PYTHONPATH": str(image)})
                env = {"PYTHONPATH": os.pathsep.join([str(suite.ROOT), tmp, str(image)])}
                suite.isolate_service_path(env)
                self.assertEqual(env["PYTHONPATH"], os.pathsep.join([tmp, str(image)]))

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
        with tempfile.TemporaryDirectory() as tmp:
            vendor = Path(tmp) / "vendor"
            vendor.mkdir()
            # Model the installed package in this fixture's own purelib.
            # A loose hcu_adapter.py would shadow the real wheel in a venv.
            (vendor / "hcu_adapter").mkdir()
            (vendor / "hcu_adapter" / "__init__.py").write_text("installed = True")
            inherited = os.pathsep.join(["", str(suite.ROOT / "tools" / ".."), str(vendor)])
            for extension in ([], observer, ["--worker-extension-cls", "other.Worker"]):
                command = ["vllm", "serve", "checkpoint", *extension]
                with patch.object(suite.subprocess, "Popen") as launch, \
                        patch.object(sys, "prefix", tmp), patch("sysconfig.get_path", return_value=str(vendor)):
                    server = suite.OwnedServer(command, Path(tmp) / "log", {"PYTHONPATH": inherited})
                    server.__enter__()
                try:
                    child = launch.call_args.kwargs["env"]
                    paths = child["PYTHONPATH"].split(os.pathsep)
                    if extension == observer:
                        probe = Path(paths[0])
                        self.assertEqual(paths[1:], [str(vendor)])
                        subprocess.run(
                            [sys.executable, "-BS", "-c",
                             "from tools.vllm_graph_worker import GraphDispatchWorker; "
                             "from hcu_adapter import installed; assert installed"],
                            cwd=tmp, env=child, check=True,
                        )
                    else:
                        self.assertEqual(paths, [str(vendor)])
                finally:
                    with patch.object(server, "_stop_service"):
                        server.__exit__(None, None, None)
                if extension == observer:
                    self.assertFalse(probe.exists())

    def test_placement_uses_the_same_import_paths_as_serve(self):
        original = os.pathsep.join(["", str(suite.ROOT), "vendor-sdk"])
        with patch.dict(os.environ, {"PYTHONPATH": original}), patch.object(subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, '["gfx936"]')
            self.assertEqual(suite._device_arches({"HIP_VISIBLE_DEVICES": "3"}), ["gfx936"])
            self.assertEqual(run.call_args.args[0][:3], [sys.executable, "-P", "-c"])
            self.assertEqual(run.call_args.kwargs["env"]["PYTHONPATH"], "vendor-sdk")
            self.assertEqual(run.call_args.kwargs["env"]["HIP_VISIBLE_DEVICES"], "3")
            self.assertEqual(os.environ["PYTHONPATH"], original)

    def test_rust_observer_cleanup_on_spawn_failure(self):
        cmd = ["vllm", "serve", "checkpoint", "--worker-extension-cls",
               "tools.vllm_graph_worker.GraphDispatchWorker"]
        with tempfile.TemporaryDirectory() as tmp:
            server = suite.OwnedServer(cmd, Path(tmp) / "log", {"PYTHONPATH": ""})
            with patch.object(suite.subprocess, "Popen", side_effect=OSError), self.assertRaises(OSError):
                server.__enter__()
            self.assertTrue(server.log.closed)
            self.assertEqual(list(Path(tmp).iterdir()), [server.log_path])

    def test_pp_mtp_graph_observer_only_on_measured_rust_run(self):
        cases = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_pp_mtp_v036.json"))
        for case in cases:
            for eager in (True, False):
                cmd = suite.server_argv(dict(case, verify_graphs=True, eager=eager), "/model", 8000, "test")
                self.assertEqual(cmd.count("--enable-auto-tool-choice"), 0 if case.get("rust") else 1)
                self.assertEqual(cmd[-2:], ["--tool-call-parser", "qwen3_coder"])
                self.assertEqual("--cudagraph-metrics" in cmd, not eager)
                observe = not eager and case.get("rust", False)
                self.assertEqual("--worker-extension-cls" in cmd, observe)
                if observe:
                    self.assertEqual(cmd[cmd.index("--worker-extension-cls") + 1],
                                     "tools.vllm_graph_worker.GraphDispatchWorker")

    def test_pp_mtp_legacy_auto_tool_choice_is_optional_only_for_rust(self):
        args = ("/model", 8000, "test")
        case = dict(tp=2, pp=2, rust=False, tool_probe={"parser": "qwen3_coder"})
        cmd = suite.server_argv(case, *args)
        self.assertEqual(cmd[-3:], ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"])
        current = cmd[:-3] + cmd[-2:]
        self.assertFalse(suite.launch_matches(case, current, *args))
        rust = dict(case, rust=True)
        self.assertTrue(suite.launch_matches(rust, current, *args))
        self.assertTrue(suite.launch_matches(rust, cmd, *args))
        self.assertFalse(suite.launch_matches(rust, current + ["--enable-auto-tool-choice"], *args))
        plain = dict(tp=2, pp=2, rust=True)
        cmd = suite.server_argv(plain, *args)
        self.assertNotIn("--tool-call-parser", cmd)
        self.assertFalse(suite.launch_matches(plain, cmd + ["--enable-auto-tool-choice"], *args))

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

    def test_w4a8_allows_int8_only_in_verified_mtp_experts(self):
        def group(bits, fmt):
            return dict(format=fmt, targets=["RoutedExperts" if bits == 4 else "Linear"],
                        weights=dict(type="int", num_bits=bits, strategy="channel",
                                     dynamic=False, symmetric=True),
                        input_activations=dict(type="int", num_bits=8, strategy="token",
                                               dynamic=True, symmetric=True))

        groups = dict(main=group(4, "pack-quantized"), draft=group(8, "int-quantized"))
        ct = dict(quant_method="compressed-tensors", quantization_status="compressed", config_groups=groups)
        text = dict(num_hidden_layers=3, num_nextn_predict_layers=1, n_routed_experts=2,
                    first_k_dense_replace=2, moe_layer_freq=1, quantization_config=ct)

        def rows(layer, packed):
            fields = ([("weight_packed", "I32"), ("weight_shape", "I32"), ("weight_scale", "BF16")]
                      if packed else [("weight", "I8"), ("weight_scale", "F32")])
            return [(f"{layer}.mlp.experts.{e}.{proj}_proj.{field}", dtype)
                    for e in range(2) for proj in ("gate", "up", "down") for field, dtype in fields]

        main = rows("model.layers.2", True)
        draft = rows("model.layers.3", False)
        with tempfile.TemporaryDirectory() as tmp, patch.object(suite, "_device_arches") as probe:
            root = Path(tmp)

            def check(config, headers, fmt="w4a8"):
                (root / "config.json").write_text(json.dumps(config))
                with patch.object(suite, "_tensor_dtypes", return_value=iter(headers)) as read:
                    self.assertFalse(suite.check_placement(root, {}, 8, expected=fmt))
                    read.assert_called_once_with(root)

            check(text, main + draft)
            check(dict(text, num_nextn_predict_layers=2), main + draft + rows("model.layers.4", False))
            with self.assertRaises(suite.SuiteError):
                suite.expert_weight_format(text, {"packed:I32", "I8"})
            with self.assertRaises(suite.SuiteError):
                check(text, rows("model.layers.2", False) + rows("model.layers.3", True))
            nested = dict(num_hidden_layers=3, mtp_num_hidden_layers=1, num_experts=2)
            check(dict(text_config=nested, quantization_config=ct),
                  rows("model.language_model.layers.2", True) + rows("mtp.layers.0", False))
            for bad in (draft[:-1], draft[:-2], draft + draft[:1], draft + rows("model.layers.4", False),
                        rows("model.layers.1", False), rows("other.layers.3", False),
                        [(draft[0][0], "BF16")] + draft[1:], draft + [("other.weight", "F8_E4M3")],
                        [(draft[1][0], "I32")] + draft[:1] + draft[2:],
                        draft + rows("model.layers.3", True)):
                with self.subTest(keys=len(bad)), self.assertRaises(suite.SuiteError):
                    check(text, main + bad)
            for config in (dict(text, num_nextn_predict_layers=0), dict(text, n_routed_experts=3),
                           dict(text, num_hidden_layers=True), dict(text, first_k_dense_replace=1),
                           dict(text, mtp_num_hidden_layers=2),
                           dict(text, quantization_config=dict(ct, config_groups=dict(
                               groups, draft=dict(groups["draft"], targets=[])))),
                           dict(text, quantization_config=dict(ct, config_groups={"main": groups["main"]}))):
                with self.subTest(config=config), self.assertRaises(suite.SuiteError):
                    check(config, main + draft)
            with self.assertRaises(suite.SuiteError):
                check(text, main + draft, "w8a8")
            with self.assertRaises(suite.SuiteError):
                check(text, main[:-1] + draft)
            probe.assert_not_called()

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
            with self.assertRaisesRegex(suite.SuiteError, "FP8 weight declaration"):
                check(dict(config, compression_config={"quant_method": "fp8"}), other + pair)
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
        self.assertLessEqual({"q36-27b-bf16-fa", "q36-27b-int8-fa", "q36-35b-a3b-bf16-fa",
                              "q38-27b-bf16-fa", "q38-27b-int8-fa"}, {c["id"] for c in cases})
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
            aiter = case["id"].endswith("-tp-aiter")
            self.assertEqual("--enable-expert-parallel" in cmd, "27B" not in case["path"] and not aiter)
            self.assertEqual("--moe-backend" in cmd, aiter)
            if aiter:
                self.assertTrue(case["explicit_only"])
                self.assertEqual(cmd[cmd.index("--moe-backend") + 1], "aiter")
                self.assertEqual(case["aiter_experts"]["layers"], 40 if q4 else 48)
            self.assertEqual(case["mtp"], 3)
            self.assertEqual(json.loads(cmd[cmd.index("--speculative-config") + 1]),
                             {"method": "mtp", "num_speculative_tokens": 3})
            if case["id"].endswith("-fa"):
                self.assertTrue(case["verify_mtp_attention"])
                self.assertTrue(case["explicit_only"])
                self.assertEqual(cmd.count("--attention-backend"), 1)
                self.assertEqual(cmd[cmd.index("--attention-backend") + 1], "FLASH_ATTN")
                self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "-1")
            else:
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
        counts = {"drafts": drafts, "draft_tokens": drafts * 3,
                  "accepted_tokens": sum(positions), "verified_tokens": drafts * 3}
        rows = [f"vllm:spec_decode_num_{key}_total{{{labels}}} {n}" for key, n in counts.items()]
        rows += [f'vllm:spec_decode_num_verified_tokens_per_pos_total{{{labels},position="{i}"}} {drafts}'
                 for i in range(3)]
        rows += [f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{{labels},position="{i}"}} {n}'
                 for i, n in enumerate(positions)]
        rows += [f"vllm:num_requests_{key}{{{labels}}} 0" for key in ("running", "waiting")]
        return "\n".join(rows)

    def test_pp_mtp_requires_live_ranks_and_verified_drafts(self):
        case = next(c for c in suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_hcu_v036.json"))
                    if c["id"] == "pp2-mtp3")
        log = ("[startup.py:96] non-default args: {'pipeline_parallel_size': 2}\n"
               "(EngineCore pid=3) INFO 12-27 18:11:19 [core.py:162] Initializing a V1 LLM engine "
               "(v0.36.0) with config: speculative_config=SpeculativeConfig(method='mtp', model='GLM', "
               "num_spec_tokens=3), tensor_parallel_size=1, pipeline_parallel_size=2, "
               "data_parallel_size=1, decode_context_parallel_size=1, dtype=torch.bfloat16\n"
               "(Worker pid=1) INFO 12-27 18:12:01 [parallel_state.py:2510] "
               "rank 0 in world size 2 is assigned as DP rank 0, PP rank 0, PCP rank 0, "
               "TP rank 0, ETP rank 0, EP rank N/A, EPLB rank N/A\n"
               "(Worker_PP0 pid=1) INFO\n(Worker_PP1 pid=2) INFO")
        before = suite._mtp_snapshot(self._mtp_metrics(2, (2, 1, 0)), "ci-test", 3)
        metrics = self._mtp_metrics()
        after = suite._mtp_snapshot(metrics, "ci-test", 3)
        receipt = suite.mtp_evidence(case, log, before, after)
        self.assertEqual((receipt["drafts"], receipt["draft_tokens"], receipt["accepted_tokens"]), (4, 12, 6))
        self.assertEqual(receipt["accepted_by_position"], [3, 2, 1])
        self.assertEqual(receipt["verified_by_position"], [4, 4, 4])
        self.assertEqual(receipt["pp_ranks"], [0, 1])
        # A rank mentioned in a message is not a second pipeline worker.
        for bad in (log.replace("(Worker_PP1", "logger: PP rank 1 (Worker_PP1"),
                    log.replace("pid=2", "pid=1"), log.replace("PP1", "PP1_TP0"),
                    log.replace("pid=3", "pid=1"), log.replace("world size 2", "world size 4"),
                    log.replace("pipeline_parallel_size': 2", "pipeline_parallel_size': 1"),
                    log.replace("PP1", "PP1_BAD"), log + "\n(Worker_PP1 pid=3) INFO"):
            with self.subTest(bad=bad), self.assertRaises(suite.SuiteError):
                suite.mtp_evidence(case, bad, before, after)
        for bad in (log.replace("PP1", "PP0"), log.replace("tokens=3", "tokens=1"),
                    log.replace("size=2", "size=1"), log.replace("'mtp'", "'draft_model'")):
            with self.assertRaises(suite.SuiteError):
                suite.mtp_evidence(case, bad, before, after)
        for end, reason in (
            (self._mtp_metrics(2, (2, 1, 0)), "no speculative decoding"),
            (self._mtp_metrics(1, (1, 0, 0)), "counter reset"),
            (metrics.replace("} 18", "} 17", 1), "draft width"),
            (self._mtp_metrics(6, (2, 1, 0)), "missing acceptance"),
            (self._mtp_metrics(6, (5, 0, 0)), "counter reset"),
            # Each snapshot is a plausible prefix, but the window [1, 2, 0] is impossible.
            (self._mtp_metrics(6, (3, 3, 0)), "inconsistent draft"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                suite.mtp_evidence(case, log, before, suite._mtp_snapshot(end, "ci-test", 3))

    def test_mtp_parallel_layout_requires_the_requested_core_group(self):
        before = suite._mtp_snapshot(self._mtp_metrics(2, (2, 1, 0)), "ci-test", 3)
        after = suite._mtp_snapshot(self._mtp_metrics(), "ci-test", 3)
        cases = {c["id"]: c for filename in ("vllm_hcu_v036.json", "vllm_pp_mtp_v036.json",
                                              "vllm_qwen_mtp_v036.json")
                 for c in suite.load_models(suite.DEFAULT_MANIFEST.with_name(filename))}
        # Core prints the rank assignment before renaming the workers. TP1
        # has no _TP0 suffix. DCP partitions TP, it does not multiply world size.
        profiles = {
            "q36-35b-a3b-bf16-fa": ({"tensor_parallel_size": 2}, ("TP0_EP0", "TP1_EP1")),
            "q38-next-int8": ({"tensor_parallel_size": 4}, ("TP0_EP0", "TP1_EP1", "TP2_EP2", "TP3_EP3")),
            "pcp2-ep-mtp3": ({"prefill_context_parallel_size": 2}, ("PCP0_EP0", "PCP1_EP1")),
            "dcp2-ep-mtp3": ({"tensor_parallel_size": 2, "decode_context_parallel_size": 2},
                             ("TP0_DCP0_EP0", "TP1_DCP1_EP1")),
            "q36-bf16-pp2-tp2-ep-mtp3": ({"tensor_parallel_size": 2, "pipeline_parallel_size": 2},
                                         ("PP0_TP0_EP0", "PP0_TP1_EP1", "PP1_TP0_EP0", "PP1_TP1_EP1")),
        }
        for mid in ("pcp2-ep-mtp3", "dcp2-ep-mtp3"):
            profiles[mid + "-flashmla"] = profiles[mid]
        for mid, (axes, names) in profiles.items():
            case = cases[mid]
            pp, dcp = case.get("pp", 1), case.get("dcp", 1)
            args = dict(axes, enable_expert_parallel=True)
            startup = (f"[startup.py:96] non-default args: {args!r}\n"
                       "(EngineCore pid=60) INFO 12-27 18:11:19 [core.py:162] Initializing a V1 LLM engine "
                       "(v0.36.0) with config: model='/m', speculative_config=SpeculativeConfig(method='mtp', "
                       f"model='/m', num_spec_tokens=3), tensor_parallel_size={case['tp']}, "
                       f"pipeline_parallel_size={pp}, data_parallel_size=1, decode_context_parallel_size={dcp}, "
                       "dcp_comm_backend=ag_rs, enforce_eager=False\n"
                       "(Worker pid=63) INFO 12-27 18:12:01 [parallel_state.py:2510] "
                       f"rank 0 in world size {len(names)} is assigned as DP rank 0, PP rank 0, PCP rank 0, "
                       "TP rank 0, ETP rank 0, EP rank 0, EPLB rank N/A\n")
            workers = [f"(Worker_{name} pid={63 + i}) INFO model loaded\n" for i, name in enumerate(names)]
            log = startup + "".join(workers)
            with self.subTest(mid=mid):
                got = suite.mtp_evidence(case, log + workers[0], before, after)
                self.assertEqual(got["pp_ranks"], list(range(pp)))
            wrong = (log.replace("True", "False"), log.replace("EP1", "EP0"),
                     log.replace("pid=60", "pid=63"),
                     log.replace("EP rank 0", "EP rank N/A"),
                     log.replace("pid=63", "pid=99", 1),
                     log.replace("pid=64", "pid=63"), log.replace(workers[-1], ""),
                     log.replace("data_parallel_size=1", "data_parallel_size=2"),
                     log.replace(f"decode_context_parallel_size={dcp}", f"decode_context_parallel_size={3 - dcp}"),
                     log.replace("enforce_eager=False", "tensor_parallel_size=1"),
                     log.replace("enforce_eager=False", "enable_expert_parallel=False"),
                     log.replace("num_spec_tokens=3", "num_spec_tokens=1, num_spec_tokens=3"),
                     log.replace("speculative_config=", "nested_speculative_config="),
                     log.replace("speculative_config=", "speculative_config=None, speculative_config="),
                     log.replace("speculative_config=", "other=Cfg(speculative_config=").replace(
                         "3), tensor", "3)), tensor"),
                     log.replace("PP rank 0", "PP rank 1"), log + startup)
            for idx, bad in enumerate(wrong):
                with self.subTest(mid=mid, mutation=idx), self.assertRaises(suite.SuiteError):
                    suite.mtp_evidence(case, bad, before, after)

    def test_mtp_tp_only_checks_worker_group_and_implicit_ep_default(self):
        case = dict(tp=2, mtp=3)
        before = suite._mtp_snapshot(self._mtp_metrics(2, (2, 1, 0)), "ci-test", 3)
        after = suite._mtp_snapshot(self._mtp_metrics(), "ci-test", 3)
        log = ("[startup.py:96] non-default args: {'tensor_parallel_size': 2}\n"
               "(EngineCore pid=3) INFO 12-27 18:11:19 [core.py:162] Initializing a V1 LLM engine "
               "(v0.36.0) with config: speculative_config=SpeculativeConfig(method='mtp', num_spec_tokens=3), "
               "tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1, decode_context_parallel_size=1\n"
               "(Worker pid=1) INFO 12-27 18:12:01 [parallel_state.py:2510] "
               "rank 0 in world size 2 is assigned as DP rank 0, PP rank 0, PCP rank 0, "
               "TP rank 0, ETP rank 0, EP rank N/A, EPLB rank N/A\n"
               "(Worker_TP0 pid=1) INFO\n(Worker_TP1 pid=2) INFO")
        suite.mtp_evidence(case, log, before, after)
        for bad in (log.replace("TP1 pid", "TP1_EP1 pid"), log.replace("tensor_parallel_size=2", "tensor_parallel_size=1"),
                    log.replace("size': 2", "size': 2, 'enable_expert_parallel': True")):
            with self.subTest(bad=bad), self.assertRaises(suite.SuiteError):
                suite.mtp_evidence(case, bad, before, after)

    def test_short_mtp_probe_checks_verification_even_without_tail_acceptance(self):
        log = ("Initializing a V1 LLM engine (v0.36.0) with config: speculative_config=SpeculativeConfig(method='mtp', "
               "num_spec_tokens=3), pipeline_parallel_size=1")
        before = suite._mtp_snapshot(self._mtp_metrics(2, (2, 1, 0)), "ci-test", 3)
        text = self._mtp_metrics(6, (5, 3, 0))
        # The Rust frontend does not emit the counters in position order.
        after = suite._mtp_snapshot("\n".join(reversed(text.splitlines())), "ci-test", 3)
        report = suite.mtp_evidence({"mtp": 3}, log, before, after)
        self.assertEqual(report["accepted_by_position"], [3, 2, 0])
        self.assertEqual(report["verified_by_position"], [4, 4, 4])
        for bad in (log + "\n" + log, log + ", speculative_config=None",
                    log + ", pipeline_parallel_size=2",
                    log.replace("method='mtp'", "method='mtp', method='ngram'"),
                    log.replace("num_spec_tokens=3", "num_spec_tokens=1, num_spec_tokens=3"),
                    log.replace("num_spec_tokens=3", "extra=Config(num_spec_tokens=3)"),
                    log.replace("pipeline_parallel_size=1", "nested=Config(pipeline_parallel_size=1)")):
            with self.subTest(log=bad), self.assertRaises(suite.SuiteError):
                suite.mtp_evidence({"mtp": 3}, bad, before, after)
        rows = text.splitlines()
        last = next(row for row in rows if 'verified_tokens_per_pos' in row and 'position="2"' in row)
        for altered in ("", last.replace('position="2"', 'position="02"'),
                        last.replace("} 6", "} 5"), last.replace("} 6", "} 6.5"),
                        last + "\n" + last):
            with self.subTest(row=altered), self.assertRaises(ValueError):
                end = suite._mtp_snapshot(text.replace(last, altered), "ci-test", 3)
                suite.mtp_evidence({"mtp": 3}, log, before, end)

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
            "Initializing a V1 LLM engine (v0.36.0) with config: speculative_config=SpeculativeConfig(method='mtp', "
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

    def test_nested_fp8_shard_is_blocked_before_service_on_gfx936(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "shards").mkdir()
            index = root / "model.safetensors.index.json"
            name = "shards/weight.safetensors"
            (root / "config.json").write_text('{"dtype":"bfloat16","kv_cache_dtype":"fp8_ds_mla"}')
            index.write_text(json.dumps({"weight_map": {"a.weight": name}}))
            for dtype in ("I8", "F8_E4M3", "F8_E5M2"):
                header = json.dumps({"a.weight": {"dtype": dtype, "shape": [1],
                                                  "data_offsets": [0, 1]}}).encode()
                header += b" " * (-len(header) % 8)
                (root / name).write_bytes(len(header).to_bytes(8, "little") + header + b"0")
                if dtype == "I8":
                    self.assertFalse(suite.check_placement(root, {}, 1, arches=["gfx936"]))
                else:
                    with self.assertRaisesRegex(suite.SuiteError, "FP8 weights require gfx938"):
                        suite.check_placement(root, {}, 1, arches=["gfx936"])
                    self.assertTrue(suite.check_placement(root, {}, 1, arches=["gfx938"]))
            for invalid in ("../outside.safetensors", "missing.safetensors", None, []):
                index.write_text(json.dumps({"weight_map": {"a.weight": invalid}}))
                with self.assertRaises(suite.SuiteError):
                    suite.check_placement(root, {}, 1, arches=["gfx936"])

    def test_compression_config_checks_weights_independently_of_kv(self):
        group = {"weights": {"type": "float", "num_bits": 8}}
        config = {"text_config": {"compression_config": {"config_groups": {"linear": group}}}}
        self.assertTrue(suite._declares_fp8(config))
        group["weights"] = {"type": "int", "num_bits": 4}
        config["kv_cache_dtype"] = "fp8_ds_mla"
        self.assertFalse(suite._declares_fp8(config))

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
            layer = (f"\n(Worker_TP0_EP0 pid=42) INFO [utils.py:486] attention | 10 | "
                     f"QWEN4_EXP_QSA_HCU_FLASH_ATTN [kv_cache={kv}] | "
                     "language_model.model.layers.[3-39 (10)].self_attn")
            line += layer
            self.assertEqual(suite.runtime_evidence(case, line, {}),
                             {"dtype": "bfloat16", "kv_cache_dtype": kv})
            for bad in (" ".join(cmd), line.removesuffix(layer), line + layer.replace(kv, "other"),
                        line.replace(".self_attn", ".self_attn.indexer"),
                        line.replace(kv, "auto"), line.replace(kv, kv + "_extra"),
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
        owner = "(EngineCore pid=17) INFO 01-01 21:05:26 "
        init = owner + "[core.py:162] Initializing a V1 LLM engine (v0.36.0) with config: served_model_name=q\n"
        prefix = owner + "[v1/core/kv_cache_planning.py:1220] "
        tentative = (prefix + "Auto-fit max_model_len: reduced from 40960 to 32768 to fit in available KV cache "
                     "memory (3 GiB GPU); the final length is set after CUDA graph capture and warmup\n")
        final = prefix + "--max-model-len auto reduced max_model_len from 40960 to 16384 (2 GiB)."
        dump = init + tentative + final
        models = {"data": [{"id": "other", "max_model_len": 7}, {"id": "q", "max_model_len": 16384}]}
        evidence = suite.auto_fit_evidence(models, "q", dump)
        self.assertEqual(evidence["served"], 16384)
        self.assertEqual(len(evidence["decisions"]), 2)
        full = prefix + "Auto-fit max_model_len: full model context length 16384 fits in available KV cache memory (2 GiB GPU)"
        warmed = (prefix + "Auto-fit max_model_len: using max_model_len=16384, which fits in the KV cache "
                  "memory left after CUDA graph capture and warmup (4.87 GiB GPU).")
        for decision in (full, final, tentative + warmed,
                         prefix + "Auto-fit max_model_len: attention-free model, using derived max_model_len=16384",
                         final.replace("INFO", "WARNING") + " Requests longer than 16384 tokens will be rejected."):
            with self.subTest(decision=decision):
                self.assertEqual(suite.auto_fit_evidence(models, "q", init + decision)["served"], 16384)
        for bad in (init + tentative, init + full + "; the final length is set after CUDA graph capture and warmup",
                    init + final.replace("16384", "8192"), init + warmed.replace("pid=17", "pid=18"),
                    init + warmed + "\n" + final, init + final + "\n" + tentative, final + "\n" + init,
                    init + prefix + "Auto-fit max_model_len: using max_model_len=16384",
                    init + warmed + " " + final, init + warmed.replace("INFO", "DEBUG"),
                    init + final.replace("kv_cache_planning.py", "other.py")):
            with self.subTest(log=bad), self.assertRaises(suite.SuiteError):
                suite.auto_fit_evidence(models, "q", bad)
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

    def test_bad_statistics_never_hide_behind_valid_graph_coverage(self):
        start = "Graph capturing finished in 2 secs\n"
        table = ("- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n"
                 "| Unpadded Tokens | Padded Tokens | Num Paddings | Runtime Mode | Count |\n"
                 "|-----------------|---------------|--------------|--------------|-------|\n")
        valid = "| 1 | 1 | 0 | FULL | 1 |\n| 5 | 8 | 3 | PIECEWISE | 2 |\n"
        self.assertEqual(suite.graph_evidence(start + table + valid)["verdict"], "PASS")
        for extra in ("**CUDAGraph Stats:**\n| invalid |\n",
                      "(APIServer pid=19) INFO [cuda_graph.py:122] | 1 | 1 | 0 | FULL | 1 |\n",
                      "3 | 5 | 2 | FULL | 9 |\n"):
            with self.subTest(extra=extra):
                self.assertEqual(suite.graph_evidence(start + table + valid + extra)["verdict"], "FAIL")
        for bad in ("| 0 | 1 | 1 | NONE | 1 |", "| 1 | 1 | 0 | FULL | 0 |",
                    "| 2 | 1 | -1 | FULL | 1 |", "| 3 | 5 | 1 | NONE | 1 |",
                    "| 3 | 5 | 2 | BAD | 1 |", "| 1 | 1 | 0 | FULL | -1 |",
                    "| invalid |", "| 1 | 1 | 0 | FULL | 1 | trailing",
                    "| 1 | 1 | 0 | FULL | 1 | 2 |", "| 1 | x | 0 | FULL | 1 |",
                    "| 1 | 1 | 0 | FULL | 3", "|---|broken|", "| Unpadded Tokens | extra |"):
            for rows in (bad + "\n" + valid, valid + "\x1b[31m" + bad + "\x1b[0m\r\n"):
                with self.subTest(rows=rows):
                    log = start + table + rows
                    report = suite.graph_evidence(log, previous_log=start)
                    self.assertEqual(report["verdict"], "FAIL")
                    self.assertIn("invalid graph statistics row", report["coverage_issues"])
                    self.assertEqual(suite.probe_graph_window(start.encode(), log.encode())["verdict"], "FAIL")

    def test_worker_graph_statistics_require_one_complete_dispatch_per_marker(self):
        prefix = "HCU worker dispatch dp=0 rank=0 - Mode: FULL_AND_PIECEWISE **CUDAGraph Stats:** "
        start = "Graph capturing finished in 2 secs\n"
        full = prefix + "| 1 | 1 | 0 | FULL | 1 |\n"
        pw = prefix + "| 5 | 8 | 3 | PIECEWISE | 1 |\n"
        self.assertEqual(suite.graph_evidence(start + full + pw)["verdict"], "PASS")
        self.assertEqual(suite.graph_evidence(start + "| unrelated table |\n" + full + pw)["verdict"], "PASS")
        self.assertEqual(suite.graph_evidence(start + full + pw.replace("dp=0", "dp=1"))["verdict"], "PASS")
        for rows in (full + pw.rstrip() + " extra\n", full + pw + "| invalid |\n",
                     full + pw.replace("dp=0 rank=0 - Mode: FULL_AND_PIECEWISE", "dp=oops"),
                     "(Worker_TP0 pid=7) " + full + "(Worker_TP0 pid=8) " + pw,
                     full + pw.replace("rank=0", "rank=1"),
                     full + pw + prefix + "|---|---|---|---|---|\n",
                     full.replace("FULL | 1", "FULL | 2") + pw + prefix + "| bad |\n"):
            with self.subTest(rows=rows):
                with self.assertRaisesRegex(suite.SuiteError, "invalid worker dispatch"):
                    suite.graph_evidence(start + rows)

    def test_single_dp_probe_rejects_other_workers_without_restricting_shared_parser(self):
        for tp in (1, 2, 4):
            self.assertEqual(suite.graph_output_rank(dict(tp=tp, enable_expert_parallel=tp > 1)), 0)
        self.assertEqual(suite.graph_output_rank(dict(tp=2, pp=2, pcp=2)), 4)
        before = (b"[startup.py:96] non-default args: {'tensor_parallel_size': 2}\n"
                  b"(EngineCore pid=10) INFO 12-28 08:00:00 [core.py:162] Initializing a V1 LLM engine "
                  b"(v0.36.0) with config: model='q', tensor_parallel_size=2, pipeline_parallel_size=1, "
                  b"data_parallel_size=1, decode_context_parallel_size=1, dcp_comm_backend=ag_rs\n"
                  b"(Worker_TP1 pid=8) INFO loading weights\n"
                  b"(Worker_TP0 pid=7) INFO Graph capturing finished in 2 secs\n")
        marker = (b"(Worker_TP0 pid=7) INFO 12-28 08:01:00 [vllm_graph_worker.py:46] "
                  b"HCU worker dispatch dp=0 rank=0 - Mode: FULL_AND_PIECEWISE **CUDAGraph Stats:** ")
        full = marker + b"| 4 | 4 | 0 | FULL | 1 |\n"
        pw = marker + b"| 5 | 8 | 3 | PIECEWISE | 1 |\n"
        self.assertEqual(suite.probe_graph_window(before, before + full + pw)["verdict"], "PASS")
        # Keep the stated rank and row counts consistent, including warmup.
        # A dispatch must not provide its own PID registration.
        for bad in (b"Worker_TP1 pid=8", b"Worker_TP1 pid=7", b"Worker_TP0 pid=9", b"Worker pid=7"):
            rows = (full + pw).replace(b"Worker_TP0 pid=7", bad)
            with self.subTest(source=bad), self.assertRaisesRegex(suite.SuiteError, "probe worker"):
                suite.probe_graph_window(before + rows, before + rows * 2)
        for rows in (full + pw.replace(b"dp=0", b"dp=7"), (full + pw).replace(b"rank=0", b"rank=1")):
            with self.subTest(rows=rows):
                self.assertEqual(suite.graph_evidence((before + rows).decode())["verdict"], "PASS")
                with self.assertRaises(suite.SuiteError):
                    suite.probe_graph_window(before, before + rows)

    def test_single_gpu_mp_probe_requires_an_independent_worker_identity(self):
        startup = (b"[startup.py:96] non-default args: {'distributed_executor_backend': 'mp'}\n"
                   b"(EngineCore pid=60) INFO 12-28 08:00:00 [core.py:162] Initializing a V1 LLM engine "
                   b"(v0.36.0) with config: model='q', tensor_parallel_size=1, pipeline_parallel_size=1, "
                   b"data_parallel_size=1, decode_context_parallel_size=1, dcp_comm_backend=ag_rs\n")
        worker = b"(Worker pid=63) INFO 12-28 08:00:01 [model_runner.py:473] "
        load = worker + b"Model loading took 2.0 GiB memory and 1.000000 seconds\n"
        capture = b"Graph capturing finished in 2 secs, took 0.25 GiB\n"
        marker = (b"(Worker pid=63) INFO 12-28 08:01:00 [vllm_graph_worker.py:46] "
                  b"HCU worker dispatch dp=0 rank=0 - Mode: FULL_AND_PIECEWISE **CUDAGraph Stats:** ")
        rows = marker + b"| 4 | 4 | 0 | FULL | 1 |\n" + marker + b"| 5 | 8 | 3 | PIECEWISE | 1 |\n"
        engine_rows = rows.replace(b"Worker pid=63", b"EngineCore pid=60")
        weights = worker.replace(b"model_runner", b"default_loader") + b"Loading weights took 1.25 seconds\n"
        for evidence in (load + capture, weights + capture, worker + capture):
            before = startup + evidence
            result = suite.probe_graph_window(before, before + rows)
            self.assertEqual(result["verdict"], "PASS")
            self.assertEqual(suite.recheck_probe_window(before + rows, result), result)
        for evidence, delta in ((load, engine_rows), (load, rows.replace(b"pid=63", b"pid=64")),
                                (load + load.replace(b"pid=63", b"pid=64"), rows),
                                (load.replace(b"pid=63", b"pid=60"), rows.replace(b"pid=63", b"pid=60")),
                                (rows, rows), (b"(Worker pid=63) INFO initializing\n" + rows, rows)):
            before = startup + evidence + capture
            with self.subTest(evidence=evidence), self.assertRaisesRegex(suite.SuiteError, "probe worker"):
                suite.probe_graph_window(before, before + delta)
        before = startup.replace(b"'mp'", b"'uni'") + capture
        self.assertEqual(suite.probe_graph_window(before, before + engine_rows)["verdict"], "PASS")
        with self.assertRaisesRegex(suite.SuiteError, "probe worker"):
            suite.probe_graph_window(before + load, before + load + rows)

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
        columns = "| Unpadded Tokens | Padded Tokens | Num Paddings | Runtime Mode | Count |\r\n"
        window = start + header + prefix + "\r\n" + prefix + columns + full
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
            return suite._service_graph_metrics(text, command)

        evidence = observe(log)
        debug = log.replace("[rocm.py:1188]", "\x1b[90m[platforms/rocm.py:1188]\x1b[0m")
        self.assertEqual(observe(debug), evidence)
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

    def test_graph_window_rejects_conflicting_worker_capture_fallback(self):
        warning = ("[compilation.py:1656] Cudagraph mode FULL_AND_PIECEWISE requires "
                   "piecewise capture, but the loaded model provides neither a compiled "
                   "submodule nor breakable CUDA graphs. Overriding to FULL_DECODE_ONLY.\n")
        capture = "Graph capturing finished in 7 secs\n"
        start = warning * 2 + capture
        table = ("- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n"
                 "| 4 | 4 | 0 | FULL | 32 |\n| 8 | 8 | 0 | PIECEWISE | 1 |\n")
        # Even if both kinds of dispatch appear, the Worker rejected the mode.
        report = suite.graph_evidence(start + table, previous_log=start)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["worker_adjustments"], [
            dict(requested="FULL_AND_PIECEWISE", backend="Core", resolved="FULL_DECODE_ONLY")
        ])
        self.assertEqual(report["coverage_issues"], [
            "Core changed FULL_AND_PIECEWISE to FULL_DECODE_ONLY"
        ])
        clean = suite.graph_evidence(capture + table, previous_log=capture)
        self.assertEqual(clean["verdict"], "PASS")
        self.assertNotIn("worker_adjustments", clean)

    def test_core_graph_override_survives_colored_and_debug_logs(self):
        capture = "Graph capturing finished in 7 secs\n"
        table = ("- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n"
                 "| 4 | 4 | 0 | FULL | 32 |\n| 8 | 8 | 0 | PIECEWISE | 1 |\n")
        message = ("Cudagraph mode FULL_AND_PIECEWISE requires piecewise capture, "
                   "but the loaded model provides neither a compiled submodule nor "
                   "breakable CUDA graphs. Overriding to FULL_DECODE_ONLY.\n")
        for filename in ("compilation.py", "config/compilation.py"):
            for color in (False, True):
                source = f"[{filename}:1656]"
                if color:
                    source = f"\x1b[90m{source}\x1b[0m"
                prefix = f"(Worker_TP0 pid=52) WARNING 12-31 10:12:13 {source} "
                start = prefix + message + capture
                for window in (False, True):
                    with self.subTest(filename=filename, color=color, window=window):
                        report = suite.graph_evidence(start + table, previous_log=start if window else None)
                        self.assertEqual(report["verdict"], "FAIL")
                        self.assertEqual(report["worker_adjustments"], [
                            dict(requested="FULL_AND_PIECEWISE", backend="Core", resolved="FULL_DECODE_ONLY")
                        ])
                        control = prefix.replace(filename, "other/compilation.py") + message + capture
                        clean = suite.graph_evidence(control + table, previous_log=control if window else None)
                        self.assertEqual(clean["verdict"], "PASS")
                        self.assertNotIn("worker_adjustments", clean)
                receipt = suite.probe_graph_window(start.encode(), (start + table).encode())
                self.assertEqual(receipt["verdict"], "FAIL")
                self.assertEqual(receipt["start_byte"], len(start.encode()))
                self.assertEqual(receipt["worker_adjustments"][0]["resolved"], "FULL_DECODE_ONLY")
        # A visually identical prefix from a different recording is still invalid.
        with self.assertRaisesRegex(suite.SuiteError, "append-only"):
            suite.graph_evidence(start + table, previous_log=start.replace("\x1b[0m", ""))

    def test_graph_frontend_applies_to_both_arms_without_overriding_pinned_cases(self):
        manifest = suite.DEFAULT_MANIFEST.with_name("vllm_qwen_mtp_v036.json")
        for frontend in ("rust", "python"):
            with self.subTest(frontend=frontend), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(suite.importlib.metadata, "version", return_value="test"), \
                    patch.object(suite, "run_case", return_value={}) as launch, \
                    patch.object(suite, "compare_graphs", return_value={"gates": {}, "verdict": "PASS"}):
                self.assertEqual(suite.main(["q4-ple-w4a8", "--manifest", str(manifest), "--out", tmp,
                                             "--devices", "0,1", "--graph-frontend", frontend,
                                             "--compare-graphs", "--probe-logprobs"]), 0)
                arms = [call.args[0] for call in launch.call_args_list]
                self.assertEqual([arm["eager"] for arm in arms], [True, False])
                for arm in arms:
                    self.assertIs(arm["rust"], frontend == "rust")
                    cmd = suite.server_argv(arm, "/m", 1234, "m")
                    self.assertEqual("--worker-extension-cls" in cmd, arm["rust"] and not arm["eager"])
                self.assertEqual(json.loads((Path(tmp)/"summary.json").read_text())["graph_frontend"], frontend)

        cases = [{"id": "a"}, {"id": "b", "rust": False}]
        with patch.object(suite, "load_models", return_value=cases), patch.object(suite, "run_case") as launch:
            for args in ([], ["--compare-frontends"], ["--compare-graphs", "a", "b"]):
                with self.assertRaises(SystemExit):
                    suite.main(["--graph-frontend", "rust", *args])
            launch.assert_not_called()

    @staticmethod
    def _launch(record, eager):
        names = {"eager": "eager-alias", "graph": "graph-alias"}
        name = names["eager" if eager else "graph"]
        case = dict(tp=1, verify_graphs=True, eager=eager, rust=record.get("rust_requested"))
        return dict(id="demo", model_path="/m", graph_services=names, served_model_name=name,
                    command=suite.server_argv(case, "/m", 8100 if eager else 8101, name))

    @staticmethod
    def _graph_run(record, **overrides):
        record.update(ModelSuiteTests._launch(record, True))
        start = b"Graph capturing finished in 2 secs\n"
        log = (start + b"- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n"
               b"| 5 | 8 | 3 | PIECEWISE | 2 |\n| 4 | 4 | 0 | FULL | 2 |\n")
        return dict(record, **ModelSuiteTests._launch(record, False),
                    gates={**record["gates"], "G5-graph": "PASS"},
                    graphs=suite.graph_evidence(log.decode()),
                    probe_graph_window=suite.probe_graph_window(start, log), **overrides)

    def test_original_prefill_must_use_first_compatible_capture_size(self):
        key = suite.PREFILL_SIZES
        for rust in (False, True):
            run = self._graph_run({"gates": {}, "rust_requested": rust})
            if rust:
                for view in ("graphs", "probe_graph_window"):
                    run[view]["source"] = "worker_dispatch"
            for sizes, padded, ok in (([1, 2, 8], 8, True), ([1, 2, 5, 8], 5, True),
                                      ([1, 2, 4, 8], 6, False), ([1, 2, 5, 8], 8, False),
                                      ([1, 2, 4], 8, False), ([True, 8], 8, False),
                                      ([8, 8], 8, False), ([], 8, False), (None, 8, False)):
                with self.subTest(rust=rust, sizes=sizes, padded=padded):
                    # FULL uses a separate decode grid. Its size 4 need not occur here.
                    for view in ("graphs", "probe_graph_window"):
                        for row in run[view]["batches"]:
                            if row["mode"] == "PIECEWISE":
                                row["padded"] = padded
                    run["runtime"] = {key: sizes}
                    self.assertIs(suite._probe_window_passed(run), ok)
            run["runtime"] = {}
            for option in (["--performance-mode", "interactivity"],
                           ["--compilation-config", json.dumps({key: [1, 2, 8]})]):
                self.assertFalse(suite._probe_window_passed(dict(run, command=option)))
            run["runtime"] = {key: [1, 2, 8]}
            for option in (["--compilation-config"], ["--compilation-config", "broken"],
                           ["--compilation-config", json.dumps({key: [1, 2, 4, 8]})]):
                self.assertFalse(suite._probe_window_passed(dict(run, command=option)))

    def test_recheck_uses_actual_engine_grid_even_on_default_runs(self):
        start = (b"Initializing a V1 LLM engine: compilation_config={'prefill_cudagraph_capture_token_sizes': "
                 b"[1, 2, 4, 8]}\nGraph capturing finished in 2 secs\n")
        log = (start + b"- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n"
               b"| 5 | 8 | 3 | PIECEWISE | 2 |\n| 4 | 4 | 0 | FULL | 2 |\n")
        window = suite.probe_graph_window(start, log)
        self.assertEqual(window["verdict"], "PASS")
        self.assertEqual(suite.recheck_probe_window(log, window), window)
        # Keep window bytes and offsets identical. Only the engine's grid changes.
        for wrong in (b"1, 2, 5, 8", b"1, 2, 4, 7", b"1, 2, 4, 4"):
            with self.subTest(wrong=wrong), self.assertRaises(suite.SuiteError):
                suite.recheck_probe_window(log.replace(b"1, 2, 4, 8", wrong), window)

    def test_compiler_diagnostic_is_separate_from_default_and_eager(self):
        case = {"id": "demo", "tp": 1}
        record = {"verdict": "PASS", "model_config_sha256": "a", "graph_probes": [" 3", " 9"],
                  "gates": dict.fromkeys(suite.GATES, "PASS"), "rust_requested": False,
                  "responses": {k: {"usage": {"prompt_tokens": 7}} for k in suite.GATES[1:]}}
        for backend in (None, "eager", "inductor"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(suite, "load_models", return_value=[case]), \
                    patch.object(suite.importlib.metadata, "version", return_value="test"), \
                    patch.object(suite, "run_case", side_effect=[record, self._graph_run(record)]) as run:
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

    def test_graph_gate_excludes_warmup_and_diagnostic_replay(self):
        mode = b"- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n"
        prefill = b"| 5 | 8 | 3 | PIECEWISE | 2 |\n"
        before = b"Graph capturing finished in 2 secs\n" + mode + prefill
        for diagnostic in (False, True):
            for original_prefill in (False, True):
                with self.subTest(diagnostic=diagnostic, original_prefill=original_prefill), \
                        tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    (root / "config.json").write_text("{}")
                    log = root / "server.log"
                    log.write_bytes(before)
                    after = before + mode + b"| 4 | 4 | 0 | FULL | 2 |\n"
                    if original_prefill:
                        after += prefill

                    def probe(*args, replay_of=None, **kwargs):
                        log.write_bytes(after if replay_of is None else after + mode + prefill)
                        return [" 3", " 9"]

                    case = dict(id="fake", path=".", tp=1, verify_graphs=True, probe_logprobs=diagnostic)
                    with patch.object(suite, "OwnedServer") as owned, patch.object(suite, "wait_ready"), \
                            patch.object(suite, "require_free_port"), patch.object(suite.time, "sleep"), \
                            patch.object(suite, "exercise_graphs", side_effect=probe), \
                            patch.object(suite, "chat", return_value={"choices": [
                                {"message": {"content": "okay"}, "finish_reason": "stop"}]}):
                        process = owned.return_value.__enter__.return_value.process
                        process.pid, process.args, process.poll.return_value = 1, ["mock"], None
                        run = suite.run_case(case, root, root, devices=[0], port=1234,
                                             _command_builder=lambda *args: ["mock"])
                    self.assertNotIn("error", run)
                    self.assertEqual(run["gates"]["G5-graph"], "PASS" if original_prefill else "FAIL")
                    self.assertEqual(run["probe_graph_window"], suite.probe_graph_window(before, after))
                    # Retain the service-wide counters for existing reports.
                    self.assertEqual(run["graphs"], suite.graph_evidence(after.decode()))
                    self.assertEqual(run["graphs"]["verdict"], "PASS")

    def test_graph_pair_rejects_foreign_engine_before_probes(self):
        for eager in (True, False):
            with self.subTest(eager=eager), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                (root / "config.json").write_text("{}")
                case = dict(id="pair", path=".", tp=2, eager=eager, verify_graphs=True,
                            _graph_services={"eager": "first", "graph": "second"})
                alias = "first" if eager else "second"
                startup = ("(EngineCore pid=3) INFO [core.py:162] Initializing a V1 LLM engine "
                           f"(v0.36.0) with config: model={str(root)!r}, tensor_parallel_size=2, "
                           f"enforce_eager={eager}, served_model_name={alias}")
                for original, replacement in (("tensor_parallel_size=2", "tensor_parallel_size=1"),
                                               (f"enforce_eager={eager}", f"enforce_eager={not eager}"),
                                               (alias, "foreign"), (repr(str(root)), "'other'")):
                    (root / "server.log").write_text(startup.replace(original, replacement))
                    with patch.object(suite, "OwnedServer") as owner, patch.object(suite, "wait_ready"), \
                            patch.object(suite, "require_free_port"), patch.object(suite, "chat") as chat:
                        owner.return_value.__enter__.return_value.process.pid = 3
                        chat.side_effect = suite.SuiteError("unexpected request before checking the engine")
                        run = suite.run_case(case, root, root, devices=[0, 1], port=1234,
                                             _command_builder=lambda *args: ["mock"])
                    chat.assert_not_called()
                    self.assertEqual(run["gates"]["G1-launch"], "FAIL")
                    self.assertIn("inconsistent engine", run["error"])

    def test_graph_pair_binds_launch_roles_settings_and_service_names(self):
        ref = {"verdict": "PASS", "model_config_sha256": "a", "graph_probes": [" 3", " 9"],
               "gates": dict.fromkeys(suite.GATES, "PASS"), "rust_requested": False,
               "responses": {k: {"usage": {"prompt_tokens": 7}} for k in suite.GATES[1:]}}
        graph = self._graph_run(ref)
        self.assertEqual(suite.compare_graphs(ref, graph)["verdict"], "PASS")
        cmd = graph["command"]
        incomplete = {key: value for key, value in ref.items() if key != "graph_services"}
        for wrong in (incomplete, graph, dict(ref, command=cmd), dict(ref, command=None),
                      dict(ref, served_model_name=graph["served_model_name"]),
                      dict(ref, graph_services={"eager": "eager-alias", "graph": "another"}),
                      dict(ref, model_path="/other"), dict(ref, id="other")):
            with self.subTest(wrong=wrong):
                self.assertEqual(suite.compare_graphs(wrong, graph)["gates"]["G5-graph"], "FAIL")
        for extra in (["--attention-backend", "TRITON_ATTN"], ["--kv-cache-dtype", "fp8_e5m2"],
                      ["--max-model-len", "1024"], ["--kv-cache-memory-bytes", "4096"],
                      ["--port", "8101"], ["--enforce-eager"], ["--cudagraph-metrics"],
                      ["--worker-extension-cls", "other"], ["--compilation-config", "{}"]):
            with self.subTest(extra=extra):
                other = dict(graph, command=cmd + extra)
                self.assertEqual(suite.compare_graphs(ref, other)["verdict"], "FAIL")

    def test_graph_launch_equivalence_keeps_only_intentional_differences(self):
        for rust in (False, True):
            for compiler in (None, {"backend": "eager"}, suite.SILU_CONFIG,
                             {suite.PREFILL_SIZES: [1, 2, 4, 8]},
                             {**suite.SILU_ROPE_CONFIG, suite.PREFILL_SIZES: [1, 2, 4, 8]}):
                with self.subTest(rust=rust, compiler=compiler):
                    runs = []
                    for eager in (True, False):
                        case = dict(tp=2, rust=rust, eager=eager, verify_graphs=True,
                                    attention_backend="FLASH_ATTN", compilation_config=compiler)
                        arm = dict(self._launch({"rust_requested": rust}, eager), rust_requested=rust)
                        arm["command"] = suite.server_argv(case, "/m", 8100, arm["served_model_name"])
                        runs.append(arm)
                    self.assertTrue(suite._same_graph_pair(*runs))
                    self.assertFalse(suite._same_graph_pair(*reversed(runs)))
                    cmd = runs[1]["command"]
                    cmd[cmd.index("FLASH_ATTN")] = "TRITON_ATTN"
                    self.assertFalse(suite._same_graph_pair(*runs))

    def test_graph_pair_rejects_changed_inputs_outputs_and_missing_evidence(self):
        r = {"verdict": "PASS", "model_config_sha256": "a", "graph_probes": [" 3", " 9"],
             "gates": dict.fromkeys(suite.GATES, "PASS"), "rust_requested": False,
             "responses": {k: {"usage": {"prompt_tokens": 7}, "choices": ["a"]}
                           for k in suite.GATES[1:]}}
        default = self._graph_run(r)
        self.assertEqual(suite.compare_graphs(r, default)["verdict"], "PASS")
        mixed = dict(default, chat_options={"presence_penalty": 1.5})
        self.assertEqual(suite.compare_graphs(r, mixed)["gates"]["G1-launch"], "FAIL")
        for key in ("FA_BATCH_INVARIANCE_ENABLE", "VLLM_BATCH_INVARIANT"):
            diag = {"batch_invariance_env": {key: "1"}}
            with self.subTest(setting=key):
                for arm in (r, dict(r, batch_invariance_env={}), dict(r, batch_invariance_env={key: "0"})):
                    report = suite.compare_graphs(arm, dict(default, **diag))
                    self.assertEqual(report["verdict"], "FAIL")
                    self.assertEqual(report["gates"]["G5-graph"], "FAIL")
                paired = suite.compare_graphs(dict(r, **diag), dict(default, **diag))
                self.assertEqual(paired["verdict"], "PASS")
        python = dict(r, runtime={"frontend": "python"})
        self.assertEqual(suite.compare_graphs(python, self._graph_run(python))["verdict"], "PASS")
        no_window = dict(default)
        del no_window["probe_graph_window"]
        for other in (dict(r, graphs={"verdict": "PASS"}), dict(r, graphs=default["graphs"]),
                      no_window, dict(default, gates=r["gates"])):
            with self.subTest(other=other):
                report = suite.compare_graphs(r, other)
                self.assertEqual(report["verdict"], "FAIL")
                self.assertEqual(report["gates"]["G5-graph"], "FAIL")
                self.assertTrue(report["probe_parity"])
        for eager in (python, dict(r, rust_requested=True), dict(r, runtime={"frontend": "rust"}),
                      dict(r, rust_requested=None), {k: v for k, v in r.items() if k != "rust_requested"}):
            with self.subTest(eager=eager):
                self.assertEqual(suite.compare_graphs(eager, default)["gates"]["G5-graph"], "FAIL")
        for changed in (r, dict(default, model_config_sha256="b"), dict(default, responses={}),
                        dict(default, graph_probes=[" 4", " 9"]), dict(default, verdict="FAIL")):
            self.assertEqual(suite.compare_graphs(r, changed)["verdict"], "FAIL")

    def test_batch_invariance_records_only_the_two_known_flags(self):
        with patch.dict(os.environ, {"UNRELATED": "unused"}, clear=True):
            self.assertEqual(suite.batch_invariance_env(), {})
            os.environ["FA_BATCH_INVARIANCE_ENABLE"] = "1"
            self.assertEqual(suite.batch_invariance_env(), {"FA_BATCH_INVARIANCE_ENABLE": "1"})
            os.environ["VLLM_BATCH_INVARIANT"] = "invalid"
            with self.assertRaises(ValueError):
                suite.batch_invariance_env()

    def test_graph_probe_diagnostics_preserve_exact_parity(self):
        eager = {"verdict": "PASS", "model_config_sha256": "a",
                 "gates": dict.fromkeys(suite.GATES, "PASS"), "rust_requested": False,
                 "graph_probes": [" 3\n1", " 9\n9"],
                 "responses": {k: {"usage": {"prompt_tokens": 7}, "choices": ["ok"]}
                               for k in suite.GATES[1:]}}
        default = self._graph_run(eager)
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
            record = {"verdict": "PASS", "model_config_sha256": "a", "served_model_name": model,
                      "gates": dict.fromkeys((*suite.GATES, "probe-logprobs"), "PASS"),
                      "responses": {k: {"usage": {"prompt_tokens": 5}} for k in suite.GATES[1:]},
                      "rust_requested": False, "graph_probes": original,
                      "probe_logprobs": replay, "probe_receipts": receipts}
            if model == "graph-alias":
                return self._graph_run(record)
            return dict(record, **self._launch(record, True))

        eager = arm("eager-alias", [" 3"])
        graph = json.loads(json.dumps(arm("graph-alias", [" 3"])))
        self.assertEqual(suite.compare_graphs(eager, graph)["verdict"], "PASS")
        window = graph["probe_graph_window"]
        missing = dict(graph)
        del missing["probe_graph_window"]
        foreign = [dict(row, tokens=3) for row in window["batches"]]
        for other in (missing, dict(graph, probe_graph_window=None),
                      dict(graph, rust_requested=True),
                      dict(graph, gates={**graph["gates"], "G5-graph": "FAIL"}),
                      dict(graph, probe_graph_window=dict(window, batches=foreign)),
                      dict(graph, probe_graph_window=dict(window, verdict="FAIL")),
                      dict(graph, probe_graph_window=dict(window, source="worker_dispatch")),
                      dict(graph, probe_graph_window=dict(window, end_byte=0)),
                      dict(graph, probe_graph_window=dict(window, sha256="")),
                      dict(graph, probe_graph_window=dict(window, batches=window["batches"][:1]))):
            with self.subTest(window=other.get("probe_graph_window")):
                result = suite.compare_graphs(eager, other)
                self.assertEqual(result["gates"]["G5-graph"], "FAIL")
                self.assertEqual(result["verdict"], "FAIL")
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
                  "responses": response, "rust_requested": False,
                  "graph_probes": [" 3", " 9."],
                  "probe_logprobs": [[{"token": " 3"}], [{"token": " 9"}, {"token": "."}]]}
        other = self._graph_run(record, graph_probes=[" 3", " 9\n"],
                                probe_logprobs=[[{"token": " 3"}], [{"token": " 9"}, {"token": "\n"}]])
        result = suite.compare_graphs(record, other)
        self.assertEqual(result["probe_differences"][0]["first_diff_char"], 2)
        self.assertEqual(result["token_differences"][0]["first_diff_token"], 1)
        self.assertEqual(result["gates"]["G5-graph"], "FAIL")
        self.assertEqual(result["verdict"], "FAIL")
        shorter = self._graph_run(record, graph_probes=[" 3", " 9"],
                                  probe_logprobs=[[{"token": " 3"}], [{"token": " 9"}]])
        diff = suite.compare_graphs(record, shorter)["token_differences"][0]
        self.assertEqual(diff["first_diff_token"], 1)
        self.assertIsNone(diff["default"])
        missing = self._graph_run(dict(record, gates=dict.fromkeys(suite.GATES, "PASS")))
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
        eager = {"verdict": "PASS", "model_config_sha256": "a", "rust_requested": False,
                 "gates": dict.fromkeys((*suite.GATES, "probe-logprobs"), "PASS"),
                 "responses": {k: {"usage": {"prompt_tokens": 5}} for k in suite.GATES[1:]},
                 "graph_probes": [" 3", " 9"], "probe_logprobs": [[first], [second]]}
        graph = self._graph_run(eager, probe_logprobs=[[self._top5_step(" 3", tail="F")],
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
                               ("truncated", "FAIL"), ("warmup-limit", "FAIL"), ("foreign", "FAIL")):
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
                    self.assertEqual(set(saved["errors"]), {"warmup", *suite.GATES[1:]})
                if mode == "warmup-limit":
                    self.assertEqual(saved["gates"]["warmup"], "FAIL")
                    self.assertEqual(set(saved["responses"]), set(suite.GATES[1:]))
                    self.assertIn("finish_reason=length", saved["errors"]["warmup"])
                    self.assertTrue(all(saved["gates"][key] == "PASS" for key in suite.GATES))
                    self.assertEqual(suite._paired_gates(saved, saved)["warmup"], "FAIL")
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
    if command == ['rocm-smi']:
        command = [sys.executable, '-c', "print('0 0 0 0 0 0% 0%')"]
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
