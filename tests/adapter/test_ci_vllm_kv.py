# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for manual single-HCU FP8 KV qualification."""

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

from ci import vllm_kv_report as kv
from tools import vllm_model_suite as suite

ROOT = Path(__file__).resolve().parents[2]
FORMATS = {"gfx928": "fp8_e5m2", "gfx936": "fp8_e5m2", "gfx92a": "fp8_e4m3",
           "gfx938": "fp8_e4m3", "gfx946": "fp8_e4m3"}
GRAPH_LOG = ("Graph capturing finished in 2 secs\n- Mode: FULL_AND_PIECEWISE\n"
             "**CUDAGraph Stats:**\n| 1 | 1 | 0 | FULL | 12 |\n| 6 | 8 | 2 | PIECEWISE | 2 |\n")


def _attention_row(count, layers, fmt):
    return (f"(EngineCore pid=17) INFO attention | {count} | FLASH_ATTN [kv_cache={fmt}] | "
            f"model.layers.{layers}.self_attn.attn\n")


def _write_weight(path, dtype):
    size = {"BF16": 2, "I8": 1}[dtype]
    header = json.dumps({"layer.q_proj.weight": {"dtype": dtype, "shape": [1, 1],
                                                  "data_offsets": [0, size]}}).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(size))


class KVQualificationTests(unittest.TestCase):
    def test_exact_context_and_first_overflow(self):
        from tools import vllm_context_limit as check

        def exercise(fault=None):
            def send(path, body):
                if path == "/v1/models":
                    rows = [{"id": "served", "max_model_len": 8}]
                    if fault == "duplicate":
                        rows *= 2
                    return 200, {"data": rows}
                if path == "/tokenize":
                    return 200, {"tokens": [True] if fault == "bad-id" else [3, 7, 8]}
                self.assertEqual(path, "/v1/completions")
                self.assertFalse(body["add_special_tokens"])
                self.assertEqual(body["max_tokens"], 1)
                if len(body["prompt"]) == 8:
                    self.assertEqual(body["prompt"], [3, 7, 8, 3, 7, 8, 3, 7])
                    if fault in ("rust", "other-length", "other-param"):
                        n = 7 if fault == "other-length" else 8
                        param = "input_tokens" if fault != "other-param" else "max_tokens"
                        msg = (f"This model's maximum context length is {n} tokens. However, your "
                               f"prompt fills it with {n} input tokens, leaving no room for output tokens.")
                        return 400, {"error": {"message": msg, "param": param}}
                    msg = "max_tokens must be at least 1, got 0. (parameter=max_tokens, value=0)"
                    if fault == "unrelated":
                        msg = "unsupported parameters"
                    return 200 if fault == "overflow" else 400, {"error": {"message": msg}}
                self.assertEqual(body["prompt"], [3, 7, 8, 3, 7, 8, 3])
                choice = dict(token_ids=[9], finish_reason="length", prompt_token_ids=body["prompt"])
                usage = dict(prompt_tokens=7, completion_tokens=1, total_tokens=8)
                if fault == "truncated":
                    choice["prompt_token_ids"] = body["prompt"][:-1]
                if fault == "substitution":
                    choice["prompt_token_ids"] = [3] * 7
                if fault == "count":
                    usage["completion_tokens"] = True
                if fault == "no-output":
                    choice["token_ids"] = []
                if fault == "finish":
                    choice["finish_reason"] = "stop"
                return 200, dict(model="other" if fault == "model" else "served", choices=[choice], usage=usage)

            return check.measure("served", 8, send)

        receipt = exercise()
        self.assertEqual(receipt["verdict"], "PASS")
        self.assertEqual(receipt["overflow_prompt_tokens"], 8)
        self.assertEqual(receipt["overflow_reason"], "zero_output_budget")
        self.assertEqual(exercise("rust")["overflow_reason"], "prompt_fills_context")
        for fault in ("duplicate", "bad-id", "unrelated", "overflow", "other-length", "other-param",
                      "truncated", "substitution",
                      "count", "finish", "no-output", "model"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                exercise(fault)

    def test_auto_fit_is_checked_in_both_arms(self):
        from ci.vllm_l2_report import _required_gates

        self.assertIn("context-limit", _required_gates(dict(max_model_len=-1)))
        self.assertNotIn("context-limit", _required_gates(dict(max_model_len=4096)))
        case = dict(gates={"context-limit": "PASS"}, served_model_name="cold",
                    command=["--served-model-name", "cold", "--max-model-len", "-1"],
                    context_length=dict(served=8, requested=-1, decisions=["auto-fit"]),
                    context_limit=dict(model="cold", verdict="PASS", prompt_tokens=7, completion_tokens=1,
                                       total_tokens=8, overflow_status=400, overflow_prompt_tokens=8,
                                       prompt_ids_verified=True, overflow_reason="zero_output_budget"))
        other = dict(case, served_model_name="second",
                     command=["--served-model-name", "second", "--max-model-len", "-1"],
                     context_limit=dict(case["context_limit"], model="second"))
        self.assertEqual(suite._paired_gates(other, case)["context-limit"], "PASS")
        for altered in (other, dict(gates={}), dict(case, context_limit=None), dict(case, command=[]),
                        dict(case, context_limit=dict(case["context_limit"], prompt_ids_verified=1)),
                        dict(case, context_limit=dict(case["context_limit"], completion_tokens=True))):
            with self.subTest(arm=altered):
                self.assertEqual(suite._paired_gates(other, altered)["context-limit"], "FAIL")

    def test_manual_choices_are_restricted_to_one_device(self):
        workflows = ROOT / ".github/workflows"
        pr = (workflows / "pr-hcu-test.yml").read_text(encoding="utf-8")
        validation = (workflows / "vllm-validation.yml").read_text(encoding="utf-8")
        manual = pr.split("  vllm-extended:")[1]
        self.assertIn("github.event_name == 'workflow_dispatch'", manual)
        self.assertNotIn("vllm-kv-", pr.split("  workflow_dispatch:")[0])
        self.assertNotIn("vllm-kv-", (workflows / "hcu-nightly-test.yml").read_text(encoding="utf-8"))
        self.assertIn("vars.HCU_VLLM_KV_RUNNERS", validation)
        self.assertIn("'hygon-bw1100-1card'", validation)
        self.assertEqual(set(kv.ARCHES), set(FORMATS))
        for arch in FORMATS:
            lane = "vllm-kv-" + arch
            self.assertIn(lane, pr.split("permissions:")[0])
            self.assertIn(lane, manual)
            rule = next(line for line in validation.splitlines() if lane in line)
            self.assertIn('"$GITHUB_EVENT_NAME" == workflow_dispatch', rule)
            self.assertIn('"$NIGHTLY" == 0', rule)

    def test_workflow_replays_both_arms_for_the_reserved_hcu(self):
        workflow = (ROOT / ".github/workflows/vllm-validation.yml").read_text(encoding="utf-8")
        block = textwrap.dedent(workflow.split("id: summary\n")[1].split("run: |\n", 1)[1]
                               .split("\n          PY\n", 1)[0])
        script = block.split("\n", 1)[1]
        lane = "vllm-kv-gfx936"
        env = dict(os.environ, HCU_ADAPTER_HOST="none", SUITE=lane, OUTCOME="success",
                   PYTHONPATH=os.pathsep.join((str(ROOT), os.environ.get("PYTHONPATH", ""))))
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "results" / lane
            env["HCU_VLLM_MODEL_ROOT"] = tmp

            def check(valid=False, device="7"):
                result = subprocess.run([sys.executable, "-c", script], cwd=tmp,
                                        env=dict(env, HIP_VISIBLE_DEVICES=device),
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode == 0, valid, result.stderr)
                summary = json.loads((dest / "workflow-summary.json").read_text())
                self.assertEqual(summary["verdict"], "PASS" if valid else "FAIL")

            check()
            self.check_lane("gfx936", root=tmp)
            check(valid=True)
            report = json.loads((dest / "summary.json").read_text())
            for change in (dict(observed_architectures=["gfx938"]), dict(models={}),
                           dict(models={kv.MODEL: {"context-limit": "PASS", "G5-graph": "FAIL"}}),
                           dict(expected_kv_cache_dtype="fp8_e4m3"), dict(device=0),
                           dict(dispatches=dict(report["dispatches"], NONE=False)),
                           dict(dispatches={"FULL": 36, "PIECEWISE": 0, "NONE": 0})):
                with self.subTest(change=change):
                    suite.write_json(dest / "summary.json", dict(report, **change))
                    check()
            suite.write_json(dest / "summary.json", report)
            with self.subTest(fault="different reservation"):
                check(device="0")
            # Same-length replacement leaves graph window offsets intact.
            # Both model paths, both CLI invocations and both engine logs agree.
            with self.subTest(fault="smaller model"):
                suite.write_json(Path(tmp) / "Qwen3-4B/config.json", {"num_hidden_layers": 36})
                _write_weight(Path(tmp) / "Qwen3-4B/model.safetensors", "BF16")
                paths = [dest / "paired" / kv.MODEL / arm / filename
                         for arm in ("eager", "default") for filename in ("result.json", "server.log")]
                originals = {p: p.read_bytes() for p in paths}
                try:
                    for path, raw in originals.items():
                        path.write_bytes(raw.replace(b"Qwen3-8B", b"Qwen3-4B"))
                    check()
                finally:
                    for path, raw in originals.items():
                        path.write_bytes(raw)
            for arm in ("eager", "default"):
                with self.subTest(arm=arm):
                    log = dest / "paired" / kv.MODEL / arm / "server.log"
                    raw = log.read_bytes()
                    log.write_bytes(raw.replace(b"fp8_e5m2", b"fp8_e4m3"))
                    check()
                    log.write_bytes(raw)
            (dest / "paired" / kv.MODEL / "default" / "server.log").unlink()
            check()

    @unittest.skipUnless(shutil.which("bash"), "requires Bash")
    def test_controller_uses_reserved_device_and_quotes_model_root(self):
        stub = '''
        python3() {
          if [[ $2 == tools.hcu_ci_preflight ]]; then [[ $4 == "$HCU_GPU_IDS" ]]; return; fi
          [[ $HIP_VISIBLE_DEVICES == 7 && $CUDA_VISIBLE_DEVICES == 7 ]]
          printf '%s\\n' "$@"
        }
        source ci/vllm_extended.sh "$1"
        '''
        for lane, devices, ok in (("vllm-kv-gfx936", "7", True), ("vllm-kv-gfx936", "6,7", False),
                                  ("vllm-kv-gfx942", "7", False)):
            with self.subTest(lane=lane, devices=devices), tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ, HCU_GPU_IDS=devices, OUTPUT_DIR=f"{tmp}/out",
                           HCU_VLLM_MODEL_ROOT="models with spaces")
                result = subprocess.run(["bash", "-ec", stub, "test", lane], cwd=ROOT, env=env,
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode == 0, ok, result.stderr)
                if ok:
                    args = result.stdout.splitlines()
                    self.assertEqual(args[:6], ["-m", "ci.vllm_kv_report", "--arch", "gfx936", "--device", "7"])
                    self.assertEqual(args[-2:], ["--model-root", "models with spaces"])

    def check_lane(self, arch, fault=None, *, root=None, layers=36):
        fmt = FORMATS[arch]
        def launch(case, root, out, *, devices, startup_timeout):
            self.assertEqual((case["id"], case["kv_cache_dtype"], devices), ("q3-fp8", "fp8", [7]))
            self.assertTrue(case["verify_graphs"])
            self.assertEqual(case["attention_backend"], "FLASH_ATTN")
            alias = case["_graph_services"]["eager" if case["eager"] or fault == "same-alias" else "graph"]
            owner = "different-run" if not case["eager"] and fault == "foreign-log" else alias
            checkpoint = (Path(root) / case["path"]).resolve()
            digest = hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest()
            log = ("\x1b[36m(EngineCore pid=17)\x1b[0m INFO 12-31 16:00:00 [v1/engine/core.py:162] "
                   f"Initializing a V1 LLM engine (v0.36.0+dtk) with config: model={str(checkpoint)!r}, "
                   "dtype=torch.bfloat16, tensor_parallel_size=1, pipeline_parallel_size=1, "
                   "data_parallel_size=1, decode_context_parallel_size=1, "
                   f"enforce_eager={case['eager']}, kv_cache_dtype={fmt}, "
                   f"served_model_name={owner}, enable_prefix_caching=True\n")
            length = 40960 if case["eager"] else 32768
            log += ("(EngineCore pid=17) INFO 12-31 16:00:01 [kv_cache_planning.py:1220] "
                    f"Auto-fit max_model_len: using max_model_len={length}, which fits in the KV cache "
                    "memory left after CUDA graph capture and warmup (2 GiB GPU).\n")
            row = _attention_row(layers, f"[0-{layers - 1}]", fmt)
            record = dict(id=case["id"], devices=devices, architectures=[arch], tp=1, workers=1,
                          fp8_weights=False, rust_requested=False,
                          requested_kv_cache_dtype="fp8", kv_cache_dtype=fmt, model_config_sha256=digest,
                          runtime=dict(dtype="bfloat16", kv_cache_dtype=fmt), graph_probes=[" 3", " 9"],
                          command=suite.server_argv(dict(case, kv_cache_dtype=fmt), checkpoint, 8000, alias),
                          verdict="PASS",
                          gates=dict.fromkeys(suite.GATES, "PASS"),
                          responses={g: {"usage": {"prompt_tokens": 9}, "choices": ["ok"]}
                                     for g in suite.GATES[1:]})
            # A different amount of KV memory can remain after graph capture.
            record.update(served_model_name=alias, graph_services=case["_graph_services"], model_path=str(checkpoint),
                          context_length=dict(requested=-1, served=length,
                                              decisions=suite.auto_fit_decisions(log, length)),
                          context_limit=dict(model=alias, verdict="PASS", prompt_ids_verified=True,
                                             overflow_reason="zero_output_budget",
                                             prompt_tokens=length - 1, completion_tokens=1,
                                             total_tokens=length, overflow_status=400,
                                             overflow_prompt_tokens=length))
            record["gates"]["context-limit"] = "PASS"
            if fault == "wrong-command-kv":
                command = record["command"]
                command[command.index("--kv-cache-dtype") + 1] = "fp8_e4m3"
            if fault == "partial-kv":
                row += "  attention | 1 | FLASH_ATTN | model.layers.36.self_attn.attn\n"
            if case["eager"]:
                if fault == "wrong-kv":
                    record["runtime"]["kv_cache_dtype"] = "auto"
                if fault == "wrong-eager-backend":
                    row = row.replace("FLASH_ATTN", "TRITON_ATTN")
                if fault == "no-eager-layer":
                    row = ""
            else:
                if fault == "wrong-default-layer-kv":
                    row = row.replace(fmt, "fp8_e4m3")
                if fault == "wrong-default-config":
                    log = log.replace(fmt, "fp8_e4m3")
                # Keep warmup and later diagnostic requests outside the original pair.
                rows = GRAPH_LOG.split("\n", 1)[1]
                before = (log + GRAPH_LOG).encode()
                after = before + rows.encode()
                record["graphs"] = suite.graph_evidence(after.decode())
                record["probe_graph_window"] = suite.probe_graph_window(before, after)
                record["gates"]["G5-graph"] = "PASS"
                if fault != "no-graphs":
                    log = after.decode() + rows
                if fault == "wrong-device":
                    record["architectures"] = ["gfx938"]
                if fault == "parity":
                    record["graph_probes"][1] += " "
            out.mkdir(parents=True)
            (out / "server.log").write_bytes((log + row).encode())
            # Alter only the persisted receipt to exercise the report's independent replay.
            saved = dict(record)
            if case["eager"] and fault == "old-eager":
                saved.pop("context_limit")
            if not case["eager"]:
                if fault == "overflow":
                    saved["context_limit"] = dict(record["context_limit"], overflow_status=200)
                if fault == "alias":
                    saved["context_limit"] = dict(record["context_limit"], model="other")
                if fault == "old-default":
                    saved.pop("context_limit")
                if fault == "auto-fit":
                    saved["context_length"] = dict(record["context_length"], decisions=["another process"])
                if fault == "stale-length":
                    saved["context_length"] = dict(record["context_length"], served=40960)
                window = record["probe_graph_window"]
                if fault == "missing-window":
                    saved.pop("probe_graph_window")
                if fault == "offset":
                    saved["probe_graph_window"] = dict(window, start_byte=window["start_byte"] + 1)
                if fault == "digest":
                    saved["probe_graph_window"] = dict(window, sha256="0" * 64)
                if fault == "single-mode":
                    saved["probe_graph_window"] = suite.probe_graph_window(before, after[:after.rindex(b"| 6")])
                if fault == "missing-g5":
                    saved["gates"] = dict.fromkeys(suite.GATES, "PASS")
            suite.write_json(out / "result.json", saved)
            return record

        with (tempfile.TemporaryDirectory() if root is None else nullcontext(root)) as tmp:
            root = Path(tmp)
            suite.write_json(root / "Qwen3-8B/config.json", {"num_hidden_layers": layers})
            out = root / "results" / ("vllm-kv-" + arch)
            dtype = "I8" if fault == "int8" else "BF16"
            _write_weight(root / "Qwen3-8B/model.safetensors", dtype)
            observed = ["gfx938"] if fault == "wrong-runner" else [arch]
            with patch.object(suite, "_device_arches", return_value=observed) as probe, \
                    patch.object(suite.importlib.metadata, "version", return_value="0.36.0"), \
                    patch.object(suite, "run_case", side_effect=launch) as run, patch("builtins.print"):
                code = kv.main(["--arch", arch, "--device", "7", "--model-root", tmp, "--out", str(out)])
            report = json.loads((out / "summary.json").read_text())
            probe.assert_called_once_with({"HIP_VISIBLE_DEVICES": "7", "CUDA_VISIBLE_DEVICES": "7"})
            self.assertEqual(code, int(fault is not None))
            self.assertEqual(report["items"], {"q3-fp8": "FAIL" if fault else "PASS"})
            self.assertEqual(kv.verify_report(out, arch, "7", root), report)
            if not fault:
                self.assertEqual(report["bf16_weights"], 1)
                self.assertEqual(report["dispatches"], {"FULL": 36, "PIECEWISE": 6, "NONE": 0})
            if fault in ("wrong-runner", "int8"):
                run.assert_not_called()
                self.assertEqual(report["status"], "MISSING_EVIDENCE")
            else:
                self.assertEqual(run.call_count, 2)
                self.assertEqual(report["expected_kv_cache_dtype"], fmt)
                self.assertEqual(report["status"], "FAILED" if fault else "VERIFIED")

    def test_all_five_architectures_use_the_real_paired_controller(self):
        for arch in FORMATS:
            with self.subTest(arch=arch):
                self.check_lane(arch)

    def test_replay_requires_exact_attention_layer_coverage_per_arm(self):
        def row(count, layers):
            return _attention_row(count, layers, FORMATS["gfx936"]).encode()

        with tempfile.TemporaryDirectory() as tmp:
            self.check_lane("gfx936", root=tmp)
            out = Path(tmp) / "results/vllm-kv-gfx936"
            for arm in ("eager", "default"):
                path = out / "paired" / kv.MODEL / arm / "server.log"
                original = path.read_bytes()
                full = row(36, "[0-35]")
                self.assertTrue(original.endswith(full))
                # Mutate only the attention summary after the measured graph window.
                for rows, expected in (
                    (full, "PASS"),
                    (row(17, "[0-16]") + row(1, "[17]") + row(18, "[18-35]"), "PASS"),
                    (row(35, "[0-16, 18-35]") + row(1, "[17]"), "PASS"),
                    (row(1, "[0]"), "FAIL"),
                    (row(1, "[99]"), "FAIL"),
                    (full.replace(b"pid=17", b"pid=18"), "FAIL"),
                    (full.replace(b"EngineCore", b"Worker_TP0"), "FAIL"),
                    (full.split(b"INFO ")[1], "FAIL"),
                    (full.replace(b"EngineCore", b"\x1b[32mEngineCore\x1b[0m"), "PASS"),
                    (row(18, "[0-17]") + row(18, "[18-35]").replace(b"pid=17", b"pid=18"), "FAIL"),
                    (row(36, "[0-35 (36)]"), "FAIL"),
                    (full + row(1, "[0]"), "FAIL"),
                    (row(35, "[0-16, 18-35]"), "FAIL"),
                    (row(32, "[0-35 (32)]"), "FAIL"),
                    (row(36, "[35-0]"), "FAIL"),
                    (row(18, "[0-17]") + row(19, "[17-35]"), "FAIL"),
                    (row(36, "[0-17, 17-34]"), "FAIL"),
                    (row(35, "[0-35]"), "FAIL"),
                    (row(36, "[1-36]"), "FAIL"),
                ):
                    with self.subTest(arm=arm, rows=rows):
                        path.write_bytes(original.removesuffix(full) + rows)
                        self.assertEqual(kv.verify_report(out, "gfx936", "7", tmp)["verdict"], expected)
                path.write_bytes(original)

    def test_precision_requires_exactly_one_outer_value_per_engine(self):
        for field, right, wrong in (("dtype", "torch.bfloat16", "torch.float16"),
                                    ("kv_cache_dtype", "fp8_e5m2", "fp8_e4m3")):
            key = f"{field}={right}"
            bad = f"{field}={wrong}"
            case = {"expected_dtype": "bfloat16"} if field == "dtype" else {field: right}
            row = _attention_row(36, "[0-35]", "fp8_e5m2")
            def engine(value):
                return f"(EngineCore pid=17) INFO Initializing a V1 LLM engine (v0.36.0) with config: {value}\n"

            good = engine(f"{key}, nested=Options(x=1, {bad}), note='ignore, {bad},'")
            self.assertEqual(suite.runtime_evidence(case, good + row, {})[field], right.removeprefix("torch."))
            for value in (f"{bad}, nested=Options({key}, x=0)", f"note='test, {key},'", f"{bad}, {key}",
                          f"{key}, {bad}", f"{key}, {key}", f"{bad}, note='test, {key},'"):
                with self.subTest(value=value), self.assertRaisesRegex(suite.SuiteError, field):
                    suite.runtime_evidence(case, good + engine(value) + row, {})

    def test_replay_uses_checkpoint_layer_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.check_lane("gfx936", root=tmp, layers=5)
            out = Path(tmp) / "results/vllm-kv-gfx936"
            config = Path(tmp) / "Qwen3-8B/config.json"
            for metadata in ({}, {"num_hidden_layers": 4}, {"num_hidden_layers": 6}):
                with self.subTest(metadata=metadata):
                    suite.write_json(config, metadata)
                    # Refresh both hashes so a stale receipt cannot mask a coverage bug.
                    digest = hashlib.sha256(config.read_bytes()).hexdigest()
                    for arm in ("eager", "default"):
                        path = out / "paired" / kv.MODEL / arm / "result.json"
                        suite.write_json(path, dict(json.loads(path.read_text()), model_config_sha256=digest))
                    self.assertEqual(kv.verify_report(out, "gfx936", "7", tmp)["verdict"], "FAIL")

    def test_replay_rejects_consistent_but_stale_boundary_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.check_lane("gfx936", root=tmp)
            out = Path(tmp) / "results/vllm-kv-gfx936"
            for arm in ("eager", "default"):
                path = out / "paired" / kv.MODEL / arm / "result.json"
                original = path.read_bytes()
                run = json.loads(original)
                run["context_length"]["served"] = 999
                run["context_limit"].update(prompt_tokens=998, total_tokens=999, overflow_prompt_tokens=999)
                suite.write_json(path, run)
                with self.subTest(arm=arm):
                    self.assertEqual(kv.verify_report(out, "gfx936", "7", tmp)["verdict"], "FAIL")
                path.write_bytes(original)

    def test_replay_checks_engine_mode_and_tp_independently_of_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.check_lane("gfx936", root=tmp)
            out = Path(tmp) / "results/vllm-kv-gfx936"
            for arm in ("eager", "default"):
                path = out / "paired" / kv.MODEL / arm / "server.log"
                original = path.read_bytes()
                eager = arm == "eager"
                for field, wrong in (("tensor_parallel_size=1,", "tensor_parallel_size=2,"),
                                     ("dtype=torch.bfloat16,", "dtype=torch.float16,"),
                                     ("kv_cache_dtype=fp8_e5m2,", "kv_cache_dtype=fp8_e4m3,"),
                                     (f"enforce_eager={eager},", f"enforce_eager={not eager},")):
                    # Preserve graph-window offsets even on the default arm.
                    changes = [wrong] if eager else [wrong.ljust(len(field))]
                    if eager:
                        changes += ["", field + " " + field, "draft_" + field,
                                    f"{wrong} nested=Options({field} y=1),",
                                    f"{wrong} {field}", f"{field} {wrong}",
                                    f"nested=Options(x=0, {field} y=1),",
                                    f"note='text, {field} other',"]
                    for value in changes:
                        with self.subTest(arm=arm, field=field, value=value):
                            self.assertEqual(original.count(field.encode()), 1)
                            path.write_bytes(original.replace(field.encode(), value.encode()))
                            self.assertEqual(kv.verify_report(out, "gfx936", "7", tmp)["verdict"], "FAIL")
                path.write_bytes(original)
                if eager:
                    # An unrelated nested option cannot contradict the real field either.
                    path.write_bytes(original.replace(b"enforce_eager=True,",
                                                     b"enforce_eager=True, nested=Options(x=0, enforce_eager=False),"))
                    self.assertEqual(kv.verify_report(out, "gfx936", "7", tmp)["verdict"], "PASS")
                    path.write_bytes(original)

    def test_replay_recounts_actual_checkpoint_after_successful_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.check_lane("gfx936", root=tmp)
            root = Path(tmp)
            out = root / "results/vllm-kv-gfx936"
            summary = out / "summary.json"
            report = json.loads(summary.read_text())
            weight = root / "Qwen3-8B/model.safetensors"
            for fault in ("count", "bool", "int8", "missing"):
                with self.subTest(fault=fault):
                    count = {"count": 999, "bool": True}.get(fault, report["bf16_weights"])
                    suite.write_json(summary, dict(report, bf16_weights=count))
                    if fault == "int8":
                        _write_weight(weight, "I8")
                    elif fault == "missing":
                        weight.unlink()
                    self.assertEqual(kv.verify_report(out, "gfx936", "7", root)["verdict"], "FAIL")

    def test_reject_wrong_runner_weights_or_incomplete_pair(self):
        for fault in ("wrong-runner", "int8", "wrong-kv", "wrong-device", "no-graphs", "parity",
                      "overflow", "alias", "foreign-log", "same-alias", "old-eager", "old-default",
                      "auto-fit", "stale-length", "wrong-command-kv", "partial-kv",
                      "missing-window", "offset", "digest", "single-mode", "missing-g5",
                      "wrong-eager-backend", "no-eager-layer", "wrong-default-layer-kv", "wrong-default-config"):
            with self.subTest(fault=fault):
                self.check_lane("gfx936", fault)
