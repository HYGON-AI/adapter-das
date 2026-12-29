# SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]

# Children here are bare scripts. The GPU gate exports HCU_ADAPTER_HOST=sglang
# for its own pytest (ci/l1_gpu_gate.sh); a child that inherits it boots the
# adapter through sitecustomize, torch import included, and the 10 s budgets
# are gone on a loaded box.
BARE_INTERPRETER = {"HCU_ADAPTER_HOST": "none"}


PP_VARIANTS = tuple(fmt + suffix for fmt in ("bf16", "fp8", "w4a8", "slimquant")
                    for suffix in ("", "-rust"))


class WorkflowTests(unittest.TestCase):
    def test_only_nightly_graph_pairs_replay_logprobs(self):
        import yaml

        workflow = yaml.safe_load((ROOT / ".github/workflows/vllm-validation.yml").read_text(encoding="utf-8"))
        step = next(s for s in workflow["jobs"]["validate"]["steps"]
                    if s.get("name") == "vLLM L2 real server suite")
        self.assertEqual(step["env"]["NIGHTLY"], "${{ inputs.nightly && '1' || '0' }}")
        for nightly, graph, frontend, expected in (
            ("1", "true", "false", ["--compare-graphs", "--probe-logprobs"]),
            ("0", "true", "false", ["--compare-graphs"]),
            ("1", "true", "true", ["--compare-frontends"]),
            ("1", "false", "false", []),
        ):
            with self.subTest(nightly=nightly, graph=graph, frontend=frontend):
                env = dict(os.environ, NIGHTLY=nightly, COMPARE_GRAPHS=graph, COMPARE_FRONTENDS=frontend,
                           WEIGHT_LOADING="", MODEL_IDS="small dense", HCU_VLLM_MODEL_ROOT="/models",
                           HIP_VISIBLE_DEVICES="0,1")
                stub = 'python3() { printf "%s\\n" "$@"; }\n'
                command = subprocess.check_output(["bash", "-eu", "-c", stub + step["run"]],
                                                  env=env, text=True).splitlines()
                self.assertEqual(command, ["-m", "tools.vllm_model_suite", "--devices", "0,1", "--out",
                                           "results/vllm-l2", "--model-root", "/models", *expected,
                                           "small", "dense"])

    def test_nightly_reuses_the_same_build_in_every_vllm_job(self):
        import yaml

        nightly = yaml.safe_load((ROOT / ".github/workflows/hcu-nightly-test.yml").read_text(encoding="utf-8"))
        jobs = nightly["jobs"]
        self.assertNotIn("sglang_ref", json.dumps(jobs["image"]))
        self.assertEqual(jobs["sglang-ref"]["if"], "inputs.hosts != 'vllm'")
        self.assertEqual(jobs["vllm-build"]["needs"], ["image"])
        build = jobs["vllm-build"]
        self.assertEqual(build["if"], "inputs.hosts != 'sglang'")
        self.assertEqual(build["runs-on"], "hygon-build")
        self.assertIn("actions/upload-artifact@v4", [s.get("uses") for s in build["steps"]])
        self.assertEqual(json.dumps(build).count("bash packaging/build.sh"), 1)
        self.assertIn("vllm-build", jobs["notify"]["needs"])
        for name in ("lane", "l15", "l2", "comm", "readiness", "observe", "numerics", "parallel"):
            jid = "vllm-" + name
            job = jobs[jid]
            self.assertIn("vllm-build", job["needs"])
            self.assertIn(jid, jobs["notify"]["needs"])
            self.assertNotIn("bash packaging/build.sh", json.dumps(job))
            for key in ("artifact", "source_commit", "l0_commit", "source_tree", "wheel_digest"):
                self.assertIn("needs.vllm-build.outputs." + key, json.dumps(job))
            if name != "lane":
                self.assertIs(job["with"]["nightly"], True)
                self.assertEqual(job["uses"], "./.github/workflows/vllm-validation.yml")
                self.assertIn("== 'dual'", job["if"])
        for jid in ("l15", "l2"):
            self.assertNotIn("vllm-build", jobs[jid]["needs"])
            self.assertIn("sglang-ref", jobs[jid]["needs"])

    def test_only_nightly_upstream_reserves_four_devices_and_includes_preload(self):
        import yaml

        job = yaml.safe_load((ROOT / ".github/workflows/vllm-validation.yml").read_text())["jobs"]["validate"]
        for expr in (job["runs-on"], job["env"]["HIP_VISIBLE_DEVICES"], job["env"]["CUDA_VISIBLE_DEVICES"]):
            self.assertIn("inputs.suite == 'upstream' && inputs.nightly", expr)
        gate = next(s for s in job["steps"] if s.get("id") == "upstream_gate")
        self.assertIn("inputs.nightly", gate["env"]["NIGHTLY"])
        nightly, pr = gate["run"].split("else")
        self.assertIn('tools.vllm_upstream_matrix --devices "$HIP_VISIBLE_DEVICES"', nightly)
        self.assertIn("tools.vllm_upstream_gate", pr)

    def test_parallel_suite_reserves_pair_and_never_replaces_single_card_l2(self):
        import yaml

        workflow = yaml.safe_load((ROOT / ".github/workflows/vllm-validation.yml").read_text(encoding="utf-8"))
        job = workflow["jobs"]["validate"]
        for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            self.assertIn("inputs.suite == 'parallel'", job["env"][key])
            self.assertIn("'0,1'", job["env"][key])
        self.assertIn("inputs.suite == 'parallel'", job["runs-on"])
        self.assertIn("'hygon-bw1100-4card'", job["runs-on"])
        soft = [s for s in job["steps"] if "continue-on-error" in s]
        self.assertEqual({s["id"] for s in soft}, {"extended", "parallel"})
        self.assertTrue(all(s["continue-on-error"] == "${{ inputs.nightly }}" for s in soft))
        parallel = next(s for s in soft if s["id"] == "parallel")
        self.assertIn('--devices "$HIP_VISIBLE_DEVICES"', parallel["run"])
        self.assertIn("vllm_parallel_models.json", parallel["run"])
        self.assertIn('tools.vllm_pp_relay --pp "$RELAY_PP" --out results/vllm-parallel/relay.json', parallel["run"])
        self.assertIn("inputs.nightly && '3' || '2'", job["env"]["RELAY_PP"])
        for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            self.assertIn("(inputs.suite == 'parallel' && inputs.nightly) && '0,1,2'", job["env"][key])
        self.assertTrue(any('--devices "$HIP_VISIBLE_DEVICES" --out results/vllm-l2' in s.get("run", "")
                            for s in job["steps"]))

    def test_preload_is_a_manual_reserved_pair(self):
        import yaml

        lane = "vllm-preload"
        pr = (ROOT / ".github/workflows/pr-hcu-test.yml").read_text(encoding="utf-8")
        nightly = (ROOT / ".github/workflows/hcu-nightly-test.yml").read_text(encoding="utf-8")
        self.assertNotIn(lane, nightly)
        self.assertIn(lane, pr.split("  workflow_dispatch:")[1].split("permissions:")[0])
        self.assertIn(lane, pr.split("  vllm-extended:")[1])
        job = yaml.safe_load((ROOT / ".github/workflows/vllm-validation.yml").read_text())["jobs"]["validate"]
        self.assertIn("inputs.suite == 'vllm-preload'", job["runs-on"])
        self.assertIn("'hygon-bw1100-4card'", job["runs-on"])
        for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            self.assertRegex(job["env"][key], r"inputs.suite == 'vllm-preload'[^)]*\) && '0,1'")
        self.assertIn("inputs.suite == 'vllm-preload' && '/models'", job["env"]["HCU_VLLM_MODEL_ROOT"])
        check = next(s for s in job["steps"] if s.get("name") == "Validate suite and reserved device")
        self.assertIn('vllm-preload) [[ "$GITHUB_EVENT_NAME" == workflow_dispatch && "$NIGHTLY" == 0 ]]',
                      check["run"])

    @unittest.skipUnless(shutil.which("bash"), "requires Bash")
    def test_preload_controller_consumes_preparation_and_preserves_failure(self):
        stub = '''
        python3() {
          if [[ "$2" == tools.hcu_ci_preflight ]]; then return 0; fi
          [[ "$2" == tools.vllm_preload_reuse && "$3" == --devices && "$4" == 2,3 ]]
          [[ "$HIP_VISIBLE_DEVICES" == 2,3 && "$CUDA_VISIBLE_DEVICES" == 2,3 ]]
          [[ -z "${HCU_ADAPTER_HOST:-}" && -z "${VLLM_PLUGINS:-}" ]]
          [[ "$5" == --model && "$6" == "/mounted models/Qwen3-8B" ]]
          [[ "$7" == --out && "$8" == "$OUTPUT_DIR/reuse" && -d "$8" && -z "$(ls -A "$8")" ]]
          if [[ "$RESULT" == missing ]]; then return 0; fi
          echo '{}' > "$8/summary.json"
          return "$RESULT"
        }
        source "$0" "$@"
        '''
        argv = ["bash", "-c", stub, "ci/vllm_extended.sh", "vllm-preload"]
        for result, expected in (("0", 0), ("23", 23), ("missing", 1)):
            with self.subTest(result=result), tempfile.TemporaryDirectory() as temp:
                env = dict(os.environ, OUTPUT_DIR=(Path(temp) / "trial").as_posix(),
                           HCU_GPU_IDS="2,3", HIP_VISIBLE_DEVICES="2,3", CUDA_VISIBLE_DEVICES="2,3",
                           HCU_VLLM_MODEL_ROOT="/mounted models", RESULT=result)

                def run(mode):
                    return subprocess.run([*argv, mode], cwd=ROOT, capture_output=True, env=env, timeout=10)

                env["HIP_VISIBLE_DEVICES"] = "2"
                self.assertNotEqual(run("--prepare").returncode, 0)
                env["HIP_VISIBLE_DEVICES"] = "2,3"
                self.assertEqual(run("--prepare").returncode, 0)
                trial = run("--run-prepared")
                self.assertEqual(trial.returncode, expected, trial.stderr)
                self.assertNotEqual(run("--run-prepared").returncode, 0)

    def test_preload_workflow_requires_both_native_ipc_clients_and_logs(self):
        from ci.vllm_preload_report import validate_reuse

        steps = self.validation_steps()
        lane = "vllm-preload"
        env = dict(HCU_VLLM_MODEL_ROOT="/models", HIP_VISIBLE_DEVICES="0,1")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "results" / lane
            directory = root / "reuse"
            directory.mkdir(parents=True)
            sockets = ["/tmp/pc/a.sock", "/tmp/pc/b.sock"]
            model = "/models/Qwen3-8B"
            common = [model, "-tp", "2", "--dtype", "bfloat16"]
            daemon = dict(command=["vllm", "preload", "--model", *common, "--weight-cache-socket-dir", "/tmp/pc"],
                          pid=100, exit_code=143, identities=[[1, 2, 3], [1, 3, 4]])
            report = dict(tp=2, model=model, devices=["0", "1"], architectures=["gfx936"] * 2,
                          verdict="PASS", sockets=sockets, daemon=daemon, clients=[])
            (directory / "daemon.log").write_text("Weight cache daemon READY: node 0/1 serving 2 daemon(s)\n"
                + "".join(f"Weight cache target daemon rank {i} serving on {p}\n" for i, p in enumerate(sockets)))
            for i in (1, 2):
                name = f"ipc-pc-{i}"
                ranks = {str(k): dict(pid=10*i+k, tensors=436) for k in (0, 1)}
                command = ["vllm", "serve", *common, "--served-model-name", name, "--load-format", "ipc_cache",
                           "--model-loader-extra-config", json.dumps({"socket_dir": "/tmp/pc", "fallback": False})]
                report["clients"].append(dict(model=name, command=command, pid=100+i, exit_code=0,
                                               ranks=ranks, answer="4"))
                (directory / f"client{i}.log").write_text("".join(
                    f"(Worker_TP{k} pid={10*i+k}) INFO Mapped 436 tensors from the weight cache daemon "
                    "via zero-copy sharing\n" for k in (0, 1)))
            child = directory / "summary.json"
            child.write_text(json.dumps(report))
            summary = self.summarize(steps, temp, lane, "success", **env)
            self.assertEqual(json.loads(summary["summary"])["items"], {"preload-tp2-reuse": "PASS"})
            with self.assertRaises(subprocess.CalledProcessError):
                self.summarize(steps, temp, lane, "failure", **env)
            for fault in ("fallback", "wrong-rank", "missing-client", "wrong-devices", "wrong-answer",
                          "duplicate-daemon-socket", "bad-identity", "wrong-dtype", "failed-exit", "missing-summary"):
                bad = json.loads(json.dumps(report))
                second = bad["clients"][1]
                if fault == "fallback":
                    second["command"][-1] = json.dumps({"socket_dir": "/tmp/pc", "fallback": True})
                elif fault == "wrong-rank":
                    second["ranks"]["1"]["pid"] = 10
                elif fault == "missing-client":
                    bad["clients"].pop()
                elif fault == "wrong-devices":
                    bad["devices"] = ["1", "2"]
                elif fault == "wrong-answer":
                    second["answer"] = "5"
                elif fault == "duplicate-daemon-socket":
                    bad["sockets"][1] = sockets[0]
                elif fault == "bad-identity":
                    bad["daemon"]["identities"][1] = [1, 2, 5]
                elif fault == "wrong-dtype":
                    second["command"][second["command"].index("--dtype") + 1] = "float16"
                elif fault == "failed-exit":
                    bad["daemon"]["exit_code"] = 1
                child.write_text(json.dumps(bad))
                if fault == "missing-summary":
                    child.unlink()
                with self.subTest(fault=fault):
                    self.assertEqual(validate_reuse(directory, "/models", "0,1")["verdict"], "FAIL")
            child.write_text(json.dumps(report))
            (directory / "client2.log").unlink()
            with self.assertRaises(subprocess.CalledProcessError):
                self.summarize(steps, temp, lane, "success", **env)
            self.assertEqual(json.loads((root / "workflow-summary.json").read_text())["verdict"], "FAIL")

    def test_g5_is_manual_and_uses_the_architecture_runner_with_two_devices(self):
        import yaml

        workflows = ROOT / ".github/workflows"
        pr = (workflows / "pr-hcu-test.yml").read_text(encoding="utf-8")
        nightly = (workflows / "hcu-nightly-test.yml").read_text(encoding="utf-8")
        job = yaml.safe_load((workflows / "vllm-validation.yml").read_text(encoding="utf-8"))["jobs"]["validate"]
        manual = pr.split("  vllm-extended:")[1]
        self.assertIn("startsWith(inputs.lane, 'vllm-g5-') && vars.HCU_VLLM_CI_IMAGE", pr)
        self.assertIn('image="$G5_IMAGE"', pr)
        self.assertIn("github.event_name == 'workflow_dispatch'", manual)
        self.assertNotIn("vllm-g5-", pr.split("  workflow_dispatch:")[0] + nightly)
        self.assertIn("vars.HCU_VLLM_KV_RUNNERS", job["runs-on"])
        self.assertIn("startsWith(inputs.suite, 'vllm-g5-')", job["runs-on"])
        self.assertIn("'hygon-bw1100-4card'", job["runs-on"])
        for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            self.assertRegex(job["env"][key], r"startsWith\(inputs.suite, 'vllm-g5-'\)[^)]*\) && '0,1'")
        check = next(s for s in job["steps"] if s.get("name") == "Validate suite and reserved device")
        for lane in ("vllm-g5-gfx936", "vllm-g5-gfx938"):
            self.assertIn(lane, pr.split("  workflow_dispatch:")[1].split("permissions:")[0])
            self.assertIn(lane, manual)
            rule = next(line for line in check["run"].splitlines() if lane in line)
            self.assertIn('"$GITHUB_EVENT_NAME" == workflow_dispatch && "$NIGHTLY" == 0', rule)

    @unittest.skipUnless(shutil.which("bash"), "requires Bash")
    def test_g5_controller_uses_the_reserved_pair_and_preserves_failure(self):
        stub = '''
        python3() {
          if [[ $2 == tools.hcu_ci_preflight ]]; then [[ $4 == "$HCU_GPU_IDS" ]]; return; fi
          [[ $HIP_VISIBLE_DEVICES == 2,3 && $CUDA_VISIBLE_DEVICES == 2,3 ]]
          [[ -z ${HCU_ADAPTER_HOST+x} && -z ${VLLM_PLUGINS+x} ]]
          [[ -z ${VLLM_BATCH_INVARIANT+x} && -z ${FA_BATCH_INVARIANCE_ENABLE+x} ]]
          printf '%s\\n' "$@"
          if [[ $RESULT == missing ]]; then return 0; fi
          echo '{}' > "$OUTPUT_DIR/g5.json"
          return "$RESULT"
        }
        source "$0" "$@"
        '''
        for arch, result, expected in (("gfx936", "0", 0), ("gfx938", "23", 23), ("gfx936", "missing", 1)):
            with self.subTest(arch=arch, result=result), tempfile.TemporaryDirectory() as tmp:
                args = ["bash", "-c", stub, "ci/vllm_extended.sh", "vllm-g5-" + arch]
                env = dict(os.environ, OUTPUT_DIR=(Path(tmp) / "trial").as_posix(),
                           HCU_VLLM_MODEL_ROOT="/mounted models", RESULT=result, HCU_GPU_IDS="2,3",
                           VLLM_BATCH_INVARIANT="1", FA_BATCH_INVARIANCE_ENABLE="1",
                           HIP_VISIBLE_DEVICES="2,3", CUDA_VISIBLE_DEVICES="2,3")
                for bad in (dict(HCU_GPU_IDS="2"), dict(HCU_GPU_IDS="1,2,3"),
                            dict(HIP_VISIBLE_DEVICES="2"), dict(CUDA_VISIBLE_DEVICES="0,1")):
                    proc = subprocess.run([*args, "--prepare"], cwd=ROOT, env={**env, **bad}, timeout=10)
                    self.assertNotEqual(proc.returncode, 0)
                subprocess.run([*args, "--prepare"], cwd=ROOT, env=env, check=True, timeout=10)
                run = subprocess.run([*args, "--run-prepared"], cwd=ROOT, env=env,
                                     capture_output=True, text=True, timeout=10)
                self.assertEqual(run.returncode, expected, run.stderr)
                self.assertEqual(run.stdout.splitlines(), [
                    "-m", "ci.vllm_g5_report", "--arch", arch, "--devices", "2,3",
                    "--out", env["OUTPUT_DIR"], "--model-root", "/mounted models",
                ])

    def test_g5_summary_rechecks_evidence_and_never_promotes_a_failure(self):
        steps = self.validation_steps()
        for arch, status, outcome in (("gfx936", "PASS", "success"), ("gfx938", "FAIL", "failure"),
                                      ("gfx936", "PASS", "failure"), ("gfx938", "invalid", "success"),
                                      ("gfx938", "FAIL", "success")):
            with self.subTest(status=status, outcome=outcome), tempfile.TemporaryDirectory() as tmp:
                lane = "vllm-g5-" + arch
                root = Path(tmp) / "results" / lane
                root.mkdir(parents=True)
                (root / "summary.json").write_text('{"verdict":"PASS","items":{"stale":"PASS"}}')
                # Isolate the workflow contract from the report's model fixtures.
                package = Path(tmp) / "ci"
                package.mkdir()
                (package / "__init__.py").touch()
                (package / "vllm_g5_report.py").write_text(
                    'import json\n'
                    'def verify_report(root, arch, devices):\n'
                    '    assert root.name == "vllm-g5-" + arch and devices == "2,3"\n'
                    '    report = json.loads((root / "g5.json").read_text())\n'
                    '    if report["verdict"] == "invalid": raise ValueError("bad evidence")\n'
                    '    return report\n')
                original = {"verdict": status, "arch": arch, "cases": [
                    {"id": "one", "verdict": "PASS"}, {"id": "two", "verdict": status}]}
                (root / "g5.json").write_text(json.dumps(original))
                env = dict(HIP_VISIBLE_DEVICES="2,3")
                if status == "PASS" and outcome == "success":
                    outputs = self.summarize(steps, tmp, lane, outcome, **env)
                    self.assertEqual(json.loads(outputs["summary"])["verdict"], "PASS")
                else:
                    with self.assertRaises(subprocess.CalledProcessError):
                        self.summarize(steps, tmp, lane, outcome, **env)
                summary = json.loads((root / "workflow-summary.json").read_text())
                self.assertEqual(summary["verdict"], "PASS" if status == "PASS" and outcome == "success" else "FAIL")
                if status != "invalid":
                    self.assertEqual(summary["items"]["one"], "PASS")
                    self.assertEqual(summary["items"]["two"], status)
                self.assertEqual(json.loads((root / "g5.json").read_text()), original)

    def test_pp_mtp_only_on_explicit_four_device_dispatch(self):
        pr = (ROOT / ".github/workflows/pr-hcu-test.yml").read_text(encoding="utf-8")
        validation = (ROOT / ".github/workflows/vllm-validation.yml").read_text(encoding="utf-8")
        nightly = (ROOT / ".github/workflows/hcu-nightly-test.yml").read_text(encoding="utf-8")
        manual = pr.split("  vllm-extended:")[1]
        self.assertIn("github.event_name == 'workflow_dispatch' &&", manual)
        self.assertNotIn("pull_request_target", manual)
        self.assertNotIn("vllm-pp-mtp", nightly)
        self.assertNotIn("vllm-pp-mtp", pr.split("  workflow_dispatch:")[0])
        for variant in PP_VARIANTS:
            lane = "vllm-pp-mtp-" + variant
            self.assertIn(lane, pr.split("  workflow_dispatch:")[1].split("permissions:")[0])
            self.assertIn(lane, manual)
            self.assertIn(lane, validation)
        for key, expected in (("runs-on", "hygon-bw1100-4card"), ("HIP_VISIBLE_DEVICES", "0,1,2,3"),
                              ("CUDA_VISIBLE_DEVICES", "0,1,2,3")):
            row = next(line for line in validation.splitlines() if line.strip().startswith(key + ":"))
            self.assertIn("startsWith(inputs.suite, 'vllm-pp-mtp-')", row)
            self.assertIn(expected, row)
        self.assertIn("validate_pp_mtp(value, path.parent, suite)", validation)
        self.assertIn("suite.startswith('vllm-pp-mtp-') and value.get('verdict') != 'PASS'", validation)

    @unittest.skipUnless(shutil.which("bash"), "requires Bash")
    def test_pp_mtp_controller_runs_one_manifest_case_on_reserved_devices(self):
        stub = '''
        python3() {
          if [[ $2 == tools.hcu_ci_preflight ]]; then
            [[ $3 == --devices && $4 == "$HCU_GPU_IDS" ]]
            return
          fi
          [[ $HIP_VISIBLE_DEVICES == "$HCU_GPU_IDS" && $CUDA_VISIBLE_DEVICES == "$HCU_GPU_IDS" ]]
          printf '%s\n' "$@"
        }
        source "$0" "$@"
        '''
        manifest = "tests/manifests/vllm_pp_mtp_v036.json"
        ids = [m["id"] for m in json.loads((ROOT / manifest).read_text())["models"]]
        for precision in PP_VARIANTS:
            root = "" if precision == "bf16" else "/mounted models"
            with self.subTest(weights=precision), tempfile.TemporaryDirectory() as temp:
                lane = "vllm-pp-mtp-" + precision
                args = ["bash", "-c", stub, "ci/vllm_extended.sh", lane]
                env = {**os.environ, "OUTPUT_DIR": (Path(temp) / "report").as_posix(),
                       "HCU_VLLM_MODEL_ROOT": root, "HCU_GPU_IDS": "0,1"}
                self.assertNotEqual(subprocess.run(args, cwd=ROOT, env=env, timeout=10).returncode, 0)
                env["HCU_GPU_IDS"] = "2,3,6,7"
                subprocess.run([*args, "--prepare"], cwd=ROOT, env=env, check=True, timeout=10)
                run = subprocess.check_output([*args, "--run-prepared"], cwd=ROOT, env=env,
                                              encoding="utf-8", timeout=10)
                mid = f"q36-{precision}-pp2-tp2-ep-mtp3"
                self.assertIn(mid, ids)
                self.assertEqual(run.splitlines(), [
                    "-m", "tools.vllm_model_suite", "--manifest", manifest, "--devices", "2,3,6,7",
                    "--out", env["OUTPUT_DIR"], "--compare-graphs", *(["--model-root", root] if root else []), mid,
                ])

    def test_pp_mtp_rejects_incomplete_and_mislabeled_evidence(self):
        from ci.vllm_parallel_report import GATES, validate_pp_mtp

        for precision in PP_VARIANTS:
            fmt = precision.removesuffix("-rust")
            rust = precision.endswith("-rust")
            with self.subTest(weights=precision), tempfile.TemporaryDirectory() as tmp:
                root, lane = Path(tmp), "vllm-pp-mtp-" + precision
                mid = f"q36-{precision}-pp2-tp2-ep-mtp3"
                gates = dict.fromkeys((*GATES, "MTP", "G5-graph", "tools"), "PASS")
                settings = json.loads((ROOT / "tests/manifests/vllm_pp_mtp_v036.json").read_text())
                config = settings["defaults"]["tool_probe"]
                receipt = dict(tool_choice="auto", tool_ok=True, structured_ok=True, reasoning_usage_ok=True,
                               tool_call_count=1, matching_call_count=1, generated_tool_starts=1,
                               finish_reason="tool_calls", presence_penalty=1.5, has_reasoning=True)
                summary = {"verdict": "PASS", "items": {mid: "PASS"}, "models": {mid: gates}}
                case = dict(id=mid, workers=4, tp=2, enable_expert_parallel=True, fp8_weights=fmt == "fp8",
                            weight_format=fmt, rust_requested=rust,
                            tool_probe=config, tools=dict(normal=receipt, stream=dict(receipt, stream=True)),
                            model_path="/models/q36", model_config_sha256="a" * 64, devices=[0, 1, 2, 3],
                            verdict="PASS", runtime={"dtype": "bfloat16", "frontend": "rust" if rust else "python"}, gates=gates,
                            speculation=dict(pp_ranks=[0, 1], drafts=4, draft_tokens=12,
                                             accepted_tokens=6, accepted_by_position=[3, 2, 1]),
                            graphs={"dispatches": {"FULL": 4, "PIECEWISE": 2}})
                for mode in ("eager", "default"):
                    path = root / mid / mode / "result.json"
                    path.parent.mkdir(parents=True)
                    self.assertEqual(validate_pp_mtp(summary, root, lane)["verdict"], "FAIL")
                    case["command"] = ["--enforce-eager" if mode == "eager" else "--cudagraph-metrics",
                                       "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"]
                    if mode == "default" and rust:
                        case["command"] += ["--worker-extension-cls", "tools.vllm_graph_worker.GraphDispatchWorker"]
                        case["graphs"]["source"] = "worker_dispatch"
                    case["served_model_name"] = "ci-" + mode
                    path.write_text(json.dumps(case))
                self.assertEqual(validate_pp_mtp(summary, root, lane)["verdict"], "PASS")
                diagnostic = dict(summary, compilation_config={"backend": "eager"})
                self.assertEqual(validate_pp_mtp(diagnostic, root, lane)["verdict"], "FAIL")
                head = dict(summary, hf_overrides={"head_dtype": "float32"})
                self.assertEqual(validate_pp_mtp(head, root, lane)["verdict"], "FAIL")
                for faults in ({"graphs": dict(case["graphs"], source="api" if rust else "worker_dispatch")},
                               {"command": case["command"] + ['--hf-overrides={"head_dtype":"float32"}']},
                               {"command": case["command"] + ["--compilation-config", '{"backend":"eager"}']},
                               {"fp8_weights": not case["fp8_weights"]}, {"enable_expert_parallel": False},
                               {"tools": {"normal": receipt}},
                               {"weight_format": "w4a8" if fmt == "bf16" else "bf16"},
                               {"rust_requested": not rust},
                               {"runtime": {"dtype": "bfloat16", "frontend": "python" if rust else "rust"}},
                               {"tools": {"normal": receipt, "stream": receipt}},
                               {"tools": dict(case["tools"], normal=dict(receipt, generated_tool_starts=2))},
                               {"tools": dict(case["tools"], normal=dict(receipt, tool_call_count=True))},
                               {"tools": dict(case["tools"], normal=dict(receipt, presence_penalty=0))},
                               {"tools": dict(case["tools"], normal=dict(receipt, parallel_tool_calls=False))},
                               {"tool_probe": dict(config, seed=123)},
                               {"command": ["--enforce-eager"]}, {"served_model_name": "ci-eager"},
                               {"model_config_sha256": "b" * 64}, {"devices": [1, 2, 3, 4]},
                               {"speculation": dict(case["speculation"], accepted_by_position=[3, 2, True])},
                               {"speculation": dict(case["speculation"], pp_ranks=[0])},
                               {"speculation": dict(case["speculation"], draft_tokens=11)},
                               {"graphs": {"dispatches": {"FULL": 0, "PIECEWISE": 2}}},
                               {"gates": dict(gates, MTP="FAIL")}):
                    path.write_text(json.dumps(dict(case, **faults)))
                    self.assertEqual(validate_pp_mtp(summary, root, lane)["verdict"], "FAIL")

    @staticmethod
    def parallel_report():
        from ci import feishu_notify as notify
        from tools.vllm_pp_relay import BATCHES, expected

        ids = ("q3-32b-tp2", "q3-30b-a3b-ep2")
        return {"verdict": "PASS", "items": dict.fromkeys((*ids, "sync-pp3"), "PASS"),
                "relay": {"pp": 3, "tokens": [[expected(n) for n in batch] for batch in BATCHES]},
                "models": {mid: dict.fromkeys((k for k, _ in notify.GATES), "PASS") for mid in ids}}

    @staticmethod
    def validation_steps():
        import yaml

        workflow = yaml.safe_load((ROOT / ".github/workflows/vllm-validation.yml").read_text(encoding="utf-8"))
        return workflow["jobs"]["validate"]["steps"]

    @staticmethod
    def summarize(steps, root, suite, outcome, **outcomes):
        step = next(s for s in steps if s.get("id") == "summary")
        code = step["run"].split("\n", 1)[1].rsplit("\nPY", 1)[0]
        env = {**os.environ, **BARE_INTERPRETER, "SUITE": suite, "OUTCOME": outcome,
               "PYTHONPATH": str(ROOT), **outcomes}
        raw = subprocess.check_output([sys.executable, "-c", code], cwd=root, env=env,
                                      text=True, timeout=10)
        return dict(line.split("=", 1) for line in raw.splitlines())

    def upstream_summary(self, checkout, deps, gate, current):
        from ci import feishu_notify as notify

        with tempfile.TemporaryDirectory() as temp:
            old = Path(temp) / "results/vllm-l15"
            old.mkdir(parents=True)
            (old / "summary.json").write_text(json.dumps({"verdict": "PASS", "items": {"old": "PASS"}}))
            root = Path(temp) / "attempt"
            directory = root / "vllm-l15"
            if current is not None:
                directory.mkdir(parents=True)
                (directory / "summary.json").write_text(json.dumps(current))
            outputs = self.summarize(self.validation_steps(), temp, "upstream", "skipped",
                                     UPSTREAM_ROOT=str(root), UPSTREAM_CHECKOUT=checkout,
                                     UPSTREAM_DEPS=deps, UPSTREAM_GATE=gate)
            report = json.loads(outputs["summary"])
            self.assertEqual(report, json.loads((directory / "workflow-summary.json").read_text()))
            self.assertFalse((old / "workflow-summary.json").exists())
            result = "failure" if gate == "skipped" else gate
            needs = {"vllm-l15": {"result": result, "outputs": outputs}}
            states = notify.job_results(needs)
            if gate != "success":
                self.assertEqual(notify.overall(states, needs)[1], "red")
            return report, notify.details_markdown(needs, states)

    def test_summarize_child_is_a_bare_interpreter(self):
        seen = {}

        def check_output(cmd, cwd, env, text, timeout):
            seen["host"] = env["HCU_ADAPTER_HOST"]
            return "summary={}\n"

        # What the GPU gate leaves in the environment of this pytest.
        with mock.patch.dict(os.environ, {"HCU_ADAPTER_HOST": "sglang"}), \
                mock.patch.object(subprocess, "check_output", check_output):
            outputs = self.summarize(self.validation_steps(), ".", "upstream", "success")
        self.assertEqual(seen["host"], "none")
        self.assertEqual(outputs, {"summary": "{}"})

    def test_upstream_summary_identifies_the_failed_stage_and_preserves_cases(self):
        for checkout, deps, gate, expected in (
            ("skipped", "skipped", "skipped", "setup"),
            ("failure", "skipped", "skipped", "upstream-checkout"),
            ("success", "failure", "skipped", "upstream-dependencies"),
            ("success", "success", "failure", "execution"),
            ("success", "success", "success", "activation"),
        ):
            with self.subTest(expected=expected):
                current = {"verdict": "FAIL", "items": {"activation": "FAIL"}} if gate == "success" else None
                report, detail = self.upstream_summary(checkout, deps, gate, current)
                self.assertEqual(report, {"verdict": "FAIL", "items": {expected: "FAIL"}})
                self.assertIn(expected, detail)
                self.assertEqual("0/1" in detail, expected == "activation")
                if expected == "upstream-checkout":
                    self.assertIn("上游源码拉取失败，测试未执行", detail)

    def test_upstream_cancelled_with_and_without_partial_results(self):
        for items in ({}, {"activation": "PASS"}, {"activation": "PASS", "norm": "FAIL"}):
            with self.subTest(items=items):
                current = {"verdict": "FAIL", "items": items} if items else None
                report, detail = self.upstream_summary("success", "success", "cancelled", current)
                self.assertEqual(report, {"verdict": "FAIL", "items": items, "interrupted": True})
                self.assertIn("执行中断，结果不完整", detail)
                self.assertNotIn("未执行", detail)
                self.assertNotIn("全部通过", detail)
                if items:
                    self.assertIn(f"已记录 {len(items)} 组，通过 1 组", detail)
                if "norm" in items:
                    self.assertIn("失败：norm", detail)

    def test_upstream_failed_gate_cannot_publish_pass_or_lose_real_failures(self):
        for state in ("PASS", "FAIL"):
            with self.subTest(state=state):
                current = {"verdict": state, "items": {"activation": state}}
                report, _ = self.upstream_summary("success", "success", "failure", current)
                self.assertEqual(report, {"verdict": "FAIL", "items": current["items"]})

    def test_upstream_missing_attempt_root_still_reports_setup_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            outputs = self.summarize(self.validation_steps(), temp, "upstream", "skipped",
                                     UPSTREAM_ROOT="", UPSTREAM_CHECKOUT="skipped",
                                     UPSTREAM_DEPS="skipped", UPSTREAM_GATE="skipped")
            self.assertEqual(json.loads(outputs["summary"]), {"verdict": "FAIL", "items": {"setup": "FAIL"}})
            self.assertFalse(list(Path(temp).iterdir()))

    @unittest.skipUnless(shutil.which("bash"), "requires Bash")
    def test_upstream_gate_and_upload_use_fresh_attempt_root(self):
        steps = self.validation_steps()
        prepare = next(s for s in steps if s.get("id") == "upstream_results")
        gate = next(s for s in steps if s.get("id") == "upstream_gate")
        upload = next(s for s in steps if s.get("uses") == "actions/upload-artifact@v4")
        self.assertIn("always()", prepare["if"])
        self.assertIn('${UPSTREAM_ROOT:?}/vllm-l15', gate["run"])
        self.assertIn('--model-root "$HCU_VLLM_MODEL_ROOT"', gate["run"])
        self.assertIn("env.UPSTREAM_ROOT", upload["with"]["path"])
        with tempfile.TemporaryDirectory() as temp:
            env = {**os.environ, "RUNNER_TEMP": ".", "GITHUB_ENV": "env"}
            for _ in range(2):
                subprocess.run(["bash", "-eo", "pipefail", "-c", prepare["run"]], cwd=temp, env=env,
                               timeout=10, check=True)
            roots = (Path(temp) / "env").read_text().splitlines()
            self.assertEqual(len(set(roots)), 2)
            for entry in roots:
                key, path = entry.split("=", 1)
                self.assertEqual(key, "UPSTREAM_ROOT")
                self.assertTrue((Path(temp) / path).is_dir())

    @unittest.skipUnless(shutil.which("bash"), "requires Bash")
    def test_pinned_checkout_retries_fetch_and_lazy_checkout_in_fresh_trees(self):
        step = next(s for s in self.validation_steps() if s.get("id") == "upstream_checkout")
        manifest = json.loads((ROOT / "tests/manifests/vllm_l15_v036.json").read_text())
        self.assertEqual(step["env"]["UPSTREAM_SHA"], manifest["commit"])
        # Never contact GitHub. Fail fetch first, then fail a lazy blob transfer.
        stub = '''
        sleep() { :; }
        timeout() { shift; "$@"; }
        git() {
          if [[ $3 == fetch ]]; then
            echo "$2" >> attempts
            [[ $attempt != 1 ]]
          elif [[ $3 == checkout ]]; then
            [[ $attempt == 3 && $RECOVER == yes ]]
          fi
        }
        '''
        for recover in ("yes", "no"):
            with self.subTest(recover=recover), tempfile.TemporaryDirectory() as temp:
                env = {**os.environ, **step["env"], "RUNNER_TEMP": ".", "GITHUB_OUTPUT": "out", "RECOVER": recover}
                result = subprocess.run(["bash", "-eo", "pipefail", "-c", stub + step["run"]],
                                        cwd=temp, env=env, capture_output=True, text=True, timeout=10, check=False)
                trees = (Path(temp) / "attempts").read_text().splitlines()
                self.assertEqual(len(set(trees)), 3)
                output = Path(temp) / "out"
                if recover == "yes":
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(output.read_text().strip(), "tree=" + trees[-1])
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(output.exists())

    @staticmethod
    def numerics_report():
        from ci.vllm_numerics_report import LIMITS, MODES, POLICY_NAME, POSITIONS
        from tools.checkpoint_accuracy import POLICY

        items = {f"{k}-{m}": "PASS" for m in MODES for k in ("fp32", "provider")}
        metrics = {
            m: {"positions": POSITIONS, "matches": POSITIONS, "operators": 1,
                "jsd": 0, "hits": int(m != "0"), "v1": "PASS",
                "maxima": dict.fromkeys(POLICY.keys() | LIMITS.keys(), 0.0)}
            for m in MODES
        }
        return {"policy": POLICY_NAME, "items": items, "metrics": metrics, "verdict": "PASS"}

    def test_numerics_diagnostic_cannot_replace_default_ci(self):
        from ci import feishu_notify as notify
        from ci.vllm_numerics_report import complete, lines

        report = self.numerics_report()
        head = {"hf_overrides": {"head_dtype": "float32"}}
        self.assertTrue(complete(report))
        self.assertFalse(complete(report, requested=head))
        effective = {"attention_backend": "TRITON_ATTN", "dtype": "bfloat16", "head_dtype": "bfloat16"}
        report.update(diagnostic=False, requested={}, effective=effective)
        self.assertTrue(complete(report))
        for request in (head, {"attention_backend": "TRITON_ATTN"},
                        {"hf_overrides": {"head_dtype": "model"}}):
            with self.subTest(request=request):
                effective["head_dtype"] = "float32" if request == head else "bfloat16"
                report.update(diagnostic=True, requested=request)
                self.assertTrue(complete(report, requested=request))
                self.assertFalse(complete(report))
                self.assertIn("独立诊断 PASS", lines(report)[0])
                job = {"result": "success", "outputs": {"summary": json.dumps(report)}}
                needs = {"vllm-numerics": job}
                self.assertEqual(notify.overall(notify.job_results(needs), needs)[1], "red")
                report["diagnostic"] = False
                self.assertFalse(complete(report))
                self.assertFalse(complete(report, requested=request))
        report.update(diagnostic=True, requested=head)
        self.assertFalse(complete(report, requested=head))  # silently fell back to BF16
        self.assertFalse(complete(report, requested={"attention_backend": "FLASH_ATTN"}))
        effective["head_dtype"] = "float32"
        report["items"]["provider-1"] = "FAIL"
        self.assertFalse(complete(report, requested=head))
        report["verdict"] = "FAIL"
        self.assertIn("独立诊断 FAIL", lines(report)[0])
        del report["requested"]
        self.assertFalse(complete(report))

    def test_numerics_jsd_consistency_in_summary_and_standalone_card(self):
        from tools.checkpoint_accuracy import POLICY

        steps = self.validation_steps()
        suite = "vllm-numerics"
        for jsd, decision, expected, color in (
            (POLICY["max_top20_tail_jsd"], "PASS", "PASS", "green"),
            (0.1, "PASS", "FAIL", "red"),
            (0.1, "FAIL", "FAIL", "red"),
        ):
            with self.subTest(jsd=jsd, decision=decision), tempfile.TemporaryDirectory() as temp:
                report = self.numerics_report()
                report["verdict"] = report["items"]["fp32-1"] = decision
                metrics = report["metrics"]
                metrics["1"]["jsd"] = jsd
                metrics["1"]["maxima"]["max_top20_tail_jsd"] = jsd
                if jsd > POLICY["max_top20_tail_jsd"]:
                    metrics["1"]["v1"] = "FAIL"
                folder = Path(temp) / "results" / suite
                folder.mkdir(parents=True)
                (folder / "summary.json").write_text(json.dumps(report))
                outputs = self.summarize(steps, temp, suite, "success")
                summary = json.loads(outputs["summary"])
                self.assertEqual(summary["verdict"], expected)
                if decision == expected:
                    self.assertEqual(summary["metrics"], metrics)
                needs = {suite: {"result": "success", "outputs": outputs}}
                env = dict(os.environ, **BARE_INTERPRETER, NEEDS_JSON=json.dumps(needs),
                           FEISHU_WEBHOOK="", FEISHU_SIGN_SECRET="")
                raw = subprocess.check_output(
                    [sys.executable, "-I", "-X", "utf8", str(ROOT / "ci/feishu_notify.py")],
                    cwd=temp, env=env, encoding="utf-8", timeout=10,
                )
                self.assertEqual(json.loads(raw)["card"]["header"]["template"], color)
                if decision == "FAIL":
                    self.assertIn("最大 JSD 0.1", raw)

    @unittest.skipUnless(shutil.which("bash"), "workflow requires Bash")
    def test_only_probe_failures_are_optional_after_install(self):
        from ci import feishu_notify as notify

        steps = self.validation_steps()
        prepare = next(s for s in steps if s.get("id") == "prepare")
        extended = next(s for s in steps if s.get("id") == "extended")
        install = next(s for s in steps if "vllm_validation_install.sh" in s.get("run", ""))
        initial = next(s for s in steps if s.get("name") == "Validate suite and reserved device")
        self.assertLess(steps.index(install), steps.index(prepare))
        self.assertLess(steps.index(prepare), steps.index(extended))
        self.assertNotIn("continue-on-error", prepare)
        self.assertIn(extended["if"], prepare["if"])
        self.assertIn("inputs.suite == 'parallel'", prepare["if"])
        self.assertEqual(extended["continue-on-error"], "${{ inputs.nightly }}")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "ci").mkdir()
            shutil.copy(ROOT / "ci/vllm_extended.sh", root / "ci")
            stub = root / "python3"
            stub.write_text('#!/bin/bash\nif [[ "$2" == tools.hcu_ci_preflight ]]; then\n'
                            '  if [[ -e busy ]]; then exit 2; fi\n  exit 0\nfi\ntouch started\nexit 23\n',
                            newline="\n")
            stub.chmod(0o755)

            def run(step, suite="vllm-comm", devices="0,1"):
                env = {**os.environ, "SUITE": suite, "HIP_VISIBLE_DEVICES": devices}
                return subprocess.run(["bash", "-e", "-c", 'export PATH="$PWD:$PATH"\n' + step["run"]],
                                      cwd=root, env=env, check=False, capture_output=True, text=True, timeout=10)

            self.assertEqual(run(initial).returncode, 0)
            (root / "busy").touch()
            self.assertEqual(run(prepare).returncode, 2)
            self.assertFalse((root / "results").exists())
            standalone = {"run": 'HCU_GPU_IDS=0,1 OUTPUT_DIR=results/standalone bash ci/vllm_extended.sh vllm-comm'}
            self.assertEqual(run(standalone).returncode, 2)
            (root / "busy").unlink()
            self.assertEqual(run(prepare, "parallel").returncode, 0)
            self.assertTrue((root / "results/vllm-parallel").is_dir())
            (root / "results/vllm-parallel").rename(root / "results/pair")
            self.assertNotEqual(run(prepare, "vllm-comm", "0,1,2").returncode, 0)
            self.assertNotEqual(run(prepare, "parallel", "0,1,2,3").returncode, 0)
            self.assertEqual(run(prepare, "parallel", "0,1,2").returncode, 0)
            self.assertEqual(run(prepare, "vllm-observe", "0").returncode, 0)
            self.assertNotEqual(run(prepare, "vllm-observe", "0").returncode, 0)
            self.assertFalse((root / "started").exists())
            self.assertEqual(run(extended, "vllm-observe", "0").returncode, 23)
            self.assertTrue((root / "started").exists())
            outputs = self.summarize(steps, root, "vllm-observe", "failure")
            needs = {"vllm-observe": {"result": "success", "outputs": outputs}}
            self.assertEqual(json.loads(outputs["summary"])["items"]["execution"], "FAIL")
            self.assertEqual(notify.overall(notify.job_results(needs), needs)[1], "red")
            self.assertNotEqual(run(extended, "vllm-observe", "0").returncode, 0)

    def test_parallel_workflow_and_card_require_all_manifest_evidence(self):
        from ci import feishu_notify as notify
        from tools.vllm_pp_relay import BATCHES, expected

        steps = self.validation_steps()
        mid = "q3-30b-a3b-ep2"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results/vllm-parallel/summary.json"
            path.parent.mkdir(parents=True)
            relay = path.with_name("relay.json")
            tokens = [[expected(length) for length in batch] for batch in BATCHES]
            path.write_text(json.dumps(self.parallel_report()))
            for bad in (None, "{", {"pp": 3, "tokens": tokens}, {"pp": 2, "tokens": tokens[:1]},
                        {"pp": 2, "tokens": [tokens[0], tokens[1][::-1]]}):
                if bad is not None:
                    relay.write_text(bad if isinstance(bad, str) else json.dumps(bad))
                outputs = self.summarize(steps, temp, "parallel", "success")
                result = json.loads(outputs["summary"])
                self.assertEqual(result["verdict"], "FAIL")
                self.assertEqual(result["items"]["sync-pp2"], "FAIL")
            for depth, first, verdict in ((2, tokens[0], "FAIL"), (3, tokens[0], "PASS"),
                                          (3, [[12, 7, 19, 14, 26, 21, 33, 28]], "FAIL")):
                relay.write_text(json.dumps({"pp": depth, "tokens": [first, tokens[1]]}))
                outputs = self.summarize(steps, temp, "parallel", "success", RELAY_PP="3")
                result = json.loads(outputs["summary"])
                self.assertEqual(result["verdict"], verdict)
                self.assertEqual(result["items"]["sync-pp3"], verdict)
            relay.write_text(json.dumps({"pp": 2, "tokens": tokens}))
            pair = json.loads(self.summarize(steps, temp, "parallel", "success", RELAY_PP="2")["summary"])
            self.assertEqual(pair["items"]["sync-pp2"], "PASS")
            self.assertNotIn("sync-pp3", pair["items"])
            self.assertEqual(pair["relay"]["pp"], 2)
            relay.write_text(json.dumps({"pp": 3, "tokens": tokens}))
            for missing in (None, "item", "model", "G4-long", "invalid", "failed", "models"):
                with self.subTest(missing=missing):
                    report = self.parallel_report()
                    if missing == "item":
                        del report["items"][mid]
                    elif missing == "model":
                        del report["models"][mid]
                    elif missing == "G4-long":
                        del report["models"][mid]["G4-long"]
                    elif missing == "failed":
                        report["models"][mid]["G4-long"] = "FAIL"
                    elif missing == "models":
                        del report["models"]
                    elif missing == "invalid":
                        report["models"][mid] = ["PASS"]
                    path.write_text(json.dumps(report))
                    outputs = self.summarize(steps, temp, "parallel", "success", RELAY_PP="3")
                    result = json.loads(outputs["summary"])
                    self.assertEqual(result, json.loads(path.with_name("workflow-summary.json").read_text()))
                    self.assertEqual(result["verdict"], "FAIL" if missing else "PASS")
                    if missing:
                        self.assertEqual(result["items"][mid], "FAIL")
                        key = "item" if missing == "item" else "G4-long"
                        self.assertIn(key, result["failed_checks"][mid])
                    # Feed the original report to the notifier too, without relying on summary repair.
                    original = {"summary": json.dumps(report), "models": json.dumps(report.get("models", {}))}
                    for data in (original, outputs):
                        needs = {"vllm-parallel": {"result": "success", "outputs": data}}
                        states = notify.job_results(needs)
                        status = notify.overall(states, needs)
                        self.assertEqual(status[1], "red" if missing else "green")
                        card = notify.build_card(needs, states, *status)
                        self.assertIn(f"**{mid}**", json.dumps(card, ensure_ascii=False))

    @unittest.skipUnless(shutil.which("bash"), "requires Bash")
    def test_mounted_model_root_is_one_argument_in_each_validation_lane(self):
        import yaml

        job = yaml.safe_load((ROOT / ".github/workflows/vllm-validation.yml").read_text())["jobs"]["validate"]
        self.assertIn("vars.HCU_VLLM_MODEL_ROOT || (inputs.suite == 'vllm-preload' && '/models')"
                      " || '/public/opendas/DL_DATA/llm-models'",
                      job["env"]["HCU_VLLM_MODEL_ROOT"])
        steps = {s["id"]: s for s in job["steps"] if "id" in s}
        models = next(s for s in job["steps"] if s.get("if") == "inputs.suite == 'models'")
        stub = '''
        python3() {
          if [[ $2 == tools.hcu_ci_preflight || $2 == tools.vllm_pp_relay ]]; then return 0; fi
          printf '%s\\n' "$@"
        }
        timeout() { shift; "$@"; }
        '''
        with tempfile.TemporaryDirectory() as temp:
            root = "/mnt/models with spaces"
            env = {**os.environ, "HCU_VLLM_MODEL_ROOT": root, "MODEL_IDS": "q25-05b", "NIGHTLY": "1",
                   "HIP_VISIBLE_DEVICES": "0,1,2", "RELAY_PP": "3", "UPSTREAM_ROOT": temp}
            for step in (steps["upstream_gate"], models, steps["parallel"]):
                args = subprocess.check_output(["bash", "-ec", stub + step["run"]], cwd=temp,
                                               env=env, text=True, timeout=10).splitlines()
                self.assertEqual(args.count("--model-root"), 1)
                self.assertEqual(args[args.index("--model-root") + 1], root)
            for lane in ("vllm-observe", "vllm-numerics"):
                env.update(HCU_GPU_IDS="0", OUTPUT_DIR=str(Path(temp) / lane))
                args = subprocess.check_output(["bash", "-ec", stub + 'source ci/vllm_extended.sh "$1"',
                                                "test", lane], cwd=ROOT, env=env, text=True, timeout=10).splitlines()
                self.assertEqual(args.count("--model-root"), 1)
                self.assertEqual(args[args.index("--model-root") + 1], root)

    def test_nightly_recomputes_pp3_even_when_report_claims_success(self):
        from ci import feishu_notify as notify

        for fault in ("none", "missing", "depth", "shift", "float", "item"):
            with self.subTest(fault=fault):
                report = self.parallel_report()
                if fault == "missing":
                    del report["relay"]
                elif fault == "depth":
                    report["relay"]["pp"] = 2
                elif fault == "shift":
                    report["relay"]["tokens"][0][0][1] = 7
                elif fault == "float":
                    report["relay"]["tokens"][0][0][1] = 19.0
                elif fault == "item":
                    del report["items"]["sync-pp3"]
                needs = {"vllm-parallel": {"result": "success", "outputs": {"summary": json.dumps(report)}}}
                states = notify.job_results(needs)
                self.assertEqual(states["vllm-parallel"], "success" if fault == "none" else "failure")
                icon = "✅" if fault == "none" else "❌"
                self.assertIn(f"**同步 PP3**  逐 token {icon}", notify.l2_markdown(needs, "vllm-parallel"))

    def test_parallel_card_recovers_absent_output_but_rejects_partial_output(self):
        from ci import feishu_notify as notify

        report = self.parallel_report()
        outputs = {"summary": json.dumps(report)}
        needs = {"vllm-parallel": {"result": "success", "outputs": outputs}}
        states = notify.job_results(needs)
        self.assertEqual(notify.overall(states, needs)[1], "green")
        self.assertIn("长文 ✅", notify.l2_markdown(needs, "vllm-parallel"))
        del report["models"]["q3-30b-a3b-ep2"]["G4-long"]
        outputs["models"] = json.dumps(report["models"])
        self.assertEqual(notify.overall(notify.job_results(needs), needs)[1], "red")
        self.assertIn("长文 ❌", notify.l2_markdown(needs, "vllm-parallel"))

    def test_optional_results_and_missing_evidence_are_visible_on_card(self):
        from ci import feishu_notify as notify

        good = self.parallel_report()
        gates = good["models"]
        needs = {"vllm-parallel": {"result": "success", "outputs": {
            "summary": json.dumps(good), "models": json.dumps(gates)}}}
        for raw in ("", "bad", "[]", "{}", json.dumps({"verdict": "FAIL", "items": {"q25": "PASS"}})):
            needs["vllm-observe"] = {"result": "success", "outputs": {"summary": raw}}
            results = notify.job_results(needs)
            self.assertEqual(results["vllm-observe"], "failure")
            self.assertEqual(notify.overall(results, needs)[1], "red")
            card = json.dumps(notify.build_card(needs, results, *notify.overall(results, needs)), ensure_ascii=False)
            self.assertEqual(card.count("**q3-30b-a3b-ep2**"), 1)
            self.assertNotIn("全部通过", card)
        del needs["vllm-observe"]
        self.assertEqual(notify.overall(notify.job_results(needs), needs)[1], "green")

    def test_wheel_digest_binds_both_files_and_rejects_extra_wheels(self):
        if shutil.which("bash") is None:
            self.skipTest("wheel digest requires Bash")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ci").mkdir()
            (root / "packaging").mkdir()
            shutil.copy(ROOT / "ci/vllm_wheel_digest.sh", root / "ci")
            def digest():
                return subprocess.run(["bash", "ci/vllm_wheel_digest.sh", "."], cwd=root,
                                      capture_output=True, text=True, timeout=10)
            native = root / "sgl_kernel-v1.whl"
            native.write_bytes(b"native")
            self.assertEqual(digest().returncode, 0)  # single distribution release
            (root / "packaging/build.sh").touch()
            self.assertNotEqual(digest().returncode, 0)
            adapter = root / "hcu_adapter-v1.whl"
            adapter.write_bytes(b"python")
            original = digest()
            self.assertEqual(original.returncode, 0, original.stderr)
            self.assertRegex(original.stdout.strip(), "^[0-9a-f]{64}$")
            native.write_bytes(b"changed")
            self.assertNotEqual(digest().stdout, original.stdout)
            native.write_bytes(b"native")
            adapter.write_bytes(b"changed")
            self.assertNotEqual(digest().stdout, original.stdout)
            (root / "sgl_kernel-extra.whl").touch()
            self.assertNotEqual(digest().returncode, 0)

    def test_nightly_has_separate_vllm_layers_and_model_input(self):
        text = (ROOT/".github/workflows/hcu-nightly-test.yml").read_text(encoding="utf-8")
        for value in ("  vllm-l15:", "  vllm-l2:", "vllm_l2_models:", "vllm-validation.yml"):
            self.assertIn(value, text)

    def test_pr_selects_upstream_not_model_servers(self):
        text = (ROOT/".github/workflows/pr-hcu-test.yml").read_text(encoding="utf-8")
        self.assertIn("  vllm-l15:", text)
        self.assertNotIn("  vllm-l2:", text)
        self.assertIn("source_tree: ${{ steps.stage.outputs.source_tree }}", text)
        self.assertIn("source-tree: ${{ needs.build.outputs.source_tree }}", text)
        self.assertIn("git rev-parse 'HEAD^{tree}'", text)

    def test_pr_vllm_jobs_bind_l0_and_build_and_keep_extra_suites_manual(self):
        pr = (ROOT/".github/workflows/pr-hcu-test.yml").read_text(encoding="utf-8")
        validation = (ROOT/".github/workflows/vllm-validation.yml").read_text(encoding="utf-8")
        self.assertIn("source_commit: ${{ steps.checkout.outputs.commit }}", pr)
        self.assertIn("ref: ${{ needs.build.outputs.source_commit }}", pr.split("  vllm-lane:")[1])
        self.assertIn('[[ "$L0_COMMIT" == "$BUILT_COMMIT" ]]', pr)
        for job in ("vllm-l15", "vllm-extended"):
            block = pr.split(f"  {job}:\n")[1].split("\n  vllm-")[0]
            self.assertIn("l0-commit: ${{ needs.l0.outputs.source_commit }}", block)
            self.assertIn("source-commit: ${{ needs.build.outputs.source_commit }}", block)
        manual = pr.split("  vllm-extended:")[1]
        self.assertIn("github.event_name == 'workflow_dispatch'", manual)
        for suite in ("vllm-comm", "vllm-readiness", "vllm-observe", "vllm-numerics"):
            self.assertIn(suite, manual)
            self.assertIn(suite, validation)
        self.assertIn('[[ "$L0_COMMIT" == "$SOURCE_COMMIT" ]]', validation)
        self.assertIn("!startsWith(inputs.lane, 'vllm')", pr)

    def test_reusable_workflow_pins_upstream_and_runs_real_controllers(self):
        text = (ROOT/".github/workflows/vllm-validation.yml").read_text(encoding="utf-8")
        for value in ("workflow_call:", "vllm-project/vllm", "770a0d5eab903ce8c34f7fd24334cb190dabae94",
                      "tools.vllm_upstream_gate", "tools.vllm_model_suite", "if: always()"):
            self.assertIn(value, text)
        self.assertNotIn("continue-on-error: true", text)

    def test_hip_graph_leak_segment_reaches_nightly_summary_and_feishu_card(self):
        import yaml

        from ci import feishu_notify as notify

        gate = (ROOT / "ci/l1_gpu_gate.sh").read_text(encoding="utf-8")
        self.assertIn("L1: hip_graph_leak WARN", gate)
        self.assertIn("tests/adapter/test_hip_graph_heap_leak.py", gate)
        pr = yaml.safe_load((ROOT / ".github/workflows/pr-hcu-test.yml").read_text(encoding="utf-8"))
        l1 = pr["jobs"]["l1"]
        self.assertTrue(any("ci/l1_gpu_gate.sh" in step.get("run", "") for step in l1["steps"]))

        nightly = yaml.safe_load((ROOT / ".github/workflows/hcu-nightly-test.yml").read_text(encoding="utf-8"))
        summary = next(step for step in nightly["jobs"]["l15"]["steps"] if step.get("id") == "summary")
        code = summary["run"].split("\n", 1)[1].rsplit("\nPY", 1)[0]
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "l15_run.log"
            log.write_text(
                "L1: l0 PASS\n"
                "L1: hip_graph_leak FAIL\n"
                "L1: kernels PASS\n"
                "L1: RED  (hip_graph_leak)\n",
                encoding="utf-8",
            )
            output = subprocess.check_output(
                [sys.executable, "-c", code, str(log)], cwd=temp,
                env={**os.environ, **BARE_INTERPRETER}, text=True, timeout=10,
            )
        items = json.loads(output.strip().split("json=", 1)[1])
        self.assertEqual(items["items"]["hip_graph_leak"], "FAIL")
        self.assertEqual(items["items"]["kernels"], "PASS")
        needs = {"l15": {"result": "failure", "outputs": {"summary": json.dumps(items)}}}
        results = notify.job_results(needs)
        details = notify.details_markdown(needs, results)
        self.assertIn("hip_graph_leak", details)
        card = notify.build_card(needs, results, *notify.overall(results, needs))
        self.assertIn("hip_graph_leak", json.dumps(card, ensure_ascii=False))

    def test_notifications_include_both_frameworks_and_keep_red_observations(self):
        spec = importlib.util.spec_from_file_location("vllm_notify_test", ROOT/"ci/feishu_notify.py")
        notify = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(notify)
        jobs = dict(notify.JOBS)
        self.assertIn("vllm-l15", jobs)
        self.assertIn("vllm-l2", jobs)
        needs = {"vllm-l15": {"result": "success", "outputs": {"summary": json.dumps({"items": {"norm": "FAIL"}})}}}
        details = notify.details_markdown(needs, notify.job_results(needs))
        self.assertIn("norm", details)
        self.assertNotIn("全部通过", details)
        self.assertIn("存在失败", notify.overall(notify.job_results(needs), needs)[0])

    @unittest.skipUnless(os.name == "posix", "CI installation requires Bash")
    def test_native_only_git_tree_drift_is_rejected_before_installation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"ci").mkdir()
            script = root/"ci/vllm_validation_install.sh"
            script.write_text((ROOT/"ci/vllm_validation_install.sh").read_text())
            (root/"native.cc").write_text("old")
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            def commit():
                subprocess.run(["git", "-C", str(root), "add", "."], check=True)
                subprocess.run(["git", "-C", str(root), "-c", "user.name=CI", "-c", "user.email=ci@example.test",
                                "commit", "-qm", "fixture"], check=True)
            commit()
            expected = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD^{tree}"], text=True).strip()
            (root/"native.cc").write_text("new")
            commit()
            for tree in (expected, ""):
                result = subprocess.run(["bash", str(script), "/missing-ci-wheels", tree],
                                        capture_output=True, text=True, timeout=10,
                                        env={**os.environ, "GIT_CONFIG_GLOBAL": str(root/"isolated.gitconfig")})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Git tree mismatch", result.stderr)

    @unittest.skipUnless(os.name == "posix", "CI installation requires Bash")
    def test_build_subprocess_trusts_only_this_checkout_with_foreign_owner(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/"checkout with spaces"
            (root/"ci").mkdir(parents=True)
            (root/"packaging").mkdir()
            script = root/"ci/vllm_validation_install.sh"
            script.write_text((ROOT/"ci/vllm_validation_install.sh").read_text())
            (root/"packaging/build.sh").write_text(
                "set -e\npython3 - <<'PY'\nimport subprocess\n"
                "subprocess.check_call(['git', 'status', '--porcelain'])\n"
                "subprocess.check_call(['git', 'describe', '--always'])\n"
                "print('SCM_NESTED_GIT_OK')\nPY\nexit 86\n")
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            subprocess.run(["git", "-C", str(root), "-c", "user.name=CI", "-c", "user.email=ci@example.test",
                            "commit", "-qm", "fixture"], check=True)
            env = {**os.environ, "GIT_CONFIG_GLOBAL": str(Path(temp)/"isolated.gitconfig"),
                   "GIT_CONFIG_NOSYSTEM": "1", "GIT_TEST_ASSUME_DIFFERENT_OWNER": "1", "GIT_CONFIG_COUNT": "0"}
            env.pop("GIT_CONFIG_PARAMETERS", None)
            probe = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                   env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(probe.returncode, 128)
            self.assertIn("dubious ownership", probe.stderr)
            result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=10)
            # The fixture exits before wheel installation: only the nested SCM calls run.
            self.assertEqual(result.returncode, 86, result.stdout+result.stderr)
            self.assertIn("SCM_NESTED_GIT_OK", result.stdout)
            entries = subprocess.check_output(["git", "config", "--global", "--get-all", "safe.directory"],
                                              env=env, text=True).splitlines()
            self.assertEqual(entries, [str(root.resolve())])
            other = Path(temp)/"other-checkout"
            subprocess.run(["git", "init", "-q", str(other)], check=True)
            probe = subprocess.run(["git", "-C", str(other), "status", "--porcelain"],
                                   env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(probe.returncode, 128)


if __name__ == "__main__":
    unittest.main()
