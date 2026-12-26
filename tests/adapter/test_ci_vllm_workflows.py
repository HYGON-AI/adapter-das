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


class WorkflowTests(unittest.TestCase):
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
        self.assertTrue(any("--devices 0 --out results/vllm-l2" in s.get("run", "") for s in job["steps"]))

    @staticmethod
    def parallel_report():
        from ci import feishu_notify as notify

        ids = ("q3-32b-tp2", "q3-30b-a3b-ep2")
        return {"verdict": "PASS", "items": dict.fromkeys(ids, "PASS"),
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
        self.assertIn("--model-root /public/opendas/DL_DATA/llm-models", gate["run"])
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

    def test_numerics_jsd_consistency_in_summary_and_standalone_card(self):
        from ci.vllm_numerics_report import LIMITS, MODES, POLICY_NAME, POSITIONS
        from tools.checkpoint_accuracy import POLICY

        steps = self.validation_steps()
        suite = "vllm-numerics"
        for jsd, decision, expected, color in (
            (POLICY["max_top20_tail_jsd"], "PASS", "PASS", "green"),
            (0.1, "PASS", "FAIL", "red"),
            (0.1, "FAIL", "FAIL", "red"),
        ):
            with self.subTest(jsd=jsd, decision=decision), tempfile.TemporaryDirectory() as temp:
                items = {f"{k}-{m}": "PASS" for m in MODES for k in ("fp32", "provider")}
                items["fp32-1"] = decision
                metrics = {
                    m: {"positions": POSITIONS, "matches": POSITIONS, "operators": 1,
                        "jsd": 0, "hits": int(m != "0"), "v1": "PASS",
                        "maxima": dict.fromkeys(POLICY.keys() | LIMITS.keys(), 0.0)}
                    for m in MODES
                }
                metrics["1"]["jsd"] = jsd
                metrics["1"]["maxima"]["max_top20_tail_jsd"] = jsd
                if jsd > POLICY["max_top20_tail_jsd"]:
                    metrics["1"]["v1"] = "FAIL"
                report = {"policy": POLICY_NAME, "items": items, "metrics": metrics, "verdict": decision}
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

        steps = self.validation_steps()
        mid = "q3-30b-a3b-ep2"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results/vllm-parallel/summary.json"
            path.parent.mkdir(parents=True)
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
                    outputs = self.summarize(steps, temp, "parallel", "success")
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
