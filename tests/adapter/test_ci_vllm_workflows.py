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
    def test_daily_image_matches_the_existing_publisher(self):
        import yaml
        from ci.vllm_runtime_check import daily_image
        target = json.loads((ROOT / "ci/line_card.json").read_text(encoding="utf-8"))["targets"]["vllm"]
        publisher = yaml.safe_load((ROOT / ".github/workflows/nightly-image.yml").read_text(encoding="utf-8"))
        build = publisher["jobs"]["build-image"]
        namespace = build["env"]["IMAGE_NAMESPACE"]
        self.assertEqual(target["image_repository"], namespace + "/vllm")
        self.assertIn('LATEST_TAG="${REGISTRY}/${IMAGE_NAMESPACE}/${{ matrix.image }}:${IMAGE_VERSION}-latest"',
                      next(s["run"] for s in build["steps"] if s.get("name") == "Build and push"))
        for version in (target["version"], "1.2.3"):
            with self.subTest(version=version):
                self.assertEqual(daily_image("registry.example:5000", dict(target, version=version)),
                                 f"registry.example:5000/{namespace}/vllm:{version}-latest")

    def test_daily_image_rejects_malformed_inputs(self):
        from ci.vllm_runtime_check import daily_image
        target = dict(version="1.2.3", image_repository="ci/vllm")
        for registry, config in [("", target), ("wrong/path", target),
                                 ("registry", dict(target, version="1.2.3\nother=x")),
                                 ("registry", dict(target, image_repository="ci/sglang"))]:
            with self.assertRaises(ValueError):
                daily_image(registry, config)

    def test_vllm_jobs_use_the_core_image_and_isolate_discovery(self):
        import yaml
        for name in ("hcu-nightly-test", "pr-hcu-test"):
            path = ROOT / f".github/workflows/{name}.yml"
            jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
            read = next(s for s in jobs["image"]["steps"] if s.get("id") == "read")
            self.assertEqual(read["run"].count("python3 -ISB ci/vllm_runtime_check.py --image"), 1)
            sglang = next(s for s in jobs["image"]["steps"] if s.get("id") == "sglang_image")
            self.assertNotIn("ci_docker_image", read["run"])
            self.assertNotIn("GH_TOKEN", sglang.get("env", {}))
            self.assertIn("ci/ci_docker_image", sglang["run"])
            if name == "hcu-nightly-test":
                self.assertEqual(sglang["if"], jobs["l15"]["if"])
                self.assertEqual(read["if"], jobs["vllm-build"]["if"])
            else:
                self.assertIn("!startsWith(inputs.lane, 'vllm')", sglang["if"])
                self.assertIn("inputs.lane == 'all'", read["if"])
                self.assertIn('"ci-all"', read["if"])
            self.assertEqual(read["env"]["HARBOR_SITE"], "${{ vars.HARBOR_SITE }}")
            self.assertNotIn("actions", jobs["image"].get("permissions", {}))
            self.assertNotIn("GH_TOKEN", read["env"])
            self.assertNotIn("gh api", read["run"])
            self.assertIn("vllm_image", jobs["image"]["outputs"])
            for key, job in jobs.items():
                if key.startswith("vllm-"):
                    spec = job.get("container", job.get("with", {}))
                    self.assertEqual(spec["image"], "${{ needs.image.outputs.vllm_image }}", key)
                elif key in ("l1", "l15", "l2"):
                    self.assertEqual(job["container"]["image"], "${{ needs.image.outputs.image }}")
                code = "\n".join(s.get("run", "") for s in job.get("steps", []))
                self.assertEqual("pip uninstall -y hcu-vllm-das-plugin" in code,
                                 key == "vllm-lane")
            if name == "hcu-nightly-test":
                steps = str(jobs["vllm-build"]["steps"])
                self.assertLess(steps.index("vllm_runtime_check.py"), steps.index("packaging/build.sh"))

    def test_core_image_preflight_fails_before_inventory(self):
        from ci import vllm_runtime_check as guard
        dist = mock.Mock(version="0.36.0+dtk2610.torch2130")
        dist.locate_file.return_value = ROOT / "vllm"
        spec = mock.Mock(origin=ROOT / "vllm/__init__.py")
        with mock.patch.object(guard.metadata, "distribution", return_value=dist) as find, \
                mock.patch.object(guard.util, "find_spec", return_value=spec):
            guard.verify("0.36.0")
            with self.assertRaisesRegex(SystemExit, "Wrong vLLM"):
                guard.verify("0.33.0")
            spec.origin = ROOT / "other/vllm/__init__.py"
            with self.assertRaisesRegex(SystemExit, "import does not resolve"):
                guard.verify("0.36.0")
            find.side_effect = guard.metadata.PackageNotFoundError("vllm")
            with self.assertRaisesRegex(SystemExit, "Missing vLLM"):
                guard.verify("0.36.0")

    def test_vllm_l2_card_names_failed_extra_gates_safely(self):
        from ci import feishu_notify as notify

        model = "q4-ple-w8a8:rust"
        attack = "[bad](https://invalid)<at>all</at>"
        gates = dict.fromkeys((key for key, _ in notify.GATES), "PASS")
        gates.update({"MTP": "FAIL", "G5-graph": "FAIL", "tools": "PASS", attack: "FAIL"})
        outputs = {"models": json.dumps({model: gates, attack: {"G1-launch": "FAIL"}})}
        needs = {jid: {"outputs": outputs} for jid in ("l2", "vllm-l2")}
        for order in ("", f"{model} {attack} **spoof**"):
            with self.subTest(order=order), mock.patch.dict(os.environ, VLLM_L2_MODELS=order):
                card = notify.l2_markdown(needs, "vllm-l2", "vLLM", "VLLM_L2_MODELS")
                self.assertIn(f"**{model}**  启动 ✅  生成 ✅  精度 ✅  长文 ✅", card)
                self.assertIn("MTP ❌", card)
                self.assertIn("G5-graph ❌", card)
                self.assertEqual(card.count("其他门禁 ❌"), 1)
                self.assertIn("**无效模型 ID**  启动 ❌", card)
                for unsafe in ("tools", "[bad]", "<at>", "spoof"):
                    self.assertNotIn(unsafe, card)
        with mock.patch.dict(os.environ, L2_MODELS=model):
            self.assertNotIn("❌", notify.l2_markdown(needs))

    def plan_models(self, selection):
        steps = self.validation_steps()
        plan = next(s for s in steps if s.get("id") == "l2_plan")
        self.assertEqual(plan["if"], "github.event_name == 'workflow_dispatch' && inputs.suite == 'models'")
        self.assertTrue(plan["run"].startswith('python3 -I -S - <<\'PY\' >> "$GITHUB_OUTPUT"\n'))
        self.assertNotIn("from tools", plan["run"])
        self.assertEqual(plan["env"]["MODEL_IDS"], "${{ inputs.models }}")
        self.assertLess(steps.index(plan), next(i for i, step in enumerate(steps)
                                               if "tools.hcu_ci_preflight" in step.get("run", "")))
        script = plan["run"].split("\n", 1)[1].rsplit("\nPY", 1)[0]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "env"
            path.touch()
            env = dict(os.environ, MODEL_IDS=selection, GITHUB_ENV=str(path))
            raw = subprocess.check_output([sys.executable, "-I", "-S", "-c", script], env=env,
                                          cwd=ROOT, text=True, stderr=subprocess.PIPE, timeout=10)
            return dict(line.split("=", 1) for line in path.read_text().splitlines()), raw.strip()

    def test_manual_qwen_rejects_invalid_selections(self):
        self.assertEqual(self.plan_models("q25-05b q3-32b q3-30b-a3b"), ({}, ""))
        for value in ("", "unknown", "q3-32b q3-32b", "q38-27b-fp8", "q38-next-int8:bad",
                      "q4-ple-w4a8 q3-32b", "q3-32b\nq4-ple-w4a8", "q4-ple-w8a8 --manifest other",
                      "q4-ple-w4a8 q38-next-int8", "q3-32b:graphs", "--devices 0,1,2,3"):
            with self.subTest(value=value), self.assertRaises(subprocess.CalledProcessError):
                self.plan_models(value)

    @unittest.skipUnless(shutil.which("bash"), "requires Bash")
    def test_manual_qwen_modes_and_reservation(self):
        steps = self.validation_steps()
        step = next(s for s in steps if s.get("name") == "vLLM L2 real server suite")
        check = next(s for s in steps if s.get("name") == "Validate suite and reserved device")
        for stage in (step, check, next(s for s in steps if s.get("id") == "summary")):
            self.assertEqual(stage["env"]["QWEN_DEVICES"], "${{ steps.l2_plan.outputs.devices }}")
        stub = 'python3() { printf "%s\\n" "$@"; }\n'
        for model in ("q38-27b-bf16", "q38-27b-prefix", "q38-27b-int8",
                      "q38-27b-bf16-fa", "q38-27b-int8-fa",
                      "q36-27b-bf16-fa", "q36-27b-int8-fa", "q36-35b-a3b-bf16-fa",
                      "q4-ple-w4a8", "q4-ple-w8a8", "q38-next-int8",
                      "q4-ple-w4a8-tp-aiter", "q4-ple-w8a8-tp-aiter", "q4-ple-fp8-tp-aiter",
                      "q38-next-int8-tp-aiter", "q38-next-fp8-tp-aiter"):
            devices = "0,1,2,3" if model.startswith("q38-next-") else "0,1"
            suffix = {"q38-27b-prefix": ":graphs", "q4-ple-w4a8": ":frontends",
                      "q38-27b-bf16-fa": ":graphs", "q38-27b-int8-fa": ":rust",
                      "q4-ple-w8a8": ":rust", "q38-next-int8": ":rust"}.get(model, "")
            masks, output = self.plan_models(model + suffix)
            self.assertEqual(masks, {"HIP_VISIBLE_DEVICES": devices, "CUDA_VISIBLE_DEVICES": devices})
            self.assertEqual(output, "devices=" + devices)
            env = dict(os.environ, **masks, QWEN_DEVICES=devices, MODEL_IDS=model + suffix, NIGHTLY="1", SUITE="models",
                       WEIGHT_LOADING="", HCU_VLLM_MODEL_ROOT="/model", COMPARE_FRONTENDS="false",
                       COMPARE_GRAPHS="false" if suffix in (":graphs", ":rust") else "true")
            argv = ["bash", "-eu", "-c", stub + step["run"]]
            preflight = ["bash", "-eu", "-c", stub + check["run"]]
            self.assertEqual(subprocess.check_output(preflight, env=env, text=True).splitlines(),
                             ["-m", "tools.hcu_ci_preflight", "--devices", devices, "--wait-for-release"])
            command = subprocess.check_output(argv, env=env, text=True).splitlines()
            mode = ["--compare-frontends"] if suffix == ":frontends" else ["--compare-graphs", "--probe-logprobs"]
            if suffix != ":frontends":
                mode.extend(["--graph-frontend", "rust" if suffix == ":rust" else "python"])
            self.assertEqual(command, ["-m", "tools.vllm_model_suite", "--devices", devices,
                                       "--out", "results/vllm-l2", "--model-root", "/model",
                                       "--manifest", "tests/manifests/vllm_qwen_mtp_v036.json",
                                       "--startup-timeout", "3600", *mode, model])
        for key in masks:
            for command in (preflight, argv):
                self.assertNotEqual(subprocess.run(command, env=dict(env, **{key: "0"})).returncode, 0)

    def test_aiter_tp_requires_matching_plugin_and_inventory_in_every_mode(self):
        from ci.vllm_l2_report import check_summary

        model = "q4-ple-w4a8-tp-aiter"
        for mode in ("graphs", "rust", "frontends"):
            request = f"{model}:{mode}"
            arms = ("python", "rust") if mode == "frontends" else ("eager", "default")
            gates = dict.fromkeys(("G1-launch", "G2-generation", "G3-precision", "G4-long",
                                   "MTP", "tools", "prefix-cache", "aiter-experts"), "PASS")
            if mode != "frontends":
                gates.update({"G5-graph": "PASS", "probe-logprobs": "PASS"})
            packages = {"vllm": "0.36.0", "hcu-vllm-das-plugin": "0.36.0+git.1"}
            report = dict(items={model: "PASS"}, models={model: gates}, verdict="PASS",
                          packages=packages, probe_logprobs=True,
                          graph_frontend="rust" if mode == "rust" else "python",
                          placements={model: {arm: dict(devices=[0, 1], tp=2, enable_expert_parallel=False,
                                                       architectures=["gfx936"] * 2) for arm in arms}})
            with self.subTest(mode=mode):
                self.assertTrue(check_summary(report, request, "0,1"))
                self.assertFalse(check_summary(dict(report, packages={"vllm": "0.36.0"}), request, "0,1"))
                for arm in arms:
                    placement = report["placements"][model][arm]
                    for changes in (dict(tp=4), dict(tp=2.0), dict(enable_expert_parallel=True),
                                    dict(enable_expert_parallel=0), dict(devices=[0, 0])):
                        with mock.patch.dict(placement, changes):
                            self.assertFalse(check_summary(report, request, "0,1"))
                    for key in ("tp", "enable_expert_parallel"):
                        with mock.patch.dict(placement):
                            del placement[key]
                            self.assertFalse(check_summary(report, request, "0,1"))
                gates.pop("aiter-experts")
                self.assertFalse(check_summary(report, request, "0,1"))

    def test_l2_layout_is_mandatory_without_an_aiter_inventory(self):
        from ci.vllm_l2_report import _required_gates, check_summary
        from tools import vllm_model_suite as suite

        cases = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_qwen_mtp_v036.json"))
        for case in cases:
            if not case.get("manual_l2") or "aiter_experts" in case:
                continue
            mid, tp = case["id"], case["tp"]
            mask = ",".join(map(str, range(tp)))
            request = mid + ":frontends"
            args = dict(devices=list(range(tp)), tp=tp, enable_expert_parallel=case.get("enable_expert_parallel", False))
            arms = {arm: suite._placement(args) for arm in ("python", "rust")}
            report = dict(verdict="PASS", packages={"vllm": "0.36.0"}, items={mid: "PASS"},
                          placements={mid: arms}, models={mid: dict.fromkeys(_required_gates(case), "PASS")})
            with self.subTest(mid=mid):
                self.assertTrue(check_summary(report, request, mask))
                for arm in arms.values():
                    for key, value in (("tp", 1), ("tp", float(tp)),
                                       ("enable_expert_parallel", not args["enable_expert_parallel"]),
                                       ("enable_expert_parallel", int(args["enable_expert_parallel"]))):
                        with mock.patch.dict(arm, {key: value}):
                            self.assertFalse(check_summary(report, request, mask))
                        with mock.patch.dict(arm):
                            arm.pop(key)
                            self.assertFalse(check_summary(report, request, mask))

    def test_manual_l2_report_requires_opt_in_and_fp8_weight_placement(self):
        from ci.vllm_l2_report import check_summary

        for model, tp in (("q38-27b-fp8", 2), ("q4-ple-fp8-tp-aiter", 2), ("q38-next-fp8-tp-aiter", 4)):
            devices = list(range(tp))
            mask = ",".join(map(str, devices))
            gates = dict.fromkeys(("G1-launch", "G2-generation", "G3-precision", "G4-long",
                                   "MTP", "tools", "prefix-cache", "aiter-experts"), "PASS")
            arms = {arm: dict(devices=devices, tp=tp, enable_expert_parallel=False,
                              fp8_weights=True, architectures=["gfx938"] * tp) for arm in ("python", "rust")}
            report = dict(items={model: "PASS"}, models={model: gates}, verdict="PASS",
                          packages={"vllm": "0.36.0", "hcu-vllm-das-plugin": "0.36.0"},
                          placements={model: arms})
            request = model + ":frontends"
            with self.subTest(model=model):
                if model == "q38-27b-fp8":
                    self.assertFalse(check_summary(report, request, mask))
                    continue
                self.assertTrue(check_summary(report, request, mask))
                for arm in arms.values():
                    for change in (dict(fp8_weights=False), dict(fp8_weights=1), dict(architectures=None),
                                   dict(architectures=["gfx938"] * (tp - 1)),
                                   dict(architectures=["gfx938"] * (tp - 1) + ["gfx936"])):
                        with mock.patch.dict(arm, change):
                            self.assertFalse(check_summary(report, request, mask))
                # A matching pair of duplicate device lists is not a TP reservation.
                with mock.patch.dict(arms["python"], devices=[0] * tp), mock.patch.dict(
                    arms["rust"], devices=[0] * tp
                ):
                    self.assertFalse(check_summary(report, request, ",".join(["0"] * tp)))

    def test_manual_qwen_notification_preserves_raw_evidence(self):
        from ci import feishu_notify as notify

        model = "q4-ple-w8a8"
        request = model + ":frontends"
        gates = {"G1-launch": "PASS", "MTP": "FAIL"}
        result = {"items": {model: "FAIL"}, "models": {model: gates}, "verdict": "FAIL"}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "results/vllm-l2"
            root.mkdir(parents=True)
            (root / "summary.json").write_text(json.dumps(result))
            outputs = self.summarize(self.validation_steps(), temp, "models", "failure",
                                     MODEL_IDS=request, QWEN_DEVICES="0,1")
        self.assertEqual(json.loads(outputs["summary"]), result)
        self.assertEqual(json.loads(outputs["models"]), {request: gates})
        needs = {"vllm-l2": {"result": "failure", "outputs": outputs}}
        with mock.patch.dict(os.environ, VLLM_L2_MODELS=request):
            card = notify.l2_markdown(needs, "vllm-l2", "vLLM", "VLLM_L2_MODELS")
        self.assertIn(request, card)
        self.assertNotIn("未执行", card)
        self.assertEqual(notify.overall(notify.job_results(needs), needs)[1], "red")

    def test_manual_pr_l2_uses_the_shared_manifest_and_pr_wheel(self):
        import yaml

        directory = ROOT / ".github/workflows"
        pr = yaml.safe_load((directory / "pr-hcu-test.yml").read_text(encoding="utf-8"))
        events = pr.get("on", pr.get(True))
        self.assertIn("vllm-l2", events["workflow_dispatch"]["inputs"]["lane"]["options"])
        job = pr["jobs"]["vllm-extended"]
        self.assertIn("github.event_name == 'workflow_dispatch'", job["if"])
        self.assertIn('"vllm-l2"', job["if"])
        self.assertEqual(job["with"]["suite"], "${{ inputs.lane == 'vllm-l2' && 'models' || inputs.lane }}")
        self.assertEqual(job["with"]["ref"], "${{ needs.build.outputs.source_commit }}")
        self.assertEqual(job["with"]["wheel-dir"], "${{ needs.build.outputs.wheel_dir }}")
        self.assertNotIn("nightly", job["with"])
        self.assertNotIn("models", job["with"])
        validation = yaml.safe_load((directory / "vllm-validation.yml").read_text(encoding="utf-8"))
        inputs = validation.get("on", validation.get(True))["workflow_call"]["inputs"]
        self.assertIs(inputs["compare-graphs"]["default"], True)
        manifest = json.loads((ROOT / "tests/manifests/vllm_l2_models.json").read_text(encoding="utf-8"))
        self.assertEqual(inputs["models"]["default"].split(), [case["id"] for case in manifest["models"]])

    def test_default_l2_requires_the_manifest_gates_and_both_arms(self):
        from ci.vllm_l2_report import check_summary

        ids = "q25-05b q3-32b q3-30b-a3b"
        passed = dict.fromkeys(ids.split(), "PASS")
        base = dict.fromkeys(("G1-launch", "G2-generation", "G3-precision", "G4-long"), "PASS")
        report = {"verdict": "PASS", "items": passed, "models": {mid: dict(base) for mid in passed},
                  "packages": {"vllm": "0.36.0+dtk2610.torch2130"}}
        self.assertFalse(check_summary(report, ids, ""))
        report.update(probe_logprobs=True, placements={
            mid: {name: dict(devices=[0], tp=1, enable_expert_parallel=False)
                  for name in ("eager", "default")} for mid in passed})
        for gates in report["models"].values():
            gates.update({"G5-graph": "PASS", "probe-logprobs": "PASS"})
        self.assertFalse(check_summary(report, ids, ""))
        report["models"]["q25-05b"]["sampling"] = "PASS"
        self.assertTrue(check_summary(report, ids, ""))
        plugin = "hcu-vllm-das-plugin"
        mixed = {"vllm": "0.36.0", plugin: "0.33.0"}
        for packages in (None, {}, [], {"vllm": None}, {"vllm": "0.33.0"}, mixed,
                         {**mixed, plugin: None}, {"vllm": "0.36.0+"}, {"vllm": "0.36.0rc1"}):
            with self.subTest(packages=packages):
                self.assertFalse(check_summary(dict(report, packages=packages), ids, ""))
        self.assertTrue(check_summary(dict(report, packages={**mixed, plugin: "0.36.0+local.4"}), ids, ""))
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "results/vllm-l2/summary.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps(report))
            steps = self.validation_steps()
            for nightly in ("0", "1"):
                env = dict(MODEL_IDS=ids, L2_PAIR="graphs", NIGHTLY=nightly)
                p.write_text(json.dumps(report))
                outputs = self.summarize(steps, temp, "models", "success", **env)
                self.assertEqual(json.loads(outputs["summary"]), report)
                p.write_text(json.dumps(dict(report, probe_logprobs=False)))
                with self.assertRaises(subprocess.CalledProcessError):
                    self.summarize(steps, temp, "models", "success", **env)
        report["placements"]["q3-32b"]["default"]["devices"] = [1]
        self.assertFalse(check_summary(report, ids, ""))
        report["placements"]["q3-32b"]["default"]["devices"] = [0]
        del report["models"]["q3-32b"]["G5-graph"]
        self.assertFalse(check_summary(report, ids, ""))

    def test_l2_rejects_stale_or_missing_evidence_after_successful_step(self):
        model = "q4-ple-w4a8"
        steps = self.validation_steps()
        summary = next(s for s in steps if s.get("id") == "summary")
        self.assertIn("steps.l2_models.outcome", summary["env"]["OUTCOME"])
        gates = dict.fromkeys(("G1-launch", "G2-generation", "G3-precision", "G4-long",
                               "MTP", "tools", "prefix-cache", "G5-graph", "probe-logprobs"), "PASS")
        placements = dict.fromkeys(("eager", "default"), dict(devices=[0, 1], tp=2, enable_expert_parallel=True))
        result = {"items": {model: "PASS"}, "models": {model: gates}, "verdict": "PASS",
                  "packages": {"vllm": "0.36.0", "hcu-vllm-das-plugin": "0.36.0+git.1"},
                  "placements": {model: placements}, "graph_frontend": "rust", "probe_logprobs": True}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results/vllm-l2/summary.json"
            path.parent.mkdir(parents=True)
            for changes in (None, {"graph_frontend": "python"}, {"probe_logprobs": False},
                            {"packages": {"vllm": "0.33.0", "hcu-vllm-das-plugin": "0.33.0"}},
                            {"packages": {"vllm": "0.36.0", "hcu-vllm-das-plugin": "0.33.0"}},
                            {"packages": {}},
                            {"items": {"stale": "PASS"}}, {"placements": {model: {"default": {}}}},
                            {"models": {model: dict(gates, MTP="FAIL")}},
                            {"models": {model: {k: v for k, v in gates.items() if k != "G5-graph"}}}):
                if changes is not None:
                    path.write_text(json.dumps(dict(result, **changes)))
                with self.subTest(changes=changes), self.assertRaises(subprocess.CalledProcessError):
                    self.summarize(steps, temp, "models", "success", MODEL_IDS=model + ":rust", QWEN_DEVICES="0,1")
            path.write_text(json.dumps(result))
            outputs = self.summarize(steps, temp, "models", "success", MODEL_IDS=model + ":rust", QWEN_DEVICES="0,1")
            self.assertEqual(json.loads(outputs["summary"]), result)
            with self.assertRaises(subprocess.CalledProcessError):
                self.summarize(steps, temp, "models", "success", MODEL_IDS=model + ":frontends", QWEN_DEVICES="0,1")
            outputs = self.summarize(steps, temp, "models", "failure", MODEL_IDS=model + ":rust", QWEN_DEVICES="0,1")
            self.assertEqual(json.loads(outputs["summary"])["verdict"], "FAIL")

    def test_pr_and_nightly_graph_pairs_replay_logprobs(self):
        import yaml

        workflow = yaml.safe_load((ROOT / ".github/workflows/vllm-validation.yml").read_text(encoding="utf-8"))
        step = next(s for s in workflow["jobs"]["validate"]["steps"]
                    if s.get("name") == "vLLM L2 real server suite")
        self.assertNotIn("NIGHTLY", step["env"])
        for nightly, graph, frontend, expected in (
            ("1", "true", "false", ["--compare-graphs", "--probe-logprobs"]),
            ("0", "true", "false", ["--compare-graphs", "--probe-logprobs"]),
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

    def test_full_upstream_dispatch_keeps_pr_build_and_nightly_trust_separate(self):
        import yaml

        workflows = ROOT / ".github/workflows"
        pr = yaml.safe_load((workflows / "pr-hcu-test.yml").read_text(encoding="utf-8"))
        validation = yaml.safe_load((workflows / "vllm-validation.yml").read_text(encoding="utf-8"))
        flag = "full-vllm-upstream"
        for workflow, event in ((pr, "workflow_dispatch"), (validation, "workflow_call")):
            option = workflow.get("on", workflow.get(True))[event]["inputs"][flag]
            self.assertEqual(option["type"], "boolean")
            self.assertIs(option["default"], False)
        caller = pr["jobs"]["vllm-l15"]
        self.assertIn("inputs.lane == 'vllm' || inputs.lane == 'all'", caller["if"])
        self.assertEqual(caller["with"][flag],
                         "${{ github.event_name == 'workflow_dispatch' && inputs.full-vllm-upstream }}")
        self.assertNotIn(flag, pr["jobs"]["vllm-extended"]["with"])
        self.assertNotIn("nightly", caller["with"])
        self.assertEqual(caller["with"]["wheel-dir"], "${{ needs.build.outputs.wheel_dir }}")
        job = validation["jobs"]["validate"]
        condition = "inputs.suite == 'upstream' && (inputs.nightly || inputs.full-vllm-upstream)"
        self.assertIn(condition, job["runs-on"])
        for mask in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            self.assertIn(condition + ")) && '0,1,2,3'", job["env"][mask])
        download = next(s for s in job["steps"] if s.get("uses") == "actions/download-artifact@v4")
        self.assertEqual(download["if"], "inputs.nightly && inputs.wheel-artifact != ''")
        install = next(s for s in job["steps"] if "WHEEL_DIR" in s.get("env", {}))
        self.assertEqual(install["env"]["NIGHTLY"], "${{ inputs.nightly && '1' || '0' }}")

    @unittest.skipUnless(shutil.which("bash"), "requires Bash")
    def test_upstream_runs_one_controller_and_propagates_its_status(self):
        gate = next(s for s in self.validation_steps() if s.get("id") == "upstream_gate")
        self.assertEqual(gate["env"]["NIGHTLY"], "${{ inputs.nightly && '1' || '0' }}")
        self.assertEqual(gate["env"]["FULL_UPSTREAM"], "${{ inputs.full-vllm-upstream && '1' || '0' }}")
        stub = 'python3() { printf "%s\\n" "$@"; return 17; }\n'
        for nightly, full in (("0", "0"), ("0", "1"), ("1", "0")):
            with self.subTest(nightly=nightly, full=full):
                matrix = nightly == "1" or full == "1"
                mask = "0,1,2,3" if matrix else "0"
                env = dict(os.environ, NIGHTLY=nightly, FULL_UPSTREAM=full, HIP_VISIBLE_DEVICES=mask,
                           UPSTREAM_TREE="src", HCU_VLLM_MODEL_ROOT="model root", UPSTREAM_ROOT="out")
                result = subprocess.run(["bash", "-eu", "-c", stub + gate["run"]], env=env,
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 17, result.stderr)
                controller = (["tools.vllm_upstream_matrix", "--devices", mask] if matrix
                              else ["tools.vllm_upstream_gate"])
                self.assertEqual(result.stdout.splitlines(), [
                    "-m", *controller, "--up-tree", "src", "--model-root", "model root", "--out", "out/vllm-l15",
                ])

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
        self.assertNotIn("inputs.suite", job["env"]["HCU_VLLM_MODEL_ROOT"])
        check = next(s for s in job["steps"] if s.get("name") == "Validate suite and reserved device")
        self.assertIn('vllm-preload) [[ "$GITHUB_EVENT_NAME" == workflow_dispatch && "$NIGHTLY" == 0 ]]',
                      check["run"])

    def test_transfer_checkpoint_uses_the_same_named_model_under_the_reserved_root(self):
        from tools import vllm_model_suite as suite
        with tempfile.TemporaryDirectory() as tmp:
            shared = Path(tmp) / "shared mount"
            flat = Path(tmp) / "local"
            nested = shared / "qwen3" / "Qwen3-8B"
            nested.mkdir(parents=True)
            (nested / "config.json").touch()
            with mock.patch.object(suite, "DEFAULT_MODEL_ROOT", shared), \
                    mock.patch.object(suite, "LOCAL_MODEL_ROOT", flat):
                self.assertEqual(suite.transfer_checkpoint(shared), nested)
                self.assertEqual(suite.transfer_checkpoint(flat), nested)
                # An explicitly configured root must never borrow another mount.
                other = Path(tmp) / "custom"
                self.assertEqual(suite.transfer_checkpoint(other), other / "Qwen3-8B")
                # Do not silently substitute a different copy for a broken local model.
                local = flat / "Qwen3-8B"
                local.mkdir(parents=True)
                (local / "model.safetensors").touch()
                self.assertEqual(suite.transfer_checkpoint(flat), local)
                (local / "config.json").touch()
                self.assertEqual(suite.transfer_checkpoint(flat), local)
                self.assertEqual(suite.transfer_checkpoint(shared), nested)
                with mock.patch.object(suite, "DEFAULT_MODEL_ROOT", other):
                    self.assertEqual(suite.transfer_checkpoint(other), local)

    def test_empty_mount_placeholder_cannot_shadow_a_nested_checkpoint(self):
        from tools import vllm_model_suite as suite
        with tempfile.TemporaryDirectory() as tmp:
            shared, flat = Path(tmp) / "shared", Path(tmp) / "flat"
            placeholder = shared / "Qwen3-8B"
            placeholder.mkdir(parents=True)
            nested = shared / "qwen3/Qwen3-8B"
            nested.mkdir(parents=True)
            (nested / "config.json").touch()
            with mock.patch.object(suite, "DEFAULT_MODEL_ROOT", shared), \
                    mock.patch.object(suite, "LOCAL_MODEL_ROOT", flat):
                self.assertEqual(suite.transfer_checkpoint(flat), nested)
                self.assertEqual(suite.transfer_checkpoint(shared), nested)
                (nested / "config.json").unlink()
                (shared / "qwen3/Qwen3-32B").mkdir()
                self.assertEqual(suite.transfer_checkpoint(shared), placeholder)
                self.assertEqual(suite.transfer_checkpoint(flat), flat / "Qwen3-8B")
                if os.name != "nt":
                    flat.mkdir()
                    link = flat / "Qwen3-8B"
                    link.symlink_to(flat / "missing")
                    (nested / "config.json").touch()
                    self.assertEqual(suite.transfer_checkpoint(flat), link)

    def test_mooncake_summary_rejects_mixed_models_or_incomplete_phases(self):
        steps = self.validation_steps()
        with tempfile.TemporaryDirectory() as temp:
            lane = "vllm-mooncake"
            dest = Path(temp) / "results" / lane
            dest.mkdir(parents=True)
            env = dict(HCU_VLLM_MODEL_ROOT=temp, HCU_MOONCAKE_MODEL="")
            checkpoint = Path(temp) / "Qwen3-8B"
            checkpoint.mkdir()
            report = dict(model=str(checkpoint), verdict="PASS", items={"pd": "PASS", "store": "PASS"})
            path = dest / "summary.json"
            path.write_text(json.dumps(report))
            self.assertEqual(json.loads(self.summarize(steps, temp, lane, "success", **env)["summary"])["model"],
                             str(checkpoint))
            env["HCU_MOONCAKE_MODEL"] = "explicit-model"
            with self.assertRaises(subprocess.CalledProcessError):
                self.summarize(steps, temp, lane, "success", **env)
            report["model"] = env["HCU_MOONCAKE_MODEL"]
            path.write_text(json.dumps(report))
            self.summarize(steps, temp, lane, "success", **env)
            del report["items"]["pd"]
            path.write_text(json.dumps(report))
            with self.assertRaises(subprocess.CalledProcessError):
                self.summarize(steps, temp, lane, "success", **env)

    def test_preload_summary_retains_the_preflight_error_without_package_inventory(self):
        from ci.vllm_preload_report import validate_reuse
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            error = "local model config.json required"
            (root / "summary.json").write_text(json.dumps({"verdict": "FAIL", "error": error}))
            result = validate_reuse(root, tmp, "0,1")
            self.assertEqual(result["verdict"], "FAIL")
            self.assertIn(error, result["error"])

    @unittest.skipUnless(shutil.which("bash"), "requires Bash")
    def test_preload_controller_consumes_preparation_and_preserves_failure(self):
        stub = '''
        python3() {
          if [[ "$2" == tools.hcu_ci_preflight ]]; then return 0; fi
          [[ "$2" == tools.vllm_preload_reuse && "$3" == --devices && "$4" == 2,3 ]]
          [[ "$HIP_VISIBLE_DEVICES" == 2,3 && "$CUDA_VISIBLE_DEVICES" == 2,3 ]]
          [[ -z "${HCU_ADAPTER_HOST:-}" && -z "${VLLM_PLUGINS:-}" ]]
          [[ "$5" == --model-root && "$6" == "/mounted models" ]]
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
        with tempfile.TemporaryDirectory() as temp:
            mount = (Path(temp) / "test models").as_posix()
            env = dict(HCU_VLLM_MODEL_ROOT=mount, HIP_VISIBLE_DEVICES="0,1")
            root = Path(temp) / "results" / lane
            directory = root / "reuse"
            directory.mkdir(parents=True)
            sockets = ["/tmp/pc/a.sock", "/tmp/pc/b.sock"]
            model = f"{mount}/qwen3/Qwen3-8B"
            Path(model).mkdir(parents=True)
            (Path(model) / "config.json").touch()
            common = [model, "-tp", "2", "--dtype", "bfloat16"]
            daemon = dict(command=["vllm", "preload", "--model", *common, "--weight-cache-socket-dir", "/tmp/pc"],
                          pid=100, exit_code=143, identities=[[1, 2, 3], [1, 3, 4]])
            report = dict(tp=2, model=model, devices=["0", "1"], architectures=["gfx936"] * 2,
                          packages={"vllm": "0.36.0+dtk2610"},
                          verdict="PASS", sockets=sockets, daemon=daemon, clients=[])
            daemon_log = directory / "daemon.log"
            daemon_log.write_text("(MainProcess pid=100) Weight cache daemon READY: node 0/1 serving 2 daemon(s) in /tmp/pc\n"
                + "".join(f"Weight cache target daemon rank {i} serving on {p}\n" for i, p in enumerate(sockets))
                + "".join(f"Weight cache target daemon rank {k} sent 430 storages (+35 aliases) to engine\n"
                          for k in (0, 1)))
            for i in (1, 2):
                name = f"ipc-pc-{i}"
                ranks = {str(k): dict(pid=10*i+k, tensors=436) for k in (0, 1)}
                command = ["vllm", "serve", *common, "--served-model-name", name, "--load-format", "ipc_cache",
                           "--host", "127.0.0.1", "--port", str(8010 + i), "--max-num-seqs", "64",
                           "--model-loader-extra-config", json.dumps({"socket_dir": "/tmp/pc", "fallback": False})]
                report["clients"].append(dict(model=name, command=command, pid=100+i, exit_code=0,
                                               shutdown=dict(returncode=0, escalation=None, nanobind_leak=False,
                                                             device_fault=False),
                                               ranks=ranks, answer="4"))
                args = dict(model_tag=model, model=model, served_model_name=[name], tensor_parallel_size=2,
                            load_format="ipc_cache", model_loader_extra_config=json.loads(command[-1]),
                            host="127.0.0.1", port=8010 + i, dtype="bfloat16", max_num_seqs=64)
                (directory / f"client{i}.log").write_text(
                    f"(APIServer pid={100+i}) INFO [startup.py:96] non-default args: {args!r}\n"
                    f"(EngineCore pid={200+i}) Initializing a V1 LLM engine (v0.36.0+dtk2610) with config: "
                    f"model={model!r}, dtype=torch.bfloat16, load_format=ipc_cache, tensor_parallel_size=2, "
                    f"served_model_name={name}, enable_prefix_caching=True\n" + "".join(
                    f"(Worker_TP{k} pid={10*i+k}) INFO Mapped 436 tensors from the weight cache daemon "
                    "via zero-copy sharing\n" for k in (0, 1)))
            child = directory / "summary.json"
            child.write_text(json.dumps(report))
            summary = self.summarize(steps, temp, lane, "success", **env)
            self.assertEqual(json.loads(summary["summary"])["model"], model)
            self.assertEqual(json.loads(summary["summary"])["items"], {"preload-tp2-reuse": "PASS"})
            self.assertEqual(validate_reuse(directory, str(Path(temp) / "wrong"), "0,1")["verdict"], "FAIL")
            with self.assertRaises(subprocess.CalledProcessError):
                self.summarize(steps, temp, lane, "failure", **env)
            for fault in ("fallback", "wrong-rank", "missing-client", "wrong-devices", "wrong-answer",
                          "sigterm", "missing-shutdown", "old-core", "old-plugin", "shutdown-timeout",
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
                elif fault == "sigterm":
                    second["exit_code"] = second["shutdown"]["returncode"] = 143
                elif fault == "missing-shutdown":
                    del second["shutdown"]
                elif fault == "old-core":
                    bad["packages"]["vllm"] = "0.33.0"
                elif fault == "old-plugin":
                    bad["packages"]["hcu-vllm-das-plugin"] = "0.33.0"
                elif fault == "shutdown-timeout":
                    second["shutdown"]["escalation"] = "worker"
                child.write_text(json.dumps(bad))
                if fault == "missing-summary":
                    child.unlink()
                with self.subTest(fault=fault):
                    self.assertEqual(validate_reuse(directory, mount, "0,1")["verdict"], "FAIL")
            child.write_text(json.dumps(report))
            for filename, before, after in (
                ("client2.log", "ipc-pc-2", "ipc-pc-1"),
                ("client2.log", "pid=102", "pid=101"),
                ("client2.log", "v0.36.0", "v0.33.0"),
                ("client2.log", "8012", "8011"),
                ("client2.log", "load_format=ipc_cache", "load_format=auto"),
                ("client2.log", "False", "True"),
                ("client2.log", f"model='{model}'", "model='/other'"),
                ("client2.log", "dtype=torch.bfloat16", "dtype=torch.float16"),
                ("client2.log", "sharing", "sharing\nnanobind: leaked 4 instances!"),
                ("daemon.log", "sent 430", "sent 0"),
                ("daemon.log", "pid=100", "pid=200"),
                ("daemon.log", "aliases)", "aliases)\nException ignored in atexit callback: finalize"),
            ):
                path = directory / filename
                good = path.read_text()
                with self.subTest(filename=filename, before=before):
                    self.assertIn(before, good)
                    path.write_text(good.replace(before, after, 1))
                    self.assertEqual(validate_reuse(directory, mount, "0,1")["verdict"], "FAIL")
                path.write_text(good)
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
                    "--out", env["OUTPUT_DIR"], "--compare-graphs", "--probe-logprobs",
                    *(["--model-root", root] if root else []), mid,
                ])

    def test_pp_mtp_rejects_incomplete_and_mislabeled_evidence(self):
        import hashlib

        from ci.vllm_parallel_report import GATES, validate_pp_mtp
        from tools import vllm_model_suite as suite
        from tools.vllm_runtime_versions import PLUGIN

        for precision in PP_VARIANTS:
            fmt = precision.removesuffix("-rust")
            rust = precision.endswith("-rust")
            version = "0.36.0+dtk2610.torch2130" if rust else "0.36.0"
            with self.subTest(weights=precision), tempfile.TemporaryDirectory() as tmp:
                root, lane = Path(tmp), "vllm-pp-mtp-" + precision
                mid = f"q36-{precision}-pp2-tp2-ep-mtp3"
                gates = dict.fromkeys((*GATES, "MTP", "G5-graph", "tools", "probe-logprobs"), "PASS")
                settings = json.loads((ROOT / "tests/manifests/vllm_pp_mtp_v036.json").read_text())
                config = settings["defaults"]["tool_probe"]
                profile = {**settings["defaults"], **next(m for m in settings["models"] if m["id"] == mid)}
                receipt = dict(tool_choice="auto", tool_ok=True, structured_ok=True, reasoning_usage_ok=True,
                               tool_call_count=1, matching_call_count=1, generated_tool_starts=1,
                               finish_reason="tool_calls", presence_penalty=1.5, has_reasoning=True)
                summary = {"verdict": "PASS", "items": {mid: "PASS"}, "models": {mid: gates},
                           "probe_logprobs": True, "packages": {"vllm": version}}
                case = dict(id=mid, workers=4, tp=2, enable_expert_parallel=True, fp8_weights=fmt == "fp8",
                            weight_format=fmt, rust_requested=rust,
                            tool_probe=config, tools=dict(normal=receipt, stream=dict(receipt, stream=True)),
                            model_path="/models/" + profile["path"], model_config_sha256="a" * 64, devices=[0, 1, 2, 3],
                            graph_probes=[" 3", " 9"],
                            responses={gate: {"usage": {"prompt_tokens": 9}, "choices": ["ok"]}
                                       for gate in GATES[1:]},
                            verdict="PASS", runtime={"dtype": "bfloat16", "frontend": "rust" if rust else "python"}, gates=gates,
                            speculation=dict(pp_ranks=[0, 1], drafts=4, draft_tokens=12,
                                             accepted_tokens=6, accepted_by_position=[3, 2, 1],
                                             verified_by_position=[4, 4, 4]))
                for mode in ("eager", "default"):
                    path = root / mid / mode / "result.json"
                    path.parent.mkdir(parents=True)
                    self.assertEqual(validate_pp_mtp(summary, root, lane)["verdict"], "FAIL")
                    eager = mode == "eager"
                    case["graph_services"] = {"eager": f"ci-{mid}-" + "a" * 32, "graph": f"ci-{mid}-" + "b" * 32}
                    name = case["served_model_name"] = case["graph_services"]["eager" if eager else "graph"]
                    arm = dict(profile, eager=eager, verify_graphs=True)
                    case["command"] = suite.server_argv(arm, case["model_path"], 16276, name)
                    rows = [dict(prompt=p, model=name, finish_reason="stop",
                                 usage=dict(prompt_tokens=5, completion_tokens=1, total_tokens=6))
                            for p in suite.GRAPH_PROMPTS]
                    case["probe_receipts"] = dict(original=rows, replay=rows)
                    case["probe_logprobs"] = [
                        [dict(token=t, logprob=-1, top_logprobs={t: -1, "b": -2, "c": -3, "d": -4, "e": -5})]
                        for t in case["graph_probes"]]
                    header = (f"Frontend selection: frontend={case['runtime']['frontend']}\n"
                              + ("Launching Rust frontend\n" if rust else "")
                              + "[startup.py:96] non-default args: {'tensor_parallel_size': 2, "
                              "'pipeline_parallel_size': 2, 'enable_expert_parallel': True}\n"
                              "(Worker_PP0_TP0_EP0 pid=15) INFO Loading model\n"
                              "(Worker_PP1_TP0_EP0 pid=16) INFO Loading model\n"
                              "(EngineCore pid=11) INFO 12-28 08:00:00 [core.py:162] "
                              f"Initializing a V1 LLM engine (v{version}) with config: model={case['model_path']!r}, "
                              "speculative_config=SpeculativeConfig(method='mtp', num_spec_tokens=3), "
                              "dtype=torch.bfloat16, tensor_parallel_size=2, pipeline_parallel_size=2, "
                              f"data_parallel_size=1, decode_context_parallel_size=1, enforce_eager={eager}, "
                              f"served_model_name={name},\n").encode()
                    path.with_name("server.log").write_bytes(header)
                    if mode == "default":
                        marker = (b"(Worker_PP1_TP0_EP0 pid=16) INFO 12-28 08:01:00 [vllm_graph_worker.py:46] "
                                  b"HCU worker dispatch dp=0 rank=2 - Mode: FULL_AND_PIECEWISE **CUDAGraph Stats:** "
                                  if rust else b"- Mode: FULL_AND_PIECEWISE\n**CUDAGraph Stats:**\n")
                        full = marker + b"| 1 | 1 | 0 | FULL | 1 |\n"
                        pw = marker + b"| 5 | 8 | 3 | PIECEWISE | 1 |\n"
                        before = header + b"Graph capturing finished in 2 secs\n" + pw
                        after = before + full + pw + pw
                        path.with_name("server.log").write_bytes(after + full)
                        case["graphs"] = suite.graph_evidence(after.decode())
                        window = case["probe_graph_window"] = suite.probe_graph_window(before, after, output_rank=2)
                    path.write_text(json.dumps(case))
                self.assertEqual(validate_pp_mtp(summary, root, lane)["verdict"], "PASS")
                # Only old Rust receipts may add the no-op immediately before the parser.
                flag = "--enable-auto-tool-choice"
                command = case["command"]
                prefix = command[:-2] if rust else command[:-3]
                parser = ["--tool-call-parser", config["parser"]]
                alternate = prefix + ([flag] if rust else []) + parser
                path.write_text(json.dumps(dict(case, command=alternate)))
                self.assertEqual(validate_pp_mtp(summary, root, lane)["verdict"], "PASS" if rust else "FAIL")
                bad_port = command.copy()
                bad_port[bad_port.index("--port") + 1] = flag
                for invalid in (bad_port, prefix + [flag, flag] + parser, prefix + parser + [flag],
                                command[:-2], command[:-1] + ["other"], command + parser):
                    path.write_text(json.dumps(dict(case, command=invalid)))
                    self.assertEqual(validate_pp_mtp(summary, root, lane)["verdict"], "FAIL")
                path.write_text(json.dumps(case))
                paired = dict(summary, packages={"vllm": version, PLUGIN: "0.36.0+dtk2610"})
                self.assertEqual(validate_pp_mtp(paired, root, lane)["verdict"], "PASS")
                missing = {k: v for k, v in summary.items() if k != "packages"}
                self.assertEqual(validate_pp_mtp(missing, root, lane)["verdict"], "FAIL")
                for packages in (None, {}, {PLUGIN: "0.36.0"}, {"vllm": version, PLUGIN: "0.33.0"}):
                    self.assertEqual(validate_pp_mtp(dict(summary, packages=packages), root, lane)["verdict"], "FAIL")
                # Keep log lengths and probe window offsets unchanged. Check each
                # arm independently, then a matching but obsolete pair of wheels.
                stale = version.replace("0.36.0", "0.33.0")
                other = version.replace("2610", "2611") if rust else stale
                logs = {}
                for arm in ("eager", "default"):
                    file = root / mid / arm / "server.log"
                    logs[file] = file.read_bytes()
                    file.write_bytes(logs[file].replace(version.encode(), other.encode()))
                    self.assertEqual(validate_pp_mtp(summary, root, lane)["verdict"], "FAIL")
                    file.write_bytes(logs[file])
                for file, raw in logs.items():
                    file.write_bytes(raw.replace(version.encode(), stale.encode()))
                self.assertEqual(validate_pp_mtp(paired, root, lane)["verdict"], "FAIL")
                old_summary = dict(summary, packages={"vllm": stale})
                self.assertEqual(validate_pp_mtp(old_summary, root, lane)["verdict"], "FAIL")
                for file, raw in logs.items():
                    file.write_bytes(raw)
                for change in (dict(probe_logprobs=False), dict(performance_mode="interactivity"),
                               dict(kernel_config={}), dict(compilation_config={}), dict(hf_overrides={})):
                    self.assertEqual(validate_pp_mtp(dict(summary, **change), root, lane)["verdict"], "FAIL")
                for old, new in ((name.encode(), name.replace("-bbbb", "-aaaa").encode()),
                                 (b"pipeline_parallel_size=2", b"pipeline_parallel_size=1")):
                    path.with_name("server.log").write_bytes((after + full).replace(old, new))
                    self.assertEqual(validate_pp_mtp(summary, root, lane)["verdict"], "FAIL")
                # A valid graph table and digest with only one of the two original prefills.
                partial = before + full + pw
                short = dict(case, graphs=suite.graph_evidence(partial.decode()),
                             probe_graph_window=suite.probe_graph_window(before, partial, output_rank=2))
                path.with_name("server.log").write_bytes(partial)
                path.write_text(json.dumps(short))
                self.assertEqual(validate_pp_mtp(summary, root, lane)["verdict"], "FAIL")
                path.with_name("server.log").write_bytes(after + full)
                path.write_text(json.dumps(case))
                if rust:
                    # A matching raw log and digest from another DP or PP stage
                    # cannot stand in for the output worker of this TP2/PP2 pair.
                    for old, wrong in ((b"dp=0 rank=2", b"dp=0 rank=0"),
                                       (b"dp=0 rank=2", b"dp=7 rank=2"),
                                       (b"PP1_TP0_EP0 pid=16", b"PP0_TP0_EP0 pid=15"),
                                       (b"PP1_TP0_EP0 pid=16", b"PP1_TP0_EP0 pid=93")):
                        bad = header + after[len(header):].replace(old, wrong)
                        wrong_window = dict(window, sha256=hashlib.sha256(bad[len(before):]).hexdigest())
                        path.with_name("server.log").write_bytes(bad)
                        path.write_text(json.dumps(dict(case, probe_graph_window=wrong_window)))
                        self.assertEqual(validate_pp_mtp(summary, root, lane)["verdict"], "FAIL")
                    path.with_name("server.log").write_bytes(after + full)
                    path.write_text(json.dumps(case))
                path.write_text(json.dumps({key: value for key, value in case.items() if key != "probe_graph_window"}))
                self.assertEqual(validate_pp_mtp(summary, root, lane)["verdict"], "FAIL")
                for faults in ({"graphs": dict(case["graphs"], source="api" if rust else "worker_dispatch")},
                               {"probe_receipts": None}, {"probe_logprobs": []},
                               {"command": case["command"] + ["--performance-mode", "interactivity"]},
                               {"command": case["command"] + ["--pipeline-parallel-size", "1"]},
                               {"gates": dict(gates, **{"probe-logprobs": "FAIL"})},
                               {"probe_graph_window": dict(window, end_byte=window["end_byte"] + 1)},
                               {"probe_graph_window": dict(window, sha256="0" * 64)},
                               {"probe_graph_window": suite.probe_graph_window(before, before + full, output_rank=2)},
                               {"graph_probes": [" 3", " 9!"]},
                               {"gates": dict(gates, **{"G5-graph": "FAIL"})},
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
                               {"speculation": dict(case["speculation"], accepted_by_position=[2, 3, 1])},
                               {"speculation": dict(case["speculation"], verified_by_position=[4, 4, 3])},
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
                "models": {mid: dict.fromkeys((k for k, _ in notify.GATES), "PASS") for mid in ids},
                "placements": {mid: {"devices": [0, 1]} for mid in ids}}

    @staticmethod
    def parallel_runs(root, report, model_root):
        import hashlib

        from ci.vllm_parallel_report import MANIFEST
        from tools.vllm_model_suite import load_models, server_argv

        for case in load_models(MANIFEST):
            mid, tp = case["id"], case["tp"]
            ep = case.get("enable_expert_parallel", False)
            checkpoint = (model_root / case["path"]).resolve()
            checkpoint.mkdir(parents=True)
            config = json.dumps({"_name_or_path": mid}).encode()
            (checkpoint / "config.json").write_bytes(config)
            path, alias = str(checkpoint), "ci-" + mid + "-" + "b" * 32
            run = dict(id=mid, pid=19, tp=tp, enable_expert_parallel=ep, workers=tp,
                       devices=report["placements"][mid]["devices"],
                       model_config_sha256=hashlib.sha256(config).hexdigest(),
                       model_path=path, served_model_name=alias, command=server_argv(case, path, 8000, alias),
                       verdict="PASS", gates=report["models"][mid])
            log = ("(APIServer pid=19) INFO 12-31 00:00:00 [startup.py:96] Starting server\n"
                   "(EngineCore pid=20) INFO 12-31 00:00:01 [core.py:162] Initializing a V1 LLM engine "
                   f"(v0.36.0+dtk2610) with config: model={path!r}, speculative_config=None, "
                   f"tensor_parallel_size={tp}, pipeline_parallel_size=1, data_parallel_size=1, "
                   f"decode_context_parallel_size=1, dcp_comm_backend=ag_rs, served_model_name={alias}, "
                   "enable_prefix_caching=True\n"
                   "(Worker pid=31) INFO 12-31 00:00:04 [parallel_state.py:2510] "
                   f"rank 0 in world size {tp} is assigned as DP rank 0, PP rank 0, PCP rank 0, "
                   f"TP rank 0, ETP rank 0, EP rank {'0' if ep else 'N/A'}, EPLB rank N/A\n")
            for rank in range(tp):
                suffix = f"_EP{rank}" if ep else ""
                log += f"(Worker_TP{rank}{suffix} pid={31 + rank}) INFO Loading model\n"
            (root / mid).mkdir()
            (root / mid / "result.json").write_text(json.dumps(run))
            (root / mid / "server.log").write_text(log)

    def test_parallel_report_requires_real_tp_and_ep_groups(self):
        from ci.vllm_parallel_report import validate_pair

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = self.parallel_report()
            self.parallel_runs(root, report, root / "models")
            (root / "relay.json").write_text(json.dumps(report["relay"]))
            dense, moe = report["models"]

            def replay(value=None):
                return validate_pair(value or self.parallel_report(), root, 3,
                                     model_root=root / "models", devices="0,1,2")

            passed = replay()
            self.assertEqual(passed["verdict"], "PASS")
            self.assertEqual(passed["process_groups"][moe]["worker_pids"],
                             {"Worker_TP0_EP0": 31, "Worker_TP1_EP1": 32})
            for mid, old, new in (
                (dense, "tensor_parallel_size=2", "tensor_parallel_size=1"),
                (dense, "Worker_TP1", "Worker"),
                (dense, "Worker_TP0", "Worker_TP0_EP0"),
                (dense, "APIServer pid=19", "APIServer pid=17"),
                (moe, "world size 2", "world size 1"),
                (moe, "_EP1", ""),
                (moe, "_EP1", "_EP0"),
                (moe, "EP rank 0", "EP rank N/A"),
                (moe, "pid=32", "pid=31"),
                (moe, "Worker pid=31", "Worker pid=32"),
                (moe, "served_model_name=ci-", "served_model_name=other-"),
            ):
                with self.subTest(mid=mid, old=old, new=new):
                    path = root / mid / "server.log"
                    content = path.read_text()
                    self.assertIn(old, content)
                    path.write_text(content.replace(old, new))
                    try:
                        failed = replay()
                        self.assertEqual(failed["verdict"], "FAIL")
                        self.assertEqual(failed["items"][mid], "FAIL")
                    finally:
                        path.write_text(content)
            report["placements"][moe]["devices"] = [0]
            self.assertEqual(replay(report)["items"][moe], "FAIL")
            report = self.parallel_report()
            report["placements"][moe]["devices"] = [False, 1]
            self.assertEqual(replay(report)["items"][moe], "FAIL")
            result_path = root / moe / "result.json"
            run = json.loads(result_path.read_text())
            run["command"].remove("--enable-expert-parallel")
            result_path.write_text(json.dumps(run))
            self.assertEqual(replay()["items"][moe], "FAIL")
            (root / dense / "server.log").unlink()
            self.assertEqual(replay()["items"][dense], "FAIL")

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
               "L2_PAIR": "graphs", "NIGHTLY": "1",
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

    def test_upstream_summary_includes_the_tp2_group(self):
        for state, gate in (("PASS", "success"), ("FAIL", "failure")):
            with self.subTest(state=state):
                current = {"verdict": state, "items": {"activation": "PASS", "preload-tp2": state}}
                report, detail = self.upstream_summary("success", "success", gate, current)
                self.assertEqual(report, current)
                self.assertIn("全部通过（2 项）" if state == "PASS" else "1/2 通过；失败：preload-tp2", detail)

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

    def test_numerics_switch_consistency_in_summary_and_standalone_card(self):
        from ci.vllm_numerics_report import BF16_POLICY, MODES, POSITIONS, SWITCH_LIMIT

        steps = self.validation_steps()
        suite = "vllm-numerics"
        self.assertIn("tools.vllm_numerics --bf16-switch", (ROOT / "ci/vllm_extended.sh").read_text())
        for delta, decision, expected, color in (
            (SWITCH_LIMIT, "PASS", "PASS", "green"),
            (0.2, "PASS", "FAIL", "red"),
            (0.2, "FAIL", "FAIL", "red"),
        ):
            with self.subTest(delta=delta, decision=decision), tempfile.TemporaryDirectory() as temp:
                metrics = {
                    m: {"positions": POSITIONS, "matches": POSITIONS, "operators": 1,
                        "hits": int(m != "0"), "max_switch_logprob_error": 0}
                    for m in MODES
                }
                metrics["1"]["max_switch_logprob_error"] = delta
                report = {
                    "policy": BF16_POLICY, "metrics": metrics, "verdict": decision,
                    "items": {f"{k}-{m}": "PASS" for m in MODES for k in ("bf16", "provider")},
                    "diagnostic": False, "requested": {},
                    "effective": {"attention_backend": "TRITON_ATTN", "dtype": "bfloat16", "head_dtype": "bfloat16"},
                }
                report["items"]["bf16-1"] = decision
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
                if decision == expected:
                    self.assertEqual(raw.count("BF16 同基线 token 24/24"), 3)
                    self.assertNotIn("FP32 Top1", raw)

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

    def test_parallel_summary_checks_the_reserved_devices_and_mounted_checkpoint(self):
        steps = self.validation_steps()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "results/vllm-parallel"
            mount = Path(temp) / "mounted models"
            root.mkdir(parents=True)
            report = self.parallel_report()
            for placement in report["placements"].values():
                placement["devices"] = [5, 2]
            self.parallel_runs(root, report, mount)
            (root / "relay.json").write_text(json.dumps(report["relay"]))
            summary = root / "summary.json"
            summary.write_text(json.dumps(report))

            def replay(mask="5,2,6"):
                outputs = self.summarize(steps, temp, "parallel", "success", RELAY_PP="3",
                                         HCU_VLLM_MODEL_ROOT=str(mount), HIP_VISIBLE_DEVICES=mask)
                return json.loads(outputs["summary"])

            self.assertEqual(replay()["verdict"], "PASS")
            dense, moe = report["models"]
            result = root / dense / "result.json"
            log = root / dense / "server.log"
            original, startup = result.read_text(), log.read_text()
            for old, new in (("Qwen3-32B", "Qwen3-0.6B"), ("mounted models", "another mount")):
                with self.subTest(replacement=new):
                    result.write_text(original.replace(old, new))
                    log.write_text(startup.replace(old, new))
                    checked = replay()
                    self.assertEqual(checked["verdict"], "FAIL")
                    self.assertEqual(checked["items"][dense], "FAIL")
                    self.assertEqual(checked["items"][moe], "PASS")
            log.write_text(startup)
            result.write_text(original)
            config = Path(json.loads(original)["model_path"]) / "config.json"
            saved = config.read_bytes()
            config.write_text("{}")
            self.assertEqual(replay()["items"][dense], "FAIL")
            config.unlink()
            self.assertEqual(replay()["items"][dense], "FAIL")
            config.write_bytes(saved)
            for mask in ("2,5,6", "5,6,2", "5,2,2", "5,2", ""):
                with self.subTest(mask=mask):
                    self.assertEqual(replay(mask)["verdict"], "FAIL")
            manual = dict(RELAY_PP="2", NIGHTLY="0", HCU_VLLM_MODEL_ROOT=str(mount), HIP_VISIBLE_DEVICES="5,2")
            (root / "relay.json").write_text(json.dumps(dict(report["relay"], pp=2)))
            self.summarize(steps, temp, "parallel", "success", **manual)
            report["placements"][dense]["devices"] = [5, 6]
            summary.write_text(json.dumps(report))
            result.write_text(json.dumps(dict(json.loads(original), devices=[5, 6])))
            with self.assertRaises(subprocess.CalledProcessError):
                self.summarize(steps, temp, "parallel", "success", **manual)
            failed = json.loads((root / "workflow-summary.json").read_text())
            self.assertEqual(failed["items"][dense], "FAIL")
            self.assertEqual(failed["items"]["sync-pp2"], "PASS")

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
            mount = Path(temp) / "models"
            self.parallel_runs(path.parent, self.parallel_report(), mount)

            def summarize(depth):
                return self.summarize(steps, temp, "parallel", "success", RELAY_PP=str(depth),
                                      HCU_VLLM_MODEL_ROOT=str(mount),
                                      HIP_VISIBLE_DEVICES="0,1,2" if depth == 3 else "0,1")
            for bad in (None, "{", {"pp": 3, "tokens": tokens}, {"pp": 2, "tokens": tokens[:1]},
                        {"pp": 2, "tokens": [tokens[0], tokens[1][::-1]]}):
                if bad is not None:
                    relay.write_text(bad if isinstance(bad, str) else json.dumps(bad))
                outputs = summarize(2)
                result = json.loads(outputs["summary"])
                self.assertEqual(result["verdict"], "FAIL")
                self.assertEqual(result["items"]["sync-pp2"], "FAIL")
            for depth, first, verdict in ((2, tokens[0], "FAIL"), (3, tokens[0], "PASS"),
                                          (3, [[12, 7, 19, 14, 26, 21, 33, 28]], "FAIL")):
                relay.write_text(json.dumps({"pp": depth, "tokens": [first, tokens[1]]}))
                outputs = summarize(3)
                result = json.loads(outputs["summary"])
                self.assertEqual(result["verdict"], verdict)
                self.assertEqual(result["items"]["sync-pp3"], verdict)
            relay.write_text(json.dumps({"pp": 2, "tokens": tokens}))
            pair = json.loads(summarize(2)["summary"])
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
                    outputs = summarize(3)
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
        self.assertIn("vars.HCU_VLLM_MODEL_ROOT || '/public/opendas/DL_DATA/llm-models'",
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
