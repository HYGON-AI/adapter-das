# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the two-node PD evidence gate, without running saved commands."""

from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import re
import sys
from textwrap import dedent
import unittest
from unittest.mock import patch

from ci import vllm_pd_report as gate
from tools import vllm_mooncake_probe as probe


ADAPTER, PLUGIN, TOOLS = "a" * 40, "b" * 40, "c" * 40
CORE = "0.36.0+dtk2610.torch2130"


def _metrics(requests):
    summary = {side: dict.fromkeys(probe.TRANSFER_COUNTERS, 0) for side in gate.SIDES}
    summary["prefill"].update({probe.TRANSFERS: 8 * requests, probe.BYTES: 1024})
    summary["decode"][probe.EXTERNAL] = 8
    summary.update(model_name="served", engines_checked={"prefill": 1, "decode": 8},
                   speculative={probe.DRAFTS: 8, probe.DRAFT_TOKENS: 40, probe.ACCEPTED: 17},
                   rdma=dict(side="decode", counter_bytes=2048))
    if requests == 1:
        summary["rdma"].update(device="nic", port=1)
    else:
        summary["rdma"].update(counter="port_rcv_data", scope="port-wide")
        summary["rdma_tx"] = dict(side="prefill", counter="port_xmit_data",
                                  scope="port-wide", counter_bytes=1024)
        summary["decode_activity"] = {
            str(i): {probe.EXTERNAL: 1, probe.DRAFTS: 1, probe.DRAFT_TOKENS: 5,
                     probe.ACCEPTED: 3 if i == 0 else 2} for i in range(8)
        }
    return summary


def _node(side):
    producer = side == "prefill"
    flags = ("-pcp 8 --enable-layer-split --enforce-eager" if producer else
             "--data-parallel-size=8 --cudagraph-metrics")
    kv = dict(kv_connector="HcuLayerSplitMooncakeConnector",
              kv_connector_module_path="hcu_vllm_das.mooncake_layer_split",
              kv_role="kv_producer" if producer else "kv_consumer",
              kv_connector_extra_config=dict(device_name="nic", hcu_dspark_context=True))
    spec = dict(method="dspark", num_speculative_tokens=5)
    a2a = "deepep_high_throughput" if producer else "deepep_low_latency"
    command = (f"vllm serve /{side}/weights --served-model-name served --enable-expert-parallel "
               f"--all2all-backend {a2a} --moe-backend deep_gemm "
               f"{flags} --kv-transfer-config '{json.dumps(kv)}' --speculative-config '{json.dumps(spec)}'")
    scan = dict(mode="full", shards=2, tensors=48, payload_bytes=512,
                headers_sha256="d" * 64, weights_sha256="e" * 64, assets_sha256="f" * 64)
    return dict(command=command, node_id=("1" if producer else "2") * 64,
                device_count=8, current_scan=scan)


def _pair():
    graph = dict(captured=True, modes=["FULL_AND_PIECEWISE"], verdict="PASS",
                 dispatches={"FULL": 4, "PIECEWISE": 2, "NONE": 0},
                 batches=[dict(mode="FULL", tokens=6, padded=6, count=4),
                          dict(mode="PIECEWISE", tokens=18, padded=24, count=2)])
    ev = dict(model="served", passed=32, total=32, empty_answers=[], repeated_tail=[], truncated=[],
              results=[dict(task_id=f"HumanEval/{i}", passed=True, stop="stop", output_tokens=70,
                            reasoning_tokens=30, reasoning_chars=100) for i in range(32)],
              graphs=graph, mooncake=_metrics(32),
              chat_window=dict(expected=32, requests=32, successful_chat=32, verdict="PASS"))
    pd = dict(model="weights", architecture="gfx938", adapter_tools=TOOLS,
              runtime=dict(adapter=ADAPTER, plugin=PLUGIN, core=CORE), humaneval_file="eval.json",
              prefill=_node("prefill"), decode=_node("decode"),
              topology=dict(prefill="PCP8 EP8 DSpark5 eager", decode="DP8 EP8 DSpark5 FULL_AND_PIECEWISE",
                            connector="HcuLayerSplitMooncakeConnector", transport="Mooncake RDMA",
                            hca=["nic", "nic"]),
              probe=dict(tools=[dict(tool_ok=True, structured_ok=True, finish_reason="tool_calls",
                                     tool_call_count=1, matching_call_count=1) for _ in range(2)],
                         probe=dict(direct_decode_reference=True, model="served",
                                    reference="14321", answer="14321", deltas=_metrics(1))),
              mooncake=ev["mooncake"], graphs=dict(isolated_humaneval=graph))
    pd["prefill"].update(source_owners={str(i): str([i]) for i in range(8)},
                         swa_owners={str(i): str([f"layer.{i}"]) for i in range(8)})
    for side in gate.SIDES:
        pd[side]["runtime"] = pd["runtime"].copy()
    return pd, ev


class TestPDReport(unittest.TestCase):
    def test_decode_receipts_cannot_substitute_for_transfer_counts(self):
        receipt = dict(verdict="PASS", requests=32, unique_transfers=32, decode_engines=8,
                       draft_groups=[5, 7, 9], draft_pages={"5": 40, "7": 40, "9": 40},
                       draft_bytes=512, requests_per_engine=dict.fromkeys(gate.RANKS, 4),
                       draft_bytes_per_engine=dict.fromkeys(gate.RANKS, 64))
        data = _metrics(32)
        data["dspark_receipts"] = receipt
        gate._transfers(data, "served", 32)
        for field, value in (
            ("verdict", "FAIL"), ("unique_transfers", 31), ("requests", 33),
            ("decode_engines", 7), ("draft_groups", [5, 5, 9]),
            ("draft_pages", {"5": 40, "7": 40}), ("draft_bytes", 511),
            ("draft_pages", {"5": 40, "7": 40, "9": 433}),
            ("draft_bytes_per_engine", {**receipt["draft_bytes_per_engine"], "0": 11, "1": 117}),
            ("draft_bytes", True), ("draft_bytes_per_engine", {"0": 512}),
            ("requests_per_engine", {**receipt["requests_per_engine"], "2": 3}),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                gate._transfers(dict(data, dspark_receipts={**receipt, field: value}), "served", 32)
        data["prefill"][probe.TRANSFERS] = 248
        with self.assertRaisesRegex(ValueError, "transfer count"):
            gate._transfers(data, "served", 32)

    def check(self, pd, ev, *extra, rc=1, bind=True):
        raw = json.dumps(ev).encode()
        if bind:
            pd["humaneval_sha256"] = hashlib.sha256(raw).hexdigest()
        output = StringIO()
        argv = ["pair.json", "eval.json", "--arch", "gfx938", "--adapter", ADAPTER,
                "--adapter-tools", TOOLS, "--plugin", PLUGIN, "--core", CORE, *extra]
        with patch.object(Path, "read_bytes", side_effect=[json.dumps(pd).encode(), raw]), \
                redirect_stdout(output):
            self.assertEqual(gate.main(argv), rc, output.getvalue())
        result = json.loads(output.getvalue())
        self.assertEqual(result["verdict"], ("PASS", "FAIL", "HISTORICAL")[rc])
        return result

    def test_default_and_controlled_are_not_interchangeable(self):
        pd, ev = _pair()
        self.assertEqual(self.check(pd, ev, rc=0)["arm"], "default")
        self.check(pd, ev, "--capture-tokens", "12")
        pd["decode"]["command"] += """ -cc '{"max_decode_cudagraph_capture_tokens":12}'"""
        self.check(pd, ev)
        self.check(pd, ev, "--capture-tokens", "24")
        self.assertEqual(self.check(pd, ev, "--capture-tokens", "12", rc=0)["arm"], "controlled")
        ev["graphs"]["batches"][0]["padded"] = 18
        self.check(pd, ev, "--capture-tokens", "12")

    def test_legacy_reports_never_qualify(self):
        pd, ev = _pair()
        del pd["probe"]["tools"]
        for side in gate.SIDES:
            del pd[side]["node_id"]
            del pd[side]["device_count"]
            del pd[side]["runtime"]
        pd["runtime"]["adapter"] = ADAPTER[:7]
        self.check(pd, ev, "--historical", "--adapter", ADAPTER[:7], bind=False, rc=2)
        self.check(pd, ev, "--adapter", ADAPTER[:7], bind=False)

    def test_scored_window_needs_acceptance_on_every_decode_engine(self):
        for stalled in ({"7"}, gate.RANKS):
            with self.subTest(stalled=stalled):
                pd, ev = _pair()
                window = ev["mooncake"]
                rows = window["decode_activity"]
                for rank in stalled:
                    rows[rank][probe.ACCEPTED] = 0
                # Preserve aggregate consistency and the paired EvalScope digest.
                window["speculative"][probe.ACCEPTED] = sum(
                    row[probe.ACCEPTED] for row in rows.values()
                )
                result = self.check(pd, ev)
                self.assertIn("no accepted draft tokens on decode engine", result["error"])
                self.check(pd, ev, "--historical", rc=2)

    def test_one_accepted_per_engine_is_enough_and_probe_can_reject_all(self):
        pd, ev = _pair()
        pd["probe"]["probe"]["deltas"]["speculative"][probe.ACCEPTED] = 0
        window = ev["mooncake"]
        for row in window["decode_activity"].values():
            row[probe.ACCEPTED] = 1
        window["speculative"][probe.ACCEPTED] = len(window["decode_activity"])
        self.check(pd, ev, rc=0)

    def test_node_evidence_is_mandatory_on_both_sides(self):
        for side in gate.SIDES:
            for field in ("node_id", "device_count", "runtime"):
                with self.subTest(side=side, field=field):
                    pd, ev = _pair()
                    del pd[side][field]
                    self.check(pd, ev)

    def test_node_labels_must_match_the_independent_expectations_when_present(self):
        pd, ev = _pair()
        for side in gate.SIDES:
            pd[side].update(architecture="gfx938", adapter_tools=TOOLS)
        self.check(pd, ev, rc=0)
        for side in gate.SIDES:
            for field, invalid in (("architecture", "gfx936"), ("adapter_tools", ADAPTER),
                                   ("architecture", None), ("adapter_tools", TOOLS[:7])):
                with self.subTest(side=side, field=field, invalid=invalid):
                    pd, ev = _pair()
                    pd[side][field] = invalid
                    self.assertIn(f"node {field} mismatch", self.check(pd, ev)["error"])

    def test_offline_gate_requires_both_successful_tool_probes(self):
        pd, ev = _pair()
        rows = pd["probe"].pop("tools")
        self.check(pd, ev)
        self.check(pd, ev, "--historical", rc=2)
        for invalid in (None, [], rows[:1], rows + rows[:1], {"direct": rows[0], "proxy": rows[1]}):
            with self.subTest(invalid=invalid):
                pd["probe"]["tools"] = invalid
                self.check(pd, ev)
        for route in (0, 1):
            for field, value in (("tool_ok", False), ("tool_ok", 1), ("structured_ok", False),
                                 ("finish_reason", "stop"), ("tool_call_count", 2),
                                 ("matching_call_count", 0), ("tool_call_count", True),
                                 ("matching_call_count", 1.0)):
                with self.subTest(route=route, field=field, value=value):
                    pd, ev = _pair()
                    pd["probe"]["tools"][route][field] = value
                    self.check(pd, ev)
            pd, ev = _pair()
            del pd["probe"]["tools"][route]["matching_call_count"]
            self.check(pd, ev)
            self.check(pd, ev, "--historical")

    def test_wrong_transport_or_kernel_path(self):
        for side, original, other in (
            ("prefill", "deepep_high_throughput", "deepep_low_latency"),
            ("decode", "deepep_low_latency", "deepep_high_throughput"),
            ("decode", "deep_gemm", "auto"),
            ("prefill", "hcu_vllm_das.mooncake_layer_split", "other.connector"),
        ):
            with self.subTest(side=side, original=original):
                pd, ev = _pair()
                pd[side]["command"] = pd[side]["command"].replace(original, other)
                self.check(pd, ev)

    def test_no_overrides_hidden_after_required_flags(self):
        for side, flag in (
            ("prefill", "--no-enable-layer-split"), ("prefill", "--no-enforce-eager"),
            ("decode", "--no-cudagraph-metrics"), ("decode", "--no-enable-expert-parallel"),
            ("decode", "--no_cudagraph_metrics"), ("decode", "--cudagraph-metrics=false"),
            ("decode", "--max-cudagraph-capture-size 12"), ("decode", "-O0"),
            ("decode", "--compilation-config.cudagraph_mode=NONE"),
            ("decode", "--kv-transfer-config.kv_role=kv_both"),
            ("decode", "--config graph.yaml"), ("decode", "--config=graph.yaml"),
            ("decode", """--compilation-confi '{"max_decode_cudagraph_capture_tokens":12}'"""),
            ("decode", "--moe-backen auto"), ("decode", "--tensor-parallel-siz 2"),
            ("decode", "--spec-method ngram"), ("decode", "--spec-tokens 3"),
            ("decode", "--spec-model other"), ("decode", "--model other"),
            ("prefill", "--load-format dummy"), ("decode", "--load_format=DUMMY"),
            ("decode", "--load-format $FORMAT"), ("prefill", "-ep"),
            ("decode", "--load-format dummy --load-format auto"),
            ("decode", "--help"), ("decode", "-dp 8"), ("decode", "--host"),
            ("decode", "&& echo done"),
        ):
            with self.subTest(flag=flag):
                pd, ev = _pair()
                pd[side]["command"] += " " + flag
                self.check(pd, ev)

    def test_launch_forms_and_legacy_placeholder(self):
        pd, ev = _pair()
        cmd = pd["decode"]["command"].replace("--speculative-config", "-sc")
        cmd = cmd.replace("--data-parallel-size=8", "-dp 8").replace("--enable-expert-parallel", "-ep")
        cmd = ('VLLM_HOST_IP="$D_IP" exec ' + cmd
               + " --dtype bfloat16 --load-format safetensors --max_model_len -1")
        pd["decode"]["command"] = cmd
        self.check(pd, ev, rc=0)
        pd["decode"]["command"] = "echo " + cmd
        self.check(pd, ev)
        pd["decode"]["command"] = cmd.replace("/decode/weights", '"$MODEL"')
        self.check(pd, ev)
        self.check(pd, ev, "--historical", rc=2)

    def test_probe_receipt_and_rx_endpoint(self):
        pd, ev = _pair()
        direct = pd["probe"]["probe"]
        for answer in ("10000", "99999"):
            direct.update(reference=answer, answer=answer)
            self.check(pd, ev, rc=0)
        for answer in ("ERROR", "1234", "01234", "100000", "12345 ", 12345):
            with self.subTest(answer=answer):
                direct.update(reference=answer, answer=answer)
                self.check(pd, ev)
        for change in ({"device": "wrong"}, {"port": 0}, {"port": True}, {"port": "1"}):
            with self.subTest(change=change):
                pd, ev = _pair()
                pd["probe"]["probe"]["deltas"]["rdma"].update(change)
                self.check(pd, ev)
        for field in ("port", "device"):
            pd, ev = _pair()
            del pd["probe"]["probe"]["deltas"]["rdma"][field]
            self.check(pd, ev)

    def test_installed_core_matches_deployment(self):
        for side in gate.SIDES:
            pd, ev = _pair()
            pd[side]["packages"] = {"vllm": CORE}
            self.check(pd, ev, rc=0)
            pd[side]["packages"]["vllm"] = "0.33.0"
            self.check(pd, ev)

    def test_digest_and_isolated_window(self):
        pd, ev = _pair()
        self.check(pd, ev, rc=0)
        ev["results"][0]["output_tokens"] += 1
        self.check(pd, ev, bind=False)
        pd["mooncake"] = _metrics(1)
        self.check(pd, ev)
        pd["mooncake"] = ev["mooncake"]
        pd["graphs"]["isolated_humaneval"] = dict(ev["graphs"], batches=[])
        self.check(pd, ev)

    def test_piecewise_requires_explicit_expectation(self):
        pd, ev = _pair()
        graph = ev["graphs"]
        graph["batches"].pop(0)
        graph["dispatches"]["FULL"] = 0
        self.check(pd, ev)
        graph["modes"] = ["PIECEWISE"]
        pd["topology"]["decode"] = "DP8 EP8 DSpark5 PIECEWISE"
        self.check(pd, ev)
        self.check(pd, ev, "--expected-graph-mode", "PIECEWISE", rc=0)

    def test_runtime_topology_and_reference_fail_closed(self):
        for change in (
            lambda p: p["decode"].update(node_id=p["prefill"]["node_id"]),
            lambda p: p["prefill"].update(device_count=7),
            lambda p: p["runtime"].update(adapter=TOOLS),
            lambda p: p["runtime"].update(plugin=ADAPTER),
            lambda p: p["runtime"].update(core="0.33.0"),
            lambda p: p.update(adapter_tools=ADAPTER),
            lambda p: p["decode"].update(runtime=dict(p["runtime"], plugin=ADAPTER)),
            lambda p: p["prefill"]["source_owners"].pop("0"),
            lambda p: p["prefill"]["source_owners"].update({"6": "[False]"}),
            lambda p: p["prefill"]["swa_owners"].update({"6": "[]"}),
            lambda p: p["decode"]["current_scan"].update(weights_sha256="a" * 64),
            lambda p: p["probe"]["probe"].update(reference="wrong"),
            lambda p: p["decode"].update(command=p["prefill"]["command"]),
            lambda p: p["decode"].update(command=p["decode"]["command"] + " -tp 2"),
            lambda p: p["decode"].update(command=p["decode"]["command"] + " -cc.cudagraph_mode=NONE"),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                pd, ev = _pair()
                change(pd)
                self.check(pd, ev)

    def test_reject_inconsistent_totals_even_when_marked_pass(self):
        for change in (
            lambda e: e["chat_window"].update(requests=33),
            lambda e: e["results"][3].update(task_id="HumanEval/4"),
            lambda e: e["results"][0].update(passed=False),
            lambda e: e["results"][0].update(stop="length"),
            lambda e: e["mooncake"]["decode_activity"].pop("6"),
            lambda e: e["mooncake"]["engines_checked"].update(prefill=True),
            lambda e: e["mooncake"]["decode_activity"]["7"].update({probe.EXTERNAL: 0}),
            lambda e: e["mooncake"]["decode_activity"]["1"].update({probe.DRAFT_TOKENS: 6}),
            lambda e: e["mooncake"]["decode_activity"]["3"].update({probe.ACCEPTED: 1}),
            lambda e: e["mooncake"]["prefill"].update({probe.TRANSFERS: 255}),
            lambda e: e["mooncake"]["decode"].update({probe.ERRORS[0]: 1}),
            lambda e: e["mooncake"]["rdma_tx"].update(counter_bytes=1000),
            lambda e: e["mooncake"].pop("rdma"),
            lambda e: e["graphs"]["dispatches"].update(FULL=5),
            lambda e: e["graphs"]["batches"][0].update(count=True),
            lambda e: e["graphs"].update(worker_adjustments=[{"resolved": "PIECEWISE"}]),
            lambda e: e["graphs"].update(captured=False),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                pd, ev = _pair()
                change(ev)
                self.check(pd, ev)


class TestPDWorkflow(unittest.TestCase):
    """Run the checked-in Python steps offline with an in-memory artifact."""

    root = Path(__file__).resolve().parents[2]
    workflow = (root / ".github/workflows/vllm-pd-evidence.yml").read_text(encoding="utf-8")
    env = dict(GITHUB_WORKSPACE=str(root), RUNNER_TEMP=str(root / "runner-temp"),
               SOURCE_RUN_ID="123456", ARCH="gfx938", ADAPTER_SHA=ADAPTER, PLUGIN_SHA=PLUGIN,
               CORE_VERSION=CORE, TOOLS_SHA=TOOLS, GRAPH_MODE="FULL_AND_PIECEWISE", CAPTURE_TOKENS="")

    def test_read_only_same_repo_inputs(self):
        text = self.workflow
        triggers, jobs = text.split("\npermissions:\n")
        self.assertEqual(re.findall(r"^  (\w+):$", triggers, re.M), ["workflow_dispatch", "workflow_call"])
        for block in triggers.split("    inputs:\n")[1:]:
            self.assertEqual(set(re.findall(r"^      (\w+):$", block, re.M)),
                             {"run_id", "arch", "adapter_sha", "plugin_sha", "tools_sha",
                              "core_version", "graph_mode", "capture_tokens"})
            self.assertIn("default: FULL_AND_PIECEWISE", block)
        self.assertEqual(jobs.split("\njobs:")[0].strip(), "contents: read\n  actions: read")
        self.assertIn("persist-credentials: false", jobs)
        self.assertEqual(jobs.count("uses: actions/download-artifact@"), 1)
        for field in ("name: vllm-mooncake-pd", "repository: ${{ github.repository }}",
                      "github-token: ${{ github.token }}", "run-id: ${{ inputs.run_id }}",
                      "path: ${{ runner.temp }}/vllm-mooncake-pd"):
            self.assertIn(field, jobs)
        self.assertNotIn("--historical", text)
        self.assertNotIn("secrets.", text)

    def steps(self):
        blocks = re.findall(r"^        run: \|\n((?:          .*\n?|\n)+)", self.workflow, re.M)
        self.assertEqual(len(blocks), 2)
        self.assertNotIn("${{", "".join(blocks))
        return [compile(dedent(block), "vllm-pd-evidence.yml", "exec") for block in blocks]

    def test_reject_invalid_inputs_before_download(self):
        preflight, _ = self.steps()
        for key, value in (("SOURCE_RUN_ID", "123\n456"), ("ARCH", "gfx938; exit 0"),
                           ("ADAPTER_SHA", ADAPTER[:7]), ("PLUGIN_SHA", "--historical"),
                           ("CORE_VERSION", "0.36.0$(echo x)"), ("TOOLS_SHA", ""),
                           ("GRAPH_MODE", "NONE"), ("CAPTURE_TOKENS", "0"),
                           ("CAPTURE_TOKENS", "12 --historical")):
            with self.subTest(key=key), patch.dict(os.environ, {**self.env, key: value}):
                with self.assertRaisesRegex(SystemExit, "Invalid " + key):
                    exec(preflight, {})

    def run_gate(self, files, env=None, *, symlink=False):
        preflight, verify = self.steps()
        folder = Path(self.env["RUNNER_TEMP"]) / "vllm-mooncake-pd"
        with patch.dict(os.environ, {**self.env, **(env or {})}), patch.object(sys, "path", sys.path.copy()), \
                patch.object(Path, "iterdir", lambda p: iter(p / name for name in files)), \
                patch.object(Path, "is_symlink", lambda p: symlink and p.name.startswith("EvalScope-")), \
                patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "read_bytes", lambda p: files[str(p.relative_to(folder))]), \
                redirect_stdout(StringIO()), self.assertRaises(SystemExit) as exit_status:
            exec(preflight, {})
            exec(verify, {})
        return exit_status.exception.code

    def test_exactly_one_regular_report_pair(self):
        pd, ev = "a-PD1.json", "EvalScope-1.json"
        for names in ((pd,), (ev,), (pd, ev, "b-PD2.json"), (pd, ev, "EvalScope-2.json"),
                      (pd, ev, "extra.py"), ("EvalScope-run-PD1.json", "other.json")):
            with self.subTest(names=names):
                self.assertIn("Expected one PD report", self.run_gate(dict.fromkeys(names)))
        self.assertIn("Expected one PD report", self.run_gate({pd: None, ev: None}, symlink=True))

    def test_actual_validator_exit_code_and_controlled_arm(self):
        pd, ev = _pair()
        raw = json.dumps(ev).encode()
        pd.update(humaneval_file="EvalScope-run.json", humaneval_sha256=hashlib.sha256(raw).hexdigest())
        files = {"EvalScope-run.json": raw, "evidence-PD1.json": json.dumps(pd).encode()}
        self.assertEqual(self.run_gate(files), 0)
        for override in (dict(TOOLS_SHA=ADAPTER), dict(ARCH="gfx936"), dict(GRAPH_MODE="PIECEWISE"),
                         dict(CAPTURE_TOKENS="12"), dict(ADAPTER_SHA=PLUGIN), dict(PLUGIN_SHA=TOOLS),
                         dict(CORE_VERSION="0.36.0")):
            with self.subTest(override=override):
                self.assertEqual(self.run_gate(files, override), 1)
        pd["decode"]["command"] += """ --compilation-config '{"max_decode_cudagraph_capture_tokens":12}'"""
        files["evidence-PD1.json"] = json.dumps(pd).encode()
        self.assertEqual(self.run_gate(files), 1)
        self.assertEqual(self.run_gate(files, dict(CAPTURE_TOKENS="12")), 0)
