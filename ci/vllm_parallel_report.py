# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Validate the two-device L2 and manual four-device MTP reports."""

import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "tests/manifests/vllm_parallel_models.json"
GATES = ("G1-launch", "G2-generation", "G3-precision", "G4-long")


def model_ids():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return [model["id"] for model in manifest["models"]]


def failures(items, models):
    """List missing or non-passing evidence even if the producer claimed PASS."""
    items = items if isinstance(items, dict) else {}
    models = models if isinstance(models, dict) else {}
    failed = {}
    for mid in model_ids():
        gates = models.get(mid)
        gates = gates if isinstance(gates, dict) else {}
        problems = [] if items.get(mid) == "PASS" else ["item"]
        problems.extend(key for key in GATES if gates.get(key) != "PASS")
        if problems:
            failed[mid] = problems
    return failed


def validate(report):
    """Keep raw gate evidence and make missing checks explicit in the workflow summary."""
    if not isinstance(report, dict):
        report = {}
    for key in ("items", "models"):
        if not isinstance(report.get(key), dict):
            report[key] = {}
    failed = failures(report["items"], report["models"])
    if failed:
        report["verdict"] = "FAIL"
        report["failed_checks"] = failed
        report["items"].update(dict.fromkeys(failed, "FAIL"))
    return report


def valid_relay(relay, depth):
    """Recompute expected IDs in both the workflow and the nightly notifier."""
    from tools.vllm_pp_relay import check

    if (not isinstance(relay, dict) or depth not in (2, 3)
            or type(relay.get("pp")) is not int or relay["pp"] != depth):
        return False
    try:
        check(relay.get("tokens"))
    except ValueError:
        return False
    return True


def validate_pair(report, root, depth=2):
    """Require token IDs from this attempt alongside real TP and EP model checks."""
    report = validate(report)
    report.pop("relay", None)
    for key in ("sync-pp2", "sync-pp3"):
        report["items"].pop(key, None)
    try:
        relay = json.loads((root / "relay.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        relay = None
    if not valid_relay(relay, depth):
        report["items"][f"sync-pp{depth}"] = "FAIL"
        report["verdict"] = "FAIL"
    else:
        report["relay"] = {"pp": depth, "tokens": relay["tokens"]}
        report["items"][f"sync-pp{depth}"] = "PASS"
    return report


def _tool_evidence(run, config):
    command = run["command"]
    if (not isinstance(command, list) or run["tool_probe"] != config or "--enable-auto-tool-choice" not in command
            or command.count("--tool-call-parser") != 1
            or command[command.index("--tool-call-parser") + 1:][:1] != [config["parser"]]):
        return False
    for mode in ("normal", "stream"):
        receipt = run["tools"][mode]
        if (not isinstance(receipt, dict) or receipt.get("stream", False) is not (mode == "stream")
                or receipt.get("parallel_tool_calls", True) is not True
                or receipt["tool_choice"] != "auto" or receipt["finish_reason"] != "tool_calls"
                or receipt["presence_penalty"] != config["presence_penalty"]
                or not all(receipt[key] is True for key in (
                    "tool_ok", "structured_ok", "has_reasoning", "reasoning_usage_ok"))
                or not all(type(receipt[key]) is int and receipt[key] == 1 for key in (
                    "tool_call_count", "matching_call_count", "generated_tool_starts"))):
            return False
    return True


def validate_pp_mtp(report, root, suite):
    """Bind a paired L2 result to the requested weight format and both runs."""
    variant = suite.removeprefix("vllm-pp-mtp-")
    precision = variant.removesuffix("-rust")
    rust = variant.endswith("-rust")
    mid = f"q36-{variant}-pp2-tp2-ep-mtp3"
    checks = (*GATES, "MTP", "G5-graph", "tools")
    problems = []
    try:
        manifest = json.loads(MANIFEST.with_name("vllm_pp_mtp_v036.json").read_text(encoding="utf-8"))
        case = {item["id"]: item for item in manifest["models"]}[mid]
        settings = {**manifest["defaults"], **case}
        config = settings["tool_probe"]
        if settings["expected_weight_format"] != precision or settings.get("rust", False) is not rust:
            problems.append("manifest variant")
        if ("compilation_config" in report or "hf_overrides" in report
                or report["verdict"] != "PASS" or report["items"] != {mid: "PASS"}
                or report["models"] != {mid: dict.fromkeys(checks, "PASS")}):
            problems.append("paired gates")
        identities, services = set(), set()
        for mode in ("eager", "default"):
            run = json.loads((root / mid / mode / "result.json").read_text(encoding="utf-8"))
            command = run["command"]
            devices = tuple(run["devices"])
            identity = (run["model_path"], run["model_config_sha256"], devices)
            identities.add(identity)
            services.add(run["served_model_name"])
            if (not isinstance(command, list) or len(devices) != 4 or len(set(devices)) != 4
                    or not all(identity) or not run["served_model_name"]
                    or any(str(arg).split("=")[0] in ("--compilation-config", "-cc", "--hf-overrides")
                           for arg in command)
                    or ("--enforce-eager" in command) != (mode == "eager")
                    or (mode == "default" and "--cudagraph-metrics" not in command)):
                problems.append(f"{mode} launch evidence")
            observer = ["--worker-extension-cls", "tools.vllm_graph_worker.GraphDispatchWorker"]
            if isinstance(command, list):
                if rust and mode == "default":
                    if (command.count(observer[0]) != 1
                            or command[command.index(observer[0]):][:2] != observer):
                        problems.append("missing Rust graph observer")
                elif observer[0] in command:
                    problems.append(f"{mode} unexpected graph observer")
            if (run["id"] != mid or run["verdict"] != "PASS" or run["workers"] != 4
                    or run["tp"] != 2 or run["enable_expert_parallel"] is not True
                    or run["fp8_weights"] is not (precision == "fp8")
                    or run["weight_format"] != precision or run["rust_requested"] is not rust
                    or run["runtime"]["frontend"] != ("rust" if rust else "python")
                    or run["runtime"]["dtype"] != "bfloat16"
                    or any(run["gates"][key] != "PASS" for key in (*GATES, "MTP"))):
                problems.append(f"{mode} configuration or gates")
            if run["gates"]["tools"] != "PASS" or not _tool_evidence(run, config):
                problems.append(f"{mode} tool calls")
            spec = run["speculation"]
            positions = spec["accepted_by_position"]
            counts = (spec["drafts"], spec["draft_tokens"], spec["accepted_tokens"], *positions)
            if (any(type(x) is not int for x in counts)
                    or spec["pp_ranks"] != [0, 1] or spec["draft_tokens"] != 3 * spec["drafts"]
                    or not 0 < spec["accepted_tokens"] <= spec["draft_tokens"]
                    or len(positions) != 3 or sum(positions) != spec["accepted_tokens"]
                    or not all(0 <= n <= spec["drafts"] for n in positions)):
                problems.append(f"{mode} MTP3")
            if mode == "default":
                dispatches = run["graphs"]["dispatches"]
                if (run["gates"]["G5-graph"] != "PASS"
                        or run["graphs"].get("source") != ("worker_dispatch" if rust else None)
                        or not all(type(dispatches[k]) is int and dispatches[k] > 0
                                   for k in ("FULL", "PIECEWISE"))):
                    problems.append("default graph dispatch")
        if len(identities) != 1 or len(services) != 2:
            problems.append("expected two launches with the same checkpoint and devices")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        problems.append(f"incomplete evidence: {exc}")
    if problems:
        return {"verdict": "FAIL", "items": {mid: "FAIL"}, "failed_checks": {mid: problems},
                "models": report.get("models", {}) if isinstance(report, dict) else {}}
    return report
