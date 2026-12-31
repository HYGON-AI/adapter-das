# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Validate the two-device L2 and manual four-device MTP reports."""

import hashlib
import json
from pathlib import Path
import re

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


def _tp_evidence(root, case, report, model_root, reservation, depth):
    """Bind the launch and log to the mounted manifest checkpoint and preflight mask."""
    from tools.hcu_ci_preflight import _ids
    from tools.vllm_model_suite import launch_matches
    from tools.vllm_parallel_profile import tp_process_group

    mid, tp = case["id"], case["tp"]
    ep = case.get("enable_expert_parallel", False)
    run = json.loads((root / mid / "result.json").read_text(encoding="utf-8"))
    # run_case uses the first TP devices. The remaining rank is for the PP3 relay.
    reserved = list(map(int, _ids(reservation or "")))
    if len(reserved) != depth or len(reserved) < tp:
        raise ValueError("inconsistent TP/EP reservation")
    expected = reserved[:tp]
    if (run["id"] != mid or run["verdict"] != "PASS" or run["gates"] != report["models"][mid]
            or run["tp"] != tp or run["workers"] != tp or run["enable_expert_parallel"] is not ep
            or any(ids != expected or any(type(d) is not int for d in ids)
                   for ids in (run["devices"], report["placements"][mid]["devices"]))):
        raise ValueError("inconsistent TP/EP result or device placement")
    if not model_root:
        raise ValueError("missing TP/EP model root")
    mount = Path(model_root).resolve()
    checkpoint = (mount / case["path"]).resolve()
    path = str(checkpoint)
    config_file = checkpoint / "config.json"
    if (not checkpoint.is_relative_to(mount) or run["model_path"] != path
            or not config_file.is_file()
            or run["model_config_sha256"] != hashlib.sha256(config_file.read_bytes()).hexdigest()):
        raise ValueError("inconsistent TP/EP checkpoint")
    alias, command = run["served_model_name"], run["command"]
    if (not isinstance(command, list) or "--port" not in command
            or not re.fullmatch(r"ci-" + re.escape(mid) + r"-[0-9a-f]{32}", alias)
            or not launch_matches(case, command, path, command[command.index("--port") + 1], alias)):
        raise ValueError("inconsistent TP/EP launch")
    log = (root / mid / "server.log").read_text(encoding="utf-8", errors="replace")
    config, groups = tp_process_group(log, tp, ep=ep)
    launchers = set(re.findall(r"\(APIServer(?:_\d+)? pid=([1-9]\d*)\)", log))
    if (type(run["pid"]) is not int or launchers != {str(run["pid"])}
            or run["pid"] in (groups["engine_pid"], *groups["worker_pids"].values())):
        raise ValueError("missing or conflicting TP/EP launcher PID")
    if (not config.startswith(f"model={path!r}, ")
            or re.findall(r", served_model_name=([^,]+)", config) != [alias]
            or re.findall(r", tensor_parallel_size=(\d+), pipeline_parallel_size=(\d+), "
                          r"data_parallel_size=(\d+), decode_context_parallel_size=(\d+),", config)
            != [(str(tp), "1", "1", "1")]):
        raise ValueError("TP/EP engine does not match the served model and layout")
    return dict(groups, launcher_pid=run["pid"])


def validate_pair(report, root, depth=2, *, model_root, devices):
    """Require token IDs from this attempt alongside real TP and EP model checks."""
    report = validate(report)
    report["process_groups"] = {}
    for case in json.loads(MANIFEST.read_text(encoding="utf-8"))["models"]:
        mid = case["id"]
        if report["items"][mid] != "PASS":
            continue
        try:
            report["process_groups"][mid] = _tp_evidence(root, case, report, model_root, devices, depth)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            report["items"][mid] = report["verdict"] = "FAIL"
            report.setdefault("failed_checks", {})[mid] = [f"TP/EP: {exc}"]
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
    # launch_matches checks the full command against the manifest frontend.
    if run["tool_probe"] != config:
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
    from tools import vllm_model_suite as models
    from tools.vllm_mooncake_probe import check_mtp_receipt
    from tools.vllm_runtime_versions import check_versions

    variant = suite.removeprefix("vllm-pp-mtp-")
    precision = variant.removesuffix("-rust")
    rust = variant.endswith("-rust")
    mid = f"q36-{variant}-pp2-tp2-ep-mtp3"
    checks = (*GATES, "MTP", "G5-graph", "tools", "probe-logprobs")
    problems = []
    try:
        packages = report.get("packages")
        check_versions(packages, require_plugin=False)
        version = packages["vllm"]
        manifest = json.loads(MANIFEST.with_name("vllm_pp_mtp_v036.json").read_text(encoding="utf-8"))
        case = {item["id"]: item for item in manifest["models"]}[mid]
        settings = {**manifest["defaults"], **case}
        config = settings["tool_probe"]
        if settings["expected_weight_format"] != precision or settings.get("rust", False) is not rust:
            problems.append("manifest variant")
        if ({"compilation_config", "hf_overrides", "performance_mode", "kernel_config"} & report.keys()
                or report.get("probe_logprobs") is not True
                or report["verdict"] != "PASS" or report["items"] != {mid: "PASS"}
                or report["models"] != {mid: dict.fromkeys(checks, "PASS")}):
            problems.append("paired gates")
        identities, services = set(), set()
        runs = []
        for mode in ("eager", "default"):
            run = json.loads((root / mid / mode / "result.json").read_text(encoding="utf-8"))
            runs.append(run)
            command = run["command"]
            devices = tuple(run["devices"])
            loading = run.get("startup", {}).get("requested", "default")
            identity = (run["model_path"], run["model_config_sha256"], devices, loading)
            identities.add(identity)
            alias = run["served_model_name"]
            services.add(alias)
            eager = mode == "eager"
            arm = dict(settings, eager=eager, verify_graphs=True, weight_loading=loading)
            if not isinstance(command, list) or "--port" not in command:
                raise ValueError("missing vLLM command or port")
            port = command[command.index("--port") + 1]
            if not isinstance(port, str) or not re.fullmatch(r"[1-9][0-9]{0,4}", port) or int(port) > 65535:
                raise ValueError("invalid vLLM server port")
            if (len(devices) != 4 or len(set(devices)) != 4 or not all(identity)
                    or not all(type(device) is int and device >= 0 for device in devices)
                    or Path(run["model_path"]).name != settings["path"]
                    or not re.fullmatch(r"ci-" + re.escape(mid) + r"-[0-9a-f]{32}", alias)
                    or not models.launch_matches(arm, command, run["model_path"], port, alias)):
                problems.append(f"{mode} launch evidence")
            raw = (root / mid / mode / "server.log").read_bytes()
            log = raw.decode(errors="replace")
            engines = [line for line in log.splitlines() if "Initializing a V1 LLM engine" in line]
            required = (f"Initializing a V1 LLM engine (v{version}) with config: model={run['model_path']!r},",
                        f"served_model_name={alias},",
                        "tensor_parallel_size=2,", "pipeline_parallel_size=2,", "data_parallel_size=1,",
                        "decode_context_parallel_size=1,", f"enforce_eager={eager},",
                        "SpeculativeConfig(method='mtp'", "num_spec_tokens=3)")
            if (len(engines) != 1 or not all(field in engines[0] for field in required)
                    or models.runtime_evidence(arm, log, {}) != run["runtime"]):
                problems.append(f"{mode} engine evidence")
            inputs = models._probe_inputs(run)
            if inputs is None or run["gates"].get("probe-logprobs") != "PASS":
                raise ValueError(f"{mode} missing or inconsistent probe receipts")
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
            check_mtp_receipt(spec, 3)
            if spec["pp_ranks"] != [0, 1]:
                problems.append(f"{mode} MTP3")
            if mode == "default":
                models.recheck_probe_dispatches(raw, run, inputs, output_rank=models.graph_output_rank(settings))
                dispatches = run["graphs"]["dispatches"]
                if (run["gates"]["G5-graph"] != "PASS"
                        or run["graphs"].get("source") != ("worker_dispatch" if rust else None)
                        or not all(type(dispatches[k]) is int and dispatches[k] > 0
                                   for k in ("FULL", "PIECEWISE"))):
                    problems.append("default graph dispatch")
        if models.compare_graphs(*runs)["verdict"] != "PASS":
            problems.append("eager/default probe mismatch or incomplete graph window")
        if len(identities) != 1 or len(services) != 2:
            problems.append("expected two launches with the same checkpoint and devices")
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OSError) as exc:
        problems.append(f"incomplete evidence: {exc}")
    if problems:
        return {"verdict": "FAIL", "items": {mid: "FAIL"}, "failed_checks": {mid: problems},
                "models": report.get("models", {}) if isinstance(report, dict) else {}}
    return report
