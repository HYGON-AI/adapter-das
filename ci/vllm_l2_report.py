# SPDX-License-Identifier: Apache-2.0
"""Match an L2 summary to the requested cases, frontend and reserved devices."""

from tools.vllm_model_suite import DEFAULT_MANIFEST, GATES, load_models, worker_count
from tools.vllm_runtime_versions import check_versions


def _required_gates(case):
    required = set(GATES)
    if case.get("max_model_len") == -1:
        required.add("context-limit")
    for option, gate in (("mtp", "MTP"), ("tool_probe", "tools"), ("aiter_experts", "aiter-experts"),
                         ("verify_prefix_cache", "prefix-cache"), ("verify_sampling", "sampling")):
        if case.get(option):
            required.add(gate)
    if case.get("enable_mamba_shared_prefix_checkpoint"):
        required.add("prefix-extension")
        if "prefix_match_unit" in case:
            required.update(("prefix-boundaries", "prefix-suffixes"))
    return required


def _matches_placement(case, arm, reserved):
    if (not isinstance(arm, dict) or arm.get("devices") != reserved
            or any(type(device) is not int for device in arm["devices"])):
        return False
    spec = case.get("aiter_experts")
    if spec is None:
        return True
    if (type(arm.get("tp")) is not int or arm["tp"] != case["tp"]
            or arm.get("enable_expert_parallel") is not False):
        return False
    if spec["target"] == "CTChannelFp8Experts":
        return arm.get("fp8_weights") is True and arm.get("architectures") == ["gfx938"] * len(reserved)
    return True


def check_summary(report, request, devices, *, pair="graphs"):
    """Require the selected mode even if a stale report claims success."""
    manifest = DEFAULT_MANIFEST
    selected = request.split()
    reserved = [0]
    if devices:
        manifest = DEFAULT_MANIFEST.with_name("vllm_qwen_mtp_v036.json")
        model, separator, mode = request.strip().partition(":")
        if separator and mode not in ("graphs", "rust", "frontends"):
            return False
        selected = [model]
        # The manual plan reserves the first TP2 or TP4 devices before preflight.
        if devices not in ("0,1", "0,1,2,3"):
            return False
        reserved = list(range(len(devices.split(","))))
        pair = "frontends" if mode == "frontends" else "graphs"
        if pair == "graphs" and report.get("graph_frontend") != ("rust" if mode == "rust" else "python"):
            return False
    if (not selected or len(set(selected)) != len(selected) or report.get("verdict") != "PASS"
            or report.get("items") != dict.fromkeys(selected, "PASS")
            or set(report.get("models", {})) != set(selected)
            or set(report.get("placements", {})) != set(selected)):
        return False
    cases = {case["id"]: case for case in load_models(manifest)}
    try:
        require_plugin = any("aiter_experts" in cases[mid] for mid in selected)
        check_versions(report.get("packages"), require_plugin=require_plugin)
    except (OSError, KeyError, TypeError, ValueError):
        return False
    for mid in selected:
        if (mid not in cases or worker_count(cases[mid]) != len(reserved)
                or (devices and cases[mid].get("manual_l2") is not True)):
            return False
        required = _required_gates(cases[mid])
        placement = report["placements"][mid]
        if pair == "graphs":
            arms = {"eager", "default"}
            if report.get("probe_logprobs") is not True:
                return False
            required.update(("G5-graph", "probe-logprobs"))
        elif pair == "frontends":
            arms = {"python", "rust"}
        elif pair == "single":
            arms = {"single"}
            placement = {"single": placement}
        else:
            return False
        gates = report["models"][mid]
        if (not required.issubset(gates) or any(v != "PASS" for v in gates.values())
                or set(placement) != arms
                or any(not _matches_placement(cases[mid], arm, reserved) for arm in placement.values())):
            return False
    return True
