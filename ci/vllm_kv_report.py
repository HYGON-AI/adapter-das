# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Qualify one reserved HCU architecture with the paired BF16 / FP8 KV case."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from tools import vllm_model_suite as suite
from tools.vllm_context_limit import verify_receipt

MANIFEST = suite.DEFAULT_MANIFEST.with_name("vllm_fp8_v036.json")
MODEL = "q3-fp8"
# Keep the acceptance criteria independent of the runtime's automatic mapping.
ARCHES = {"gfx928": "fp8_e5m2", "gfx92a": "fp8_e4m3", "gfx936": "fp8_e5m2",
          "gfx938": "fp8_e4m3", "gfx946": "fp8_e4m3"}
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, subprocess.SubprocessError)


def _case():
    return {case["id"]: case for case in suite.load_models(MANIFEST)}[MODEL]


def _checkpoint(model_root, case):
    if not model_root:
        raise ValueError("missing KV model root")
    mount = Path(model_root).resolve()
    path = (mount / case["path"]).resolve()
    if not path.is_relative_to(mount) or not (path / "config.json").is_file():
        raise ValueError("KV checkpoint missing or outside model root")
    return path


def _bf16_weights(path):
    # The dense checkpoint has no expert tensors. A BF16 compute dtype alone
    # would also admit W8A8, W4A8 and FP8 checkpoints.
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    return suite.dense_bf16_weight_count(config, suite._tensor_dtypes(path))


def _verify_pair(root, arch, device, kv, case, checkpoint):
    raw_config = (checkpoint / "config.json").read_bytes()
    digest = hashlib.sha256(raw_config).hexdigest()
    model_config = json.loads(raw_config)
    depth = (model_config.get("text_config") or model_config).get("num_hidden_layers")
    if type(depth) is not int or depth <= 0:
        raise ValueError("missing or invalid checkpoint num_hidden_layers")
    runs = []
    for arm in ("eager", "default"):
        run = json.loads((root / arm / "result.json").read_text(encoding="utf-8"))
        command = run["command"]
        config = dict(case, eager=arm == "eager", verify_graphs=True, kv_cache_dtype=kv)
        port = command[command.index("--port") + 1]
        if (run["id"] != MODEL or run["architectures"] != [arch] or run["devices"] != [device]
                or type(run["devices"][0]) is not int
                or type(run["tp"]) is not int or run["tp"] != case["tp"]
                or type(run["workers"]) is not int or run["workers"] != suite.worker_count(case)
                or run["fp8_weights"] is not False or run["runtime"]["dtype"] != "bfloat16"
                or run["requested_kv_cache_dtype"] != "fp8" or run["kv_cache_dtype"] != kv
                or run["runtime"]["kv_cache_dtype"] != kv
                or run["model_path"] != str(checkpoint) or run["model_config_sha256"] != digest
                or not suite.launch_matches(config, command, checkpoint, port, run["served_model_name"])):
            raise ValueError(f"{arm} device, precision or launch mismatch")
        raw = (root / arm / "server.log").read_bytes()
        log = raw.decode(errors="replace")
        verify_receipt(run)
        suite.paired_engine_config(log, config, checkpoint, run["served_model_name"])
        if suite.auto_fit_decisions(log, run["context_length"]["served"]) != run["context_length"]["decisions"]:
            raise ValueError(f"{arm} auto-fit log mismatch")
        if suite.runtime_evidence(config, log, model_config, uniform_target_kv=True,
                                  full_attention_layers=depth) != run["runtime"]:
            raise ValueError(f"{arm} engine evidence mismatch")
        runs.append(run)
        if arm == "default":
            # Preserve service-wide counts, but bind G5 to the two original requests.
            suite.recheck_probe_window(raw, run.get("probe_graph_window"))
            graphs = suite.graph_evidence(log)
    pair = suite.compare_graphs(*runs)
    if pair["verdict"] != "PASS" or graphs["verdict"] != "PASS":
        raise ValueError("incomplete eager/default parity or runtime graph evidence")
    return pair["gates"], graphs["dispatches"]


def verify_report(root, arch, devices, model_root):
    """Replay the reserved single-device run from both arms at workflow handoff."""
    try:
        if not re.fullmatch(r"0|[1-9][0-9]*", devices):
            raise ValueError("expected one reserved device")
        device, kv = int(devices), ARCHES[arch]
        report = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        if report.get("verdict") == "FAIL" and report.get("items") == {MODEL: "FAIL"}:
            return report  # Preserve preflight and launch errors from the controller.
        if (report["target_arch"] != arch or report["observed_architectures"] != [arch]
                or type(report["device"]) is not int or report["device"] != device
                or report["expected_kv_cache_dtype"] != kv or report["status"] != "VERIFIED"
                or type(report["bf16_weights"]) is not int or report["bf16_weights"] < 1
                or report["verdict"] != "PASS" or report["items"] != {MODEL: "PASS"}):
            raise ValueError("unexpected KV target, reservation or validation status")
        case = _case()
        checkpoint = _checkpoint(model_root, case)
        if _bf16_weights(checkpoint) != report["bf16_weights"]:
            raise ValueError("BF16 weight count differs from checkpoint")
        gates, dispatches = _verify_pair(root / "paired" / MODEL, arch, device, kv, case, checkpoint)
        if (report["models"] != {MODEL: gates} or report["dispatches"] != dispatches
                or any(type(n) is not int for n in report["dispatches"].values())):
            raise ValueError("KV summary differs from paired evidence")
        return report
    except ERRORS as exc:
        return dict(target_arch=arch, verdict="FAIL", status="MISSING_EVIDENCE",
                    items={MODEL: "FAIL"}, error=str(exc))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=ARCHES, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.device < 0:
        parser.error("expected one reserved device")
    paired = args.out / "paired"
    paired.mkdir(parents=True, exist_ok=False)
    kv = ARCHES[args.arch]
    report = dict(target_arch=args.arch, device=args.device, expected_kv_cache_dtype=kv,
                  verdict="FAIL", items={MODEL: "FAIL"}, status="MISSING_EVIDENCE")
    try:
        device = str(args.device)
        observed = suite._device_arches({"HIP_VISIBLE_DEVICES": device, "CUDA_VISIBLE_DEVICES": device})
        report["observed_architectures"] = observed
        if observed != [args.arch]:
            raise ValueError(f"no evidence for {args.arch}: reserved device reports {observed}")
        case = _case()
        checkpoint = _checkpoint(args.model_root, case)
        report["bf16_weights"] = _bf16_weights(checkpoint)
        report["status"] = "FAILED"
        if suite.main([MODEL, "--manifest", str(MANIFEST), "--model-root", str(args.model_root),
                       "--devices", device, "--out", str(paired), "--compare-graphs"]):
            raise ValueError("paired q3-fp8 run failed; see paired results")
        gates, dispatches = _verify_pair(paired / MODEL, args.arch, args.device, kv, case, checkpoint)
        report.update(verdict="PASS", status="VERIFIED", items={MODEL: "PASS"},
                      models={MODEL: gates}, dispatches=dispatches)
    except ERRORS as exc:
        report["error"] = str(exc)
    suite.write_json(args.out / "summary.json", report)
    print(json.dumps(report))
    return int(report["verdict"] != "PASS")


if __name__ == "__main__":
    suite.install_sigterm_handler()
    raise SystemExit(main())
