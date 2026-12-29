# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Qualify one reserved HCU architecture with the paired BF16 / FP8 KV case."""

import argparse
import json
from pathlib import Path
import subprocess

from tools import vllm_model_suite as suite

MANIFEST = suite.DEFAULT_MANIFEST.with_name("vllm_fp8_v036.json")
MODEL = "q3-fp8"
# Keep the acceptance criteria independent of the runtime's automatic mapping.
ARCHES = ("gfx928", "gfx92a", "gfx936", "gfx938", "gfx946")


def _bf16_weights(path):
    # The dense checkpoint has no expert tensors. A BF16 compute dtype alone
    # would also admit W8A8, W4A8 and FP8 checkpoints.
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    return suite.dense_bf16_weight_count(config, suite._tensor_dtypes(path))


def _verify_pair(root, arch, device, kv):
    runs = []
    for arm in ("eager", "default"):
        run = json.loads((root / arm / "result.json").read_text(encoding="utf-8"))
        command = run["command"]
        if (run["id"] != MODEL or run["architectures"] != [arch] or run["devices"] != [device]
                or run["fp8_weights"] is not False or run["runtime"]["dtype"] != "bfloat16"
                or run["requested_kv_cache_dtype"] != "fp8" or run["kv_cache_dtype"] != kv
                or run["runtime"]["kv_cache_dtype"] != kv
                or ("--enforce-eager" in command) != (arm == "eager")
                or ("--cudagraph-metrics" in command) != (arm == "default")):
            raise ValueError(f"{arm} device, precision or launch mismatch")
        runs.append(run)
    pair = suite.compare_graphs(*runs)
    graphs = suite.graph_evidence((root / "default/server.log").read_text(errors="replace"))
    if pair["verdict"] != "PASS" or graphs["verdict"] != "PASS":
        raise ValueError("incomplete eager/default parity or runtime graph evidence")
    return pair["gates"], graphs["dispatches"]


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
    kv = "fp8_e5m2" if args.arch in ("gfx928", "gfx936") else "fp8_e4m3"
    report = dict(target_arch=args.arch, device=args.device, expected_kv_cache_dtype=kv,
                  verdict="FAIL", items={MODEL: "FAIL"}, status="MISSING_EVIDENCE")
    try:
        device = str(args.device)
        observed = suite._device_arches({"HIP_VISIBLE_DEVICES": device, "CUDA_VISIBLE_DEVICES": device})
        report["observed_architectures"] = observed
        if observed != [args.arch]:
            raise ValueError(f"no evidence for {args.arch}: reserved device reports {observed}")
        cases = {case["id"]: case for case in suite.load_models(MANIFEST)}
        report["bf16_weights"] = _bf16_weights(args.model_root / cases[MODEL]["path"])
        report["status"] = "FAILED"
        if suite.main([MODEL, "--manifest", str(MANIFEST), "--model-root", str(args.model_root),
                       "--devices", device, "--out", str(paired), "--compare-graphs"]):
            raise ValueError("paired q3-fp8 run failed; see paired results")
        gates, dispatches = _verify_pair(paired / MODEL, args.arch, args.device, kv)
        report.update(verdict="PASS", status="VERIFIED", items={MODEL: "PASS"},
                      models={MODEL: gates}, dispatches=dispatches)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        report["error"] = str(exc)
    suite.write_json(args.out / "summary.json", report)
    print(json.dumps(report))
    return int(report["verdict"] != "PASS")


if __name__ == "__main__":
    suite.install_sigterm_handler()
    raise SystemExit(main())
