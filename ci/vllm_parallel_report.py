# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Shared evidence contract for the two-device vLLM workflow and notification."""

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
