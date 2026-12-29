# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Validate compact evidence before rendering a nightly accuracy card."""

import math

from tools.checkpoint_accuracy import POLICY

MODES = ("0", "1", "default")
STEPS = 4
POSITIONS = 6 * STEPS

# vLLM observation only. Keep the original checkpoint verdict alongside it.
POLICY_NAME = "vllm-bf16-cpu-fp32-top20-tv-v2"
LIMITS = {key: value for key, value in POLICY.items() if key != "max_top20_logprob_error"}
LIMITS.update(max_top20_tail_tv=0.02, max_switch_logprob_error=POLICY["max_top20_logprob_error"])


def passes(maxima, limits):
    return all(maxima[key] <= limit for key, limit in limits.items())


def _matches_run(report, requested):
    # Historical artifacts predate overrides. They can only prove a default run.
    if not {"requested", "diagnostic", "effective"}.intersection(report):
        return requested == {}
    effective = report.get("effective")
    if (
        not isinstance(requested, dict)
        or requested.keys() - {"attention_backend", "hf_overrides"}
        or report.get("requested") != requested
        or report.get("diagnostic") is not bool(requested)
        or not isinstance(effective, dict)
        or effective.get("dtype") != "bfloat16"
    ):
        return False
    backend = effective.get("attention_backend")
    if not isinstance(backend, str) or not backend:
        return False
    if "attention_backend" in requested and (
        backend not in ("FLASH_ATTN", "TRITON_ATTN") or backend != requested["attention_backend"]
    ):
        return False
    head = requested.get("hf_overrides", {"head_dtype": "model"})
    if head not in ({"head_dtype": "model"}, {"head_dtype": "float32"}):
        return False
    expected = "bfloat16" if head["head_dtype"] == "model" else "float32"
    return effective.get("head_dtype") == expected


def complete(report, *, requested=None):
    """CI expects the default run. Only the diagnostic CLI opts into overrides."""
    if not isinstance(report, dict) or report.get("policy") != POLICY_NAME:
        return False
    if not _matches_run(report, {} if requested is None else requested):
        return False
    items, metrics = report.get("items"), report.get("metrics")
    expected = {f"{key}-{mode}" for mode in MODES for key in ("fp32", "provider")}
    if (
        not isinstance(items, dict)
        or set(items) != expected
        or any(v not in ("PASS", "FAIL") for v in items.values())
        or not isinstance(metrics, dict)
        or set(metrics) != set(MODES)
    ):
        return False
    if requested and report.get("verdict") != ("FAIL" if "FAIL" in items.values() else "PASS"):
        return False
    for mode in MODES:
        row = metrics[mode]
        if not isinstance(row, dict):
            return False
        if (
            row.get("positions") != POSITIONS
            or type(row.get("matches")) is not int
            or not 0 <= row["matches"] <= POSITIONS
            or type(row.get("operators")) is not int
            or row["operators"] < 0
            or type(row.get("jsd")) not in (int, float)
            or not math.isfinite(row["jsd"])
            or not 0 <= row["jsd"] <= 1
        ):
            return False
        maxima = row.get("maxima")
        if (
            not isinstance(maxima, dict)
            or maxima.keys() != POLICY.keys() | LIMITS.keys()
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in maxima.values())
            or maxima["max_top20_tail_jsd"] != row["jsd"]
            or maxima["max_top20_tail_tv"] > 1
            or (mode == "0" and maxima["max_switch_logprob_error"] != 0)
            or row.get("v1") != ("PASS" if passes(maxima, POLICY) else "FAIL")
            or (items[f"fp32-{mode}"] == "PASS" and not passes(maxima, LIMITS))
        ):
            return False
        hits = row.get("hits")
        if hits is not None and (type(hits) is not int or hits < 0):
            return False
        if items[f"provider-{mode}"] == "PASS" and (hits != int(mode != "0") or not row["operators"]):
            return False
    return True


def lines(report):
    # Permit rendering diagnostic evidence without admitting it as default CI.
    requested = report.get("requested") if isinstance(report, dict) else None
    if not complete(report, requested=requested):
        return ["**vLLM 精度与算子** 缺少完整的三组证据"]
    rows = []
    if requested:
        actual = report["effective"]
        rows.append(
            f"**vLLM 独立诊断 {report['verdict']}** · {actual['attention_backend']} · "
            f"head_dtype={actual['head_dtype']} · 不计入默认 CI"
        )
    for mode, label in zip(MODES, ("关闭", "开启", "默认")):
        m = report["metrics"][mode]
        hits = m["hits"] if m.get("hits") is not None else "无结果"
        rows.append(
            f"总控{label} · FP32 Top1 {m['matches']}/{POSITIONS} · 最大 JSD {m['jsd']:.3g} · "
            f"V2 TV {m['maxima']['max_top20_tail_tv']:.4g} · "
            f"开关 Δlogp {m['maxima']['max_switch_logprob_error']:.4g} · "
            f"V1 {m['v1']} (Top20 Δlogp {m['maxima']['max_top20_logprob_error']:.4g}) · "
            f"模型算子 {m['operators']} 类 · 独立 FP8 探针命中 {hits}"
        )
    return rows
