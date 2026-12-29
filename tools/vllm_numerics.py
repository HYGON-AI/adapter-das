# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Compare fresh vLLM engines with CPU FP32 on the same token prefixes."""

import argparse
import json
import os
import sys
from pathlib import Path

from ci.vllm_numerics_report import LIMITS, MODES, POLICY_NAME, STEPS, complete, passes
from tools import checkpoint_accuracy as accuracy
from tools.checkpoint_files import fingerprint
from tools.l15_checkpoint_reference import compare
from tools.vllm_gate_process import install_sigterm_handler
from tools.vllm_numerics_worker import BACKENDS, SWITCH, engine_options
from tools.vllm_upstream_gate import ROOT, execute, write_json

MODEL = Path("qwen2.5/Qwen2.5-0.5B-Instruct")


def worker_env(mode, device):
    env = {
        **os.environ,
        "HCU_ADAPTER_HOST": "vllm",
        "VLLM_PLUGINS": "hcu_adapter",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "HIP_VISIBLE_DEVICES": device,
        "CUDA_VISIBLE_DEVICES": device,
        "HF_HUB_OFFLINE": "1",
    }
    env.pop(SWITCH, None)
    env.pop("HCU_LIGHTOP_PER_TOKEN_FP8", None)
    if mode != "default":
        env[SWITCH] = mode
        env["HCU_LIGHTOP_PER_TOKEN_FP8"] = "1"
    return env


def check_provider(record):
    probe = record.get("quant_probe", {})
    hits = probe.get("lightop_hits")
    if (
        record.get("probe_error")
        or type(hits) is not int
        or probe.get("fallbacks") != {}
        or not record.get("dispatch")
        or not isinstance(record["dispatch"], dict)
        or any(type(v) is not int or v <= 0 for v in record["dispatch"].values())
    ):
        return False
    expected = record["mode"] != "0"
    return (
        record.get("enabled") is expected
        and probe.get("bound") is expected
        and hits == int(expected)
        and (expected or probe.get("method_module") == "input_quant_fp8.py")
    )


def score(case, evidence, reference):
    ids, top = evidence["token_ids"], evidence["top20"]
    if (
        case["label"] != evidence["label"]
        or len(ids) != STEPS
        or len(top) != STEPS
        or any(type(t) is not int or t < 0 for t in ids)
    ):
        raise ValueError("generated evidence mismatches fixed case")
    # Reference logits at step t use this engine's generated tokens strictly before t.
    # Never compare distributions conditioned on another engine's divergent suffix.
    logp = reference(case["input_ids"], ids)
    # All top20 metrics are maxima over positions. Keep the earliest 1-based
    # step attaining the maximum TV without another model forward.
    steps = [
        accuracy.compare_top20(logp[i:i + 1], [row], include_tv=True)
        for i, row in enumerate(top)
    ]
    head = {key: max(s[key] for s in steps) for key in steps[0]}
    worst_step = max(range(STEPS), key=lambda i: steps[i]["max_top20_tail_tv"]) + 1
    sampled = []
    for token, row in zip(ids, top):
        scores = {idx: lp for lp, idx in row}
        if scores.get(token) != max(scores.values()):
            raise ValueError("sampled token missing or non-greedy")
        sampled.append(scores[token])
    row = compare(logp, ids, sampled)
    row.update(
        head, label=case["label"], worst_tv_step=worst_step,
        first_top1_difference=first_difference(ids, logp.argmax(-1).tolist())
    )
    return row


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def switch_error(off, current):
    """Compare logprobs on identical prefixes, including the first differing step."""
    worst = 0.0
    for step, (left, right) in enumerate(zip(off["top20"], current["top20"])):
        a = {token: lp for lp, token in left}
        b = {token: lp for lp, token in right}
        # For a missing token only an upper bound (the last returned score)
        # is known. Charge the minimum provable gap, not a penalty for ties.
        floor_a, floor_b = min(a.values()), min(b.values())
        for token in a.keys() | b.keys():
            if token not in a:
                gap = b[token] - floor_a
            elif token not in b:
                gap = a[token] - floor_b
            else:
                gap = abs(a[token] - b[token])
            worst = max(worst, gap)
        if off["token_ids"][step] != current["token_ids"][step]:
            break
    return worst


def evaluate(cases, runs, reference):
    accuracy.validate_cases(cases)
    prompts = [case for batch in cases for case in batch]
    if (
        set(runs) != set(MODES)
        or any(not r["vllm"] or not r["arch"] for r in runs.values())
        or len({(r["vllm"], r["arch"]) for r in runs.values()}) != 1
    ):
        raise ValueError("missing mode or inconsistent runtime")
    items, details, metrics = {}, {}, {}
    for mode in MODES:
        record = runs[mode]
        if record["mode"] != mode or len(record["rows"]) != len(prompts):
            raise ValueError("missing or mismatched engine evidence")
        rows = [score(case, row, reference) for case, row in zip(prompts, record["rows"])]
        for row, off, current in zip(rows, runs["0"]["rows"], record["rows"]):
            row["max_switch_logprob_error"] = switch_error(off, current)
        v1 = accuracy.verdict(rows)
        maxima = {key: max(row[key] for row in rows) for key in LIMITS}
        decision = {
            "policy": POLICY_NAME, "limits": LIMITS, "maxima": maxima, "passed": passes(maxima, LIMITS),
        }
        details[mode] = {"decision": decision, "v1": v1, "rows": rows}
        worst = max(rows, key=lambda row: row["max_top20_tail_tv"])
        items[f"fp32-{mode}"] = "PASS" if decision["passed"] else "FAIL"
        items[f"provider-{mode}"] = "PASS" if check_provider(record) else "FAIL"
        metrics[mode] = {
            "worst_tv": {"label": worst["label"], "step": worst["worst_tv_step"]},
            "matches": sum(r["reference_top1_matches"] for r in rows),
            "positions": len(rows) * STEPS,
            "jsd": maxima["max_top20_tail_jsd"],
            "maxima": {**v1["maxima"], **maxima},
            "v1": "PASS" if v1["passed"] else "FAIL",
            "hits": record.get("quant_probe", {}).get("lightop_hits"),
            "operators": len(record.get("dispatch", {})),
        }
    # Near-ties are governed by the probability policy, not exact top-1 equality.
    for mode in ("1", "default"):
        details[mode]["first_difference_vs_off"] = {
            a["label"]: first_difference(a["token_ids"], b["token_ids"])
            for a, b in zip(runs["0"]["rows"], runs[mode]["rows"])
        }
    return items, metrics, details


def cpu_reference(model):
    import torch
    from transformers import AutoModelForCausalLM

    net = AutoModelForCausalLM.from_pretrained(
        str(model),
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
    ).eval()
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in net.parameters()):
        raise RuntimeError("expected CPU FP32 weights")
    cache = {}

    @torch.inference_mode()
    def reference(prompt, tokens):
        prefix = tuple(prompt + tokens[:-1])
        if prefix not in cache:
            ids = torch.tensor([prefix], dtype=torch.long)
            logits = net(input_ids=ids, use_cache=False, logits_to_keep=STEPS).logits
            cache[prefix] = logits[0, -STEPS:].float().log_softmax(-1)
        return cache[prefix]

    return reference


def checked_config(runs, requested):
    effective = runs["0"]["effective"]
    if any(r["requested"] != requested or r["effective"] != effective for r in runs.values()):
        raise ValueError("inconsistent engine settings across switch modes")
    if effective["dtype"] != "bfloat16":
        raise ValueError("expected a BF16 model for the CPU FP32 comparison")
    backend = requested.get("attention_backend")
    if backend is not None and backend != effective["attention_backend"]:
        raise ValueError("attention backend override did not take effect")
    if "hf_overrides" in requested:
        head = requested["hf_overrides"]["head_dtype"]
        if effective["head_dtype"] != (effective["dtype"] if head == "model" else head):
            raise ValueError("head_dtype override did not take effect")
    return effective


def run(model, out, device, *, requested=None):
    import torch
    from transformers import AutoTokenizer

    from hcu_adapter.infra import hcu_env

    if (
        hcu_env.resolve("HCU_ADAPTER_HOST")[0] != "none"
        or torch.cuda.is_available()
        or any(name.startswith("hcu_adapter.bridges.") for name in sys.modules)
    ):
        raise RuntimeError("CPU reference requires a clean interpreter and hidden devices")
    if not device.isdecimal() or not out.is_dir() or any(out.iterdir()) or out.is_relative_to(model):
        raise ValueError("expected one reserved device and a fresh empty directory")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    weights = fingerprint(model)
    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") != "qwen2" or config.get("quantization_config"):
        raise ValueError("only the unquantized Qwen2.5 checkpoint is supported")
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    batches = accuracy.cases(tokenizer)
    accuracy.validate_cases(batches)
    requested = requested or {}
    write_json(out / "inputs.json", {"weights": weights, "batches": batches, "requested": requested})
    runs = {}
    for mode in MODES:
        command = [sys.executable, "-m", "tools.vllm_numerics_worker", str(model), str(out), mode]
        with (out / f"engine-{mode}.log").open("w") as log:
            rc = execute(command, ROOT, worker_env(mode, device), log, 1200)
        if rc:
            raise RuntimeError(f"engine-{mode} exited {rc}, see engine-{mode}.log")
        runs[mode] = json.loads((out / f"engine-{mode}.json").read_text())
    if fingerprint(model) != weights:
        raise ValueError("checkpoint changed before CPU reference")
    effective = checked_config(runs, requested)
    items, metrics, details = evaluate(batches, runs, cpu_reference(model))
    if fingerprint(model) != weights:
        raise ValueError("checkpoint changed during CPU reference")
    write_json(out / "comparison.json", details)
    passed = all(v == "PASS" for v in items.values())
    return {
        "suite": "vllm-numerics",
        "diagnostic": bool(requested),
        "requested": requested,
        "effective": effective,
        "policy": POLICY_NAME,
        "items": items,
        "metrics": metrics,
        "verdict": "PASS" if passed else "FAIL",
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, default=Path("/public/opendas/DL_DATA/llm-models"))
    parser.add_argument("--device", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--attention-backend", choices=BACKENDS, default=argparse.SUPPRESS)
    parser.add_argument("--hf-overrides", type=json.loads, default=argparse.SUPPRESS,
                        help='JSON with only "head_dtype" set to "float32" or "model"')
    args = parser.parse_args(argv)
    args.requested = {k: vars(args)[k] for k in ("attention_backend", "hf_overrides") if k in vars(args)}
    try:
        engine_options(args.requested)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main():
    args = parse_args()
    out = args.out.resolve()
    summary = run((args.model_root / MODEL).resolve(), out, args.device, requested=args.requested)
    if not complete(summary, requested=args.requested):
        raise ValueError("incomplete numeric evidence")
    write_json(out / "summary.json", summary)
    print(summary)
    return int(summary["verdict"] != "PASS")


if __name__ == "__main__":
    install_sigterm_handler()
    raise SystemExit(main())
