# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""One fresh, single-process vLLM Engine per master-switch setting."""

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

from ci.vllm_numerics_report import MODES, STEPS
from tools.checkpoint_accuracy import validate_cases
from tools.checkpoint_files import fingerprint
from tools.vllm_upstream_gate import write_json

SWITCH = "VLLM_HCU_USE_CUSTOM_OPS"
BACKENDS = ("FLASH_ATTN", "TRITON_ATTN")


def engine_options(requested):
    """Only allow the two diagnostic controls in the shared input manifest."""
    options = {}
    if set(requested) - {"attention_backend", "hf_overrides"}:
        raise ValueError("unexpected diagnostic option")
    if "attention_backend" in requested:
        backend = requested["attention_backend"]
        if backend not in BACKENDS:
            raise ValueError("unsupported attention backend")
        options["attention_config"] = {"backend": backend}
    if "hf_overrides" in requested:
        overrides = requested["hf_overrides"]
        if overrides not in ({"head_dtype": "float32"}, {"head_dtype": "model"}):
            raise ValueError("expected hf_overrides with only head_dtype=float32 or model")
        options["hf_overrides"] = dict(overrides)
    return options


def probe_head(model):
    """Measure the projection after generation, outside the dispatch trace."""
    import torch

    weight = model.lm_head.weight
    with torch.inference_mode():
        logits = model.compute_logits(weight.new_zeros((1, weight.shape[1])))
    return str(logits.dtype).removeprefix("torch.")


def effective_config(config, head_dtypes):
    # Auto-selection can leave attention_config.backend unset. Read the loaded
    # Qwen2 layers in this single-process engine, not the requested enum.
    layers = config.compilation_config.static_forward_context.values()
    backends = {layer.get_attn_backend().get_name() for layer in layers
                if hasattr(layer, "get_attn_backend")}
    if len(backends) != 1:
        raise ValueError(f"expected a single active attention backend, got {backends}")
    model = config.model_config
    if head_dtypes != [str(model.head_dtype).removeprefix("torch.")]:
        raise ValueError(f"measured logits dtype differs from head_dtype: {head_dtypes}")
    return {
        "attention_backend": backends.pop(),
        "dtype": str(model.dtype).removeprefix("torch."),
        "head_dtype": head_dtypes[0],
    }


def extract(request, case):
    if (
        not request.finished
        or list(request.prompt_token_ids) != case["input_ids"]
        or len(request.outputs) != 1
    ):
        raise ValueError("incomplete or mismatched request")
    output = request.outputs[0]
    ids = list(output.token_ids)
    if (
        output.finish_reason != "length"
        or len(ids) != STEPS
        or not output.logprobs
        or len(output.logprobs) != STEPS
    ):
        raise ValueError("missing generated positions")
    rows = []
    for token, scores in zip(ids, output.logprobs):
        if len(scores) != 20 or token not in scores:
            raise ValueError("missing top20 or sampled token")
        row = sorted(((entry.logprob, idx) for idx, entry in scores.items()), reverse=True)
        if any(not math.isfinite(lp) or lp > 0 for lp, _ in row) or scores[token].logprob != row[0][0]:
            raise ValueError("invalid greedy probability evidence")
        rows.append(row)
    return {"label": case["label"], "token_ids": ids, "top20": rows}


def _probe_input(device):
    import torch

    # Distinct shapes survive per-row normalization, exposing swapped FP8 rows.
    ramp = torch.linspace(-1, 1, 1024, device=device, dtype=torch.float32)
    middle = ramp.sign() * (0.25 + 0.75 * ramp.abs())
    return torch.stack((0.5 * ramp, middle, -2 * ramp.roll(257))).bfloat16()


def _check_quantization(x, q, scale, fp8):
    import torch

    if q.shape != x.shape or scale.shape != (x.shape[0], 1):
        raise ValueError("invalid per-token FP8 shape")
    if q.dtype != fp8._FP8_DTYPE:
        raise ValueError(f"expected {fp8._FP8_DTYPE}, got {q.dtype}")
    # Reconstruction alone cannot distinguish a broadcast per-tensor scale.
    amax = x.float().abs().amax(dim=-1, keepdim=True)
    expected = (amax / fp8._FP8_MAX).clamp_min(fp8._FP8_MIN_SCALING_FACTOR)
    torch.testing.assert_close(scale, expected, atol=0, rtol=1e-5)
    torch.testing.assert_close(q.float() * scale.float(), x.float(), atol=0.002, rtol=0.07)


def quant_probe():
    """Exercise the real bridge separately from BF16 model traffic."""
    from vllm.model_executor.layers.quantization import input_quant_fp8 as fp8

    from hcu_adapter.bridges import vllm_input_quant_lightop as bridge

    quant = fp8.QuantFP8(static=False, group_shape=fp8.GroupShape.PER_TOKEN, compile_native=False)
    x = _probe_input("cuda")
    before = Counter(bridge._COUNTS)
    q, scale = quant.forward_cuda(x.clone())
    _check_quantization(x, q, scale, fp8)
    delta = Counter(bridge._COUNTS) - before
    return {
        "lightop_hits": delta.pop("hit", 0),
        "fallbacks": dict(delta),
        "dtype": str(q.dtype),
        "bound": getattr(quant.forward_cuda, "_hcu_token_fp8_backend", None) == "lightop",
        "method_module": quant.forward_cuda.__code__.co_filename.split("/")[-1],
    }


def run(model, out, mode):
    import torch
    import vllm
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform

    from hcu_adapter.infra import hcu_env

    if (
        not torch.version.hip
        or torch.cuda.device_count() != 1
        or os.environ.get(SWITCH, "default") != mode
        or type(current_platform).__name__ != "HcuPlatform"
    ):
        raise RuntimeError("expected a single reserved HCU and the requested vLLM Adapter runtime")
    data = json.loads((out / "inputs.json").read_text())
    validate_cases(data["batches"])
    requested = data.get("requested", {})
    if fingerprint(model) != data["weights"]:
        raise ValueError("checkpoint changed before generation")
    engine = vllm.LLM(
        model=str(model),
        dtype="bfloat16",
        load_format="safetensors",
        enforce_eager=True,
        enable_prefix_caching=True,
        max_model_len=4096,
        max_num_seqs=2,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.35,
        generation_config="vllm",
        seed=395,
        **engine_options(requested),
    )
    params = vllm.SamplingParams(
        temperature=0, max_tokens=STEPS, ignore_eos=True, detokenize=False, logprobs=20
    )
    rows = []
    # Profile only real generation. Operator names are dispatch evidence, not kernel timings.
    with torch.autograd.profiler.profile(use_kineto=False) as trace:
        for batch in data["batches"]:
            requests = engine.generate(
                [{"prompt_token_ids": c["input_ids"]} for c in batch], params, use_tqdm=False
            )
            if len(requests) != len(batch):
                raise ValueError("missing batch results")
            rows.extend(extract(r, c) for r, c in zip(requests, batch))
    ops = {
        event.key: event.count
        for event in trace.key_averages()
        if "::" in event.key
        and any(
            term in event.key.lower()
            for term in (
                "rms_norm",
                "rmsnorm",
                "rotary",
                "silu",
                "attention",
                "quant_fp8",
                "linear",
                "::mm",
                "addmm",
            )
        )
    }
    result = {
        "mode": mode,
        "requested": requested,
        "effective": effective_config(engine.llm_engine.vllm_config, engine.apply_model(probe_head)),
        "enabled": hcu_env.vllm_custom_ops_allowed(),
        "rows": rows,
        "vllm": vllm.__version__,
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "dispatch": ops,
    }
    try:
        with set_current_vllm_config(engine.llm_engine.vllm_config):
            result["quant_probe"] = quant_probe()
    except (ImportError, RuntimeError, AssertionError, AttributeError, ValueError, TypeError) as exc:
        # Keep model evidence when the independent operator test fails.
        result["probe_error"] = str(exc)
    if fingerprint(model) != data["weights"]:
        raise ValueError("checkpoint changed during generation")
    write_json(out / f"engine-{mode}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=MODES)
    args = parser.parse_args()
    run(args.model, args.out, args.mode)
