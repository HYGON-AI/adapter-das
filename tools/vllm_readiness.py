# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Single-device, offline vLLM Engine smoke. Run each family/mode in a fresh process."""

import argparse
import cProfile
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

from tools.vllm_upstream_gate import write_json

FAMILIES = ("dense", "moe", "mla", "gdn", "hybrid")


def config(family):
    """Small native HF configs. No model checkout, tokenizer or remote code."""
    if family not in FAMILIES:
        raise ValueError(family)
    base = dict(hidden_size=1024, intermediate_size=2048, num_hidden_layers=2,
                num_attention_heads=8, num_key_value_heads=2, head_dim=128,
                vocab_size=4096, max_position_embeddings=2048,
                bos_token_id=1, eos_token_id=2, torch_dtype="bfloat16")
    if family == "dense":
        return dict(base, architectures=["Qwen3ForCausalLM"], model_type="qwen3")
    if family == "mla":
        base.pop("head_dim")
        return dict(base, architectures=["DeepseekV3ForCausalLM"], model_type="deepseek_v3",
                    num_key_value_heads=8, kv_lora_rank=512, q_lora_rank=512,
                    qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
                    first_k_dense_replace=2, n_routed_experts=8, n_shared_experts=1,
                    num_experts_per_tok=2, n_group=1, topk_group=1)
    base.update(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=512)
    if family == "moe":
        return dict(base, architectures=["Qwen3MoeForCausalLM"], model_type="qwen3_moe")
    return dict(base, architectures=["Qwen3NextForCausalLM"], model_type="qwen3_next",
                linear_key_head_dim=128, linear_value_head_dim=128,
                linear_num_key_heads=4, linear_num_value_heads=8, linear_conv_kernel_dim=4,
                shared_expert_intermediate_size=512, full_attention_interval=2,
                num_hidden_layers=1 if family == "gdn" else 2)


# Reuse both batch sizes after changing contents and exchanging the two slots.
WAVES = (((4, 5, 6),), ((9, 8, 7, 6), (11,) * 33),
         ((12, 13, 14),), ((11,) * 33, (9, 8, 7, 6)), ((4, 5, 6),))


def check_replay(tokens, replays, graph, vocab):
    if (not isinstance(tokens, list) or len(tokens) != sum(map(len, WAVES))
            or any(not isinstance(row, list) or len(row) != 4 or any(
                type(t) is not int or not 0 <= t < vocab for t in row) for row in tokens)
            or not isinstance(replays, list) or len(replays) != len(WAVES)
            or any(type(n) is not int or n < 0 or (n > 0) != graph for n in replays)):
        return False
    # A -> B -> A must recover A, and swapping the slots must swap the outputs.
    return (tokens[0] == tokens[6] and tokens[0] != tokens[3]
            and tokens[1] == tokens[5] and tokens[2] == tokens[4] and tokens[1] != tokens[2])


def probe(family, mode, model):
    import torch
    import vllm
    from vllm.compilation.counter import compilation_counter

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("requires one reserved HCU")
    cfg = config(family)
    (model / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    graph = mode == "graph"
    before = compilation_counter.num_cudagraph_captured
    engine = vllm.LLM(
        model=str(model), load_format="dummy", skip_tokenizer_init=True,
        dtype="bfloat16", seed=390, max_model_len=512, max_num_seqs=2,
        max_num_batched_tokens=512, gpu_memory_utilization=0.15,
        enforce_eager=not graph, enable_prefix_caching=False,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY" if graph else "NONE",
                            "cudagraph_capture_sizes": [1, 2] if graph else []},
    )
    captures = compilation_counter.num_cudagraph_captured - before
    if graph != (captures > 0):
        raise RuntimeError(f"{mode} captured {captures} graphs")
    params = vllm.SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, detokenize=False)
    outputs, replays = [], []
    calls = Counter()
    for prompts in WAVES:
        # Count actual Python replay calls only during generation, excluding capture.
        with cProfile.Profile(builtins=False, subcalls=False) as profile:
            results = engine.generate([{"prompt_token_ids": list(ids)} for ids in prompts],
                                      params, use_tqdm=False)
        stats = profile.getstats()
        replays.append(sum(s.callcount for s in stats if s.code is torch.cuda.CUDAGraph.replay.__code__))
        # Report Python entry points only. Graph kernels do not re-enter Python.
        for stat in stats:
            code = stat.code
            if isinstance(code, str):
                continue
            path = Path(code.co_filename)
            if path.name == "_custom_ops.py" and path.parent.name == "vllm":
                calls[f"vllm._custom_ops.{code.co_name}"] += stat.callcount
            elif path.parent.name == "bridges" and path.stem.startswith("vllm_"):
                calls[f"{path.stem}.{code.co_name}"] += stat.callcount
        tokens = [list(result.outputs[0].token_ids) for result in results]
        if len(tokens) != len(prompts) or any(
                len(row) != 4 or any(not 0 <= t < cfg["vocab_size"] for t in row)
                for row in tokens):
            raise RuntimeError("missing or malformed generated tokens")
        outputs.extend(tokens)
    if not check_replay(outputs, replays, graph, cfg["vocab_size"]):
        raise RuntimeError(f"invalid replay or state isolation: {replays}, {outputs}")
    return dict(vllm=vllm.__version__, captures=captures, token_ids=outputs, replays=replays,
                python_calls=dict(calls), config=cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("mode", choices=["eager", "graph"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_PLUGINS="hcu_adapter",
                      HF_HUB_OFFLINE="1")
    result = dict(family=args.family, mode=args.mode, verdict="FAIL")
    try:
        with tempfile.TemporaryDirectory() as root:
            result.update(probe(args.family, args.mode, Path(root)))
        result["verdict"] = "PASS"
    finally:
        write_json(args.out, result)


if __name__ == "__main__":
    main()
