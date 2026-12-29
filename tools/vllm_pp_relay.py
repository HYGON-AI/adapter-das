# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise synchronous PP token feedback without a model download."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

VOCAB = 128
STRIDE = 7
STEPS = 8
BATCHES = ((5,), (1, 67, 12, 80))


def expected(length):
    return [(length + STRIDE * i) % VOCAB for i in range(1, STEPS + 1)]


def check(rows):
    target = [[expected(length) for length in batch] for batch in BATCHES]
    if rows != target or any(type(token) is not int for batch in rows for row in batch for token in row):
        raise ValueError(f"PP token mismatch: expected {target}, received {rows}")


def checkpoint(path, pp):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(vocab_size=VOCAB, hidden_size=VOCAB, intermediate_size=256,
                         num_hidden_layers=pp * 2, num_attention_heads=2,
                         num_key_value_heads=2, max_position_embeddings=128,
                         tie_word_embeddings=False)
    model = LlamaForCausalLM(config).to(dtype=torch.bfloat16)
    # Zero attention and MLP leave the residual unchanged. The output
    # projection maps each one-hot input to exactly one possible successor.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        basis = torch.eye(VOCAB)
        model.model.embed_tokens.weight.copy_(basis)
        model.model.norm.weight.fill_(1)
        model.lm_head.weight.copy_(basis.roll(STRIDE, dims=0))
    model.save_pretrained(path)


def run(pp, path):
    from vllm import LLM, SamplingParams

    checkpoint(path, pp)
    engine = LLM(model=path, skip_tokenizer_init=True, pipeline_parallel_size=pp,
                 async_scheduling=False, enforce_eager=True, dtype="bfloat16",
                 max_model_len=128, max_num_seqs=4, max_num_batched_tokens=64,
                 enable_chunked_prefill=True, kv_cache_memory_bytes=64 << 20)
    try:
        params = SamplingParams(temperature=0, max_tokens=STEPS, ignore_eos=True, detokenize=False)
        rows = []
        for batch in BATCHES:
            prompts = [{"prompt_token_ids": list(range(1, length + 1))} for length in batch]
            results = engine.generate(prompts, params, use_tqdm=False)
            rows.append([list(result.outputs[0].token_ids) for result in results])
        check(rows)
        return rows
    finally:
        # Close the child processes before Python waits for them at exit.
        engine.llm_engine.engine_core.shutdown(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pp", type=int, choices=(2, 3, 4, 8), default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as path:
        rows = run(args.pp, path)
    with args.out.open("x", encoding="utf-8") as report:
        json.dump({"pp": args.pp, "tokens": rows}, report)


if __name__ == "__main__":
    main()
