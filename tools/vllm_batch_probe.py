# SPDX-License-Identifier: Apache-2.0
"""Opt-in local FA batch-invariance check within a single execution mode."""

import argparse
import json
import math
import os
import struct
import sys
from functools import wraps
from pathlib import Path

from tools.vllm_model_suite import _device_arches, check_placement, resolve_fp8_kv

PROMPTS = ("1 + 2 =", "4 + 5 =", "Which number is larger, 37 or 38? Please answer with a single number.",
           "Here is a very short example. " * 16)
GROUPS = ((0,), (1,), (0, 1, 2), (3, 1, 2, 0), (1,), (0,))
STEPS = 8


class BatchObserver:
    """Read executed scheduler batches on every rank, without importing FA early."""

    def init_worker_extension(self):
        self._probe_batches = []
        execute = self.execute_model

        @wraps(execute)
        def record(scheduler_output):
            runner = self.model_runner
            previous = getattr(runner.execute_model_state, "cudagraph_stats", None)
            sizes = list(scheduler_output.num_scheduled_tokens.values())
            result = execute(scheduler_output)
            stat = getattr(runner.execute_model_state, "cudagraph_stats", None)
            if sizes:
                mode = str(stat.runtime_mode) if stat is not None and stat is not previous else None
                self._probe_batches.append((sizes, mode))
            return result

        self.execute_model = record

    def take_batch_window(self):
        from vllm import envs

        interface = sys.modules.get("flash_attn.flash_attn_interface")
        batches, self._probe_batches = self._probe_batches, []
        return dict(batches=batches, invariant=envs.VLLM_BATCH_INVARIANT,
                    fa=getattr(interface, "FA_BATCH_INVARIANCE_ENABLE", None))


def signature(output):
    tokens, scores = output["tokens"], output["scores"]
    if not output["input"] or len(tokens) != STEPS or len(scores) != STEPS:
        raise ValueError("missing input or truncated generation")
    rows = []
    for token, top in zip(tokens, scores):
        if len(top) != 5 or token not in top or not all(map(math.isfinite, top.values())):
            raise ValueError("invalid top-5 or missing chosen token")
        rows.append({k: struct.pack("!d", v) for k, v in top.items()})
    return output["input"], tokens, rows


def validate(rows, tp, eager):
    """Require actual co-scheduling, including a full-width decode step."""
    if [tuple(r["group"]) for r in rows] != list(GROUPS):
        raise ValueError("missing or reordered probe groups")
    baseline = {}
    modes = set()
    for row in rows:
        workers, group = row["workers"], row["group"]
        if len(workers) != tp or any(w != workers[0] for w in workers):
            raise ValueError("inconsistent TP evidence")
        worker = workers[0]
        if worker["invariant"] is not True or worker["fa"] is not True:
            raise ValueError("batch invariance inactive on worker")
        batches = worker["batches"]
        if not any(sizes == [1] * len(group) and mode == ("NONE" if eager else "FULL")
                   for sizes, mode in batches):
            raise ValueError(f"missing joint decode for {group}")
        for sizes, mode in batches:
            if not sizes or len(sizes) > len(group) or mode not in ("NONE", "FULL", "PIECEWISE"):
                raise ValueError("invalid worker dispatch")
            modes.add(mode)
        if set(row["outputs"]) != set(group).intersection((0, 1)):
            raise ValueError("missing target request")
        for index, output in row["outputs"].items():
            current = signature(output)
            if baseline.setdefault(index, current) != current:
                raise ValueError(f"input, token or logprob mismatch for prompt {index} in {group}")
    if (eager and modes != {"NONE"}) or (not eager and "PIECEWISE" not in modes):
        raise ValueError("unexpected execution modes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "fp8"), default="fp8")
    args = parser.parse_args()
    if os.getenv("VLLM_BATCH_INVARIANT") != "1":
        parser.error("this diagnostic requires VLLM_BATCH_INVARIANT=1")
    arches = _device_arches({})
    tp = args.tensor_parallel_size
    if len(arches) != tp or len(set(arches)) != 1:
        parser.error("reserve a homogeneous HCU group first")
    check_placement(args.model, {}, tp, arches=arches)
    kv = args.kv_cache_dtype
    if kv == "fp8":
        kv = resolve_fp8_kv({"kv_cache_dtype": kv}, arches, tp)["kv_cache_dtype"]

    from vllm import LLM, SamplingParams

    # Small graph set for this diagnostic. The unrestricted default-vs-eager
    # comparison is a separate gate in vllm_model_suite.
    llm = LLM(model=str(args.model), tensor_parallel_size=tp, max_model_len=16384,
              max_num_seqs=8, max_num_batched_tokens=2048, enable_prefix_caching=False,
              kv_cache_memory_bytes=4 << 30, attention_backend="FLASH_ATTN",
              kv_cache_dtype=kv, enforce_eager=args.enforce_eager, cudagraph_metrics=True,
              worker_extension_cls="tools.vllm_batch_probe.BatchObserver")
    params = SamplingParams(temperature=0, logprobs=5, max_tokens=STEPS, ignore_eos=True)
    llm.collective_rpc("take_batch_window")
    rows = []
    for group in GROUPS:
        items = llm.generate([PROMPTS[j] for j in group], params, use_tqdm=False)
        workers = llm.collective_rpc("take_batch_window")
        outputs = {}
        for index, item in zip(group, items, strict=True):
            if index < 2:
                x = item.outputs[0]
                outputs[index] = dict(input=item.prompt_token_ids, tokens=x.token_ids,
                                      scores=[{k: v.logprob for k, v in step.items()} for step in x.logprobs])
        rows.append(dict(group=group, outputs=outputs, workers=workers))
    report = dict(model=args.model.name, architectures=arches, kv_cache_dtype=kv,
                  eager=args.enforce_eager, rows=rows)
    try:
        validate(rows, tp, args.enforce_eager)
        report["verdict"] = "PASS"
    except ValueError as exc:
        report.update(verdict="FAIL", error=str(exc))
        raise
    finally:
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(report, out, allow_nan=False)


if __name__ == "__main__":
    main()
