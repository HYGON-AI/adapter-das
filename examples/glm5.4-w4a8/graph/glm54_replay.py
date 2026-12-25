# SPDX-License-Identifier: Apache-2.0
"""Offline GLM-5.4 zero-history Fake PD. No HTTP consumer or checkpoint reload."""

import os, sys, json
from pathlib import Path


BATCHES = (8, 16, 32, 64)
PREFIX = 147456
STEPS = 1024


def capacity(batch):
    # All ranks use private pinned histories. Leave at least 160 GiB to the host.
    available = (
        int(
            next(
                line.split()[1]
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
        )
        * 1024
    )
    need = ((batch + 7) // 8) * 8 * PREFIX * 576 * 78
    if available < need + 160 * 2**30:
        raise RuntimeError(f"insufficient host memory {available=} {need=}")


def worker(model, batch):
    import torch
    from hcu_adapter.features.glm54.batch_decode import BatchDecode
    from hcu_adapter.features.glm54.preload import bind_weights
    from graph8 import run

    text = model.text
    bind_weights(text)
    with torch.inference_mode():
        runner = BatchDecode(text)
        torch.cuda.empty_cache()
        need = (
            (batch + 7)
            // 8
            * ((PREFIX + STEPS) * 256 * 21 + STEPS * 576 * 78 + 128 * 576 * 28)
        )
        free = torch.cuda.mem_get_info()[0]
        if free < need + 2 * 2**30:
            raise RuntimeError(f"HCU capacity check {free=} {need=}")
        return run(runner, batch, PREFIX, STEPS, compare=batch == 8)


class ReplayWorker:
    def glm54_offline_replay(self, batch):
        return worker(self.get_model(), batch)


def main(batches):
    if (
        not __debug__
        or not batches
        or len(set(batches)) != len(batches)
        or not set(batches) <= set(BATCHES)
    ):
        raise ValueError(
            "Use Python assertions and distinct batches from 8, 16, 32, 64"
        )
    if os.environ.get("GLM54_DECODE_LL") != "0":
        raise RuntimeError("Graph replay requires RCCL. Use run_graph.sh.")
    capacity(max(batches))
    from vllm import LLM

    llm = LLM(
        worker_extension_cls="glm54_replay.ReplayWorker",
        model=os.environ["MODEL"],
        trust_remote_code=True,
        dtype="bfloat16",
        enforce_eager=True,
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
        disable_custom_all_reduce=True,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        max_model_len=2048,
        max_num_seqs=8,
        max_num_batched_tokens=256,
        kv_cache_memory_bytes=2**30,
        gpu_memory_utilization=0.80,
        load_format="ipc_cache",
        model_loader_extra_config=dict(
            socket_dir="/tmp/g54-hipc-static-ipc", mode="zero_copy", fallback=False
        ),
    )
    for batch in batches:
        print("BEGIN", batch, flush=True)
        rows = llm.collective_rpc("glm54_offline_replay", args=(batch,), timeout=21600)
        assert len(rows) == 8
        assert sorted(x[1]["rank"] for x in rows) == list(range(8))
        assert len({r["sha256"] for pair in rows for r in pair}) == 1
        duration = max(pair[1]["seconds"] for pair in rows)
        result = dict(
            batch=batch,
            seconds=duration,
            tpot_ms=duration * 1000 / STEPS,
            output_tps=batch * STEPS / duration,
            workers=rows,
        )
        Path(f"bs{batch}.json").write_text(json.dumps(result, indent=2))
        print("COMPLETE", batch, duration, result["output_tps"], flush=True)


if __name__ == "__main__":
    main([int(arg) for arg in sys.argv[1:]])
