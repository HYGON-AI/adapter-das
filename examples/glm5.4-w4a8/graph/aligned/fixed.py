# SPDX-License-Identifier: Apache-2.0
"""Replay only the previously selected BS64 profile. No plan search."""

import hashlib
import json
import time
from pathlib import Path

from bs64_bench import create_llm
from buckets import HISTORY, STEPS, Bucket
from dynamic_driver import capacity, write_tokens

BATCH = 64
# SHA-256 of the reference's 1024 x 64 little-endian int64 output IDs.
EXPECTED = "f36aabe02cb6369115c30c83a6b4fb1cfaa902f697132d6a8676eda3c9b73c0a"


class Worker:
    def replay_fixed(self):
        import torch
        import torch.distributed as dist
        from hcu_adapter.features.glm54.preload import bind_weights

        from bs64_pipeline import ProductOverride
        from goal_pipeline import GoalReplay

        torch.set_num_threads(2)
        text = self.get_model().text
        bind_weights(text)
        with torch.inference_mode():
            runner = GoalReplay(text)
            runner.bucket = Bucket.for_batch(BATCH)
            runner.reference_size = BATCH
            torch.cuda.empty_cache()
            free = torch.tensor(torch.cuda.mem_get_info()[0], device=text.emb.device, dtype=torch.long)
            dist.all_reduce(free, op=dist.ReduceOp.MIN, group=text.tp)
            row_bytes = (HISTORY + STEPS) * 256 * 21 + STEPS * 576 * 78 + 128 * 576 * 28
            if free.item() < 8 * row_bytes + 4 * 2**30:
                raise RuntimeError("BS64 GPU capacity check failed")
            runner.allocate(BATCH, HISTORY, STEPS)
            stream = torch.cuda.Stream(device=runner.device)
            stream.wait_stream(torch.cuda.current_stream())
            features = set(json.loads(Path("verified_features.json").read_text())["features"])
            try:
                with torch.cuda.stream(stream), ProductOverride(features):
                    runner.prepare(features)
                    return replay(runner, torch, dist, stream)
            finally:
                if runner.ipc_transport is not None:
                    runner.ipc_transport.close()


def replay(runner, torch, dist, stream):
    initial = torch.arange(1000, 1000 + BATCH, device=runner.device)
    ids = initial.clone()
    cursor = ids.new_zeros(1)
    generated = ids.new_full((STEPS, BATCH), -1)

    def reset():
        runner.reset()
        runner.step = cursor
        cursor.zero_()
        ids.copy_(initial)
        generated.fill_(-1)

    def tick():
        step = cursor.clone()
        ids.copy_(runner.advance(ids))
        generated.index_copy_(0, step, ids[None])

    def sync():
        stream.synchronize()
        dist.barrier(group=runner.text.tp)
        stream.synchronize()

    reset()
    for _ in range(4):
        tick()
    reset()
    sync()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        tick()
    sync()
    try:
        reset()
        for _ in range(16):
            graph.replay()
        reset()
        sync()
        start = time.perf_counter()
        for i in range(STEPS):
            graph.replay()
            if (i + 1) % 128 == 0:
                stream.synchronize()
                if runner.rank == 0:
                    print(f"BS64 Graph {i + 1}/{STEPS} at {time.perf_counter() - start:.2f}s", flush=True)
        stream.synchronize()
        local = time.perf_counter() - start
        elapsed = torch.tensor(local, device=runner.device, dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=runner.text.tp)
        seconds = elapsed.item()
        data = generated.cpu()
        path = Path(f"selected_full.tokens.rank{runner.rank}.json")
        write_tokens(path, data, runner.device, runner.text.tp)
        return {
            "rank": runner.rank,
            "local_seconds": local,
            "seconds": seconds,
            "committed": data.numel(),
            "steps": cursor.item(),
            "tok_s": data.numel() / seconds,
            "sha256": hashlib.sha256(data.numpy().tobytes()).hexdigest(),
            "sites": [runner.nidx, runner.nmla, runner.nwin, runner.ep_packet_calls, runner.ipc_sites],
        }
    finally:
        graph.reset()
        sync()


def main():
    capacity(BATCH, HISTORY)
    llm = create_llm("fixed.Worker", fixed=True)
    rows = llm.collective_rpc("replay_fixed", timeout=3600)
    Path("receipt.json").write_text(json.dumps(rows, indent=2) + "\n")
    if sorted(r["rank"] for r in rows) != list(range(8)):
        raise RuntimeError("missing rank in BS64 result")
    slowest = max(r["local_seconds"] for r in rows)
    for r in rows:
        if (
            r["seconds"] != slowest
            or r["steps"] != STEPS
            or r["committed"] != STEPS * BATCH
            or r["sites"] != [21, 106, 28, 103, 103]
            or r["sha256"] != EXPECTED
        ):
            raise RuntimeError(f"BS64 reference mismatch on rank {r['rank']}")
    print(f"BS64 {STEPS * BATCH / slowest:.2f} tok/s")


if __name__ == "__main__":
    main()
