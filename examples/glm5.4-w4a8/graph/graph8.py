# SPDX-License-Identifier: Apache-2.0
"""Explicit full-step CUDA Graph (HIP Graph on gfx938) for the offline worker."""

import hashlib
import json
from pathlib import Path
import time
import torch
import torch.distributed as dist


def run(runner, batch, prefix, steps, *, compare=False):
    device = runner.text.emb.device
    rank = runner.rank
    group = runner.text.tp
    assert batch >= 1 and steps == 1024
    runner.allocate(batch, prefix, steps)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())

    def sync():
        torch.cuda.synchronize()
        dist.barrier(group=group)
        torch.cuda.synchronize()

    with torch.cuda.stream(stream):
        initial = torch.arange(1000, 1000 + batch, device=device)
        ids = initial.clone()
        generated = ids.new_full((steps, batch), -1)
        cursor = ids.new_zeros(1)

        def reset(offset=0):
            runner.reset()
            runner.step = cursor
            cursor.fill_(offset)
            ids.copy_(initial)
            generated.fill_(-1)
            if offset:
                for x in runner.keys.values():
                    x[:, prefix:].zero_()
                for x in runner.tail.values():
                    x.zero_()

        def tick():
            # Single graph contains embedding, the 106 slots, vocabulary TP
            # reduction, greedy selection, cursor and next-step input update.
            slot = cursor.clone()
            ids.copy_(runner.advance(ids))
            generated.index_copy_(0, slot, ids[None])

        # Warm all kernels, plan caches and RCCL collectives on capture stream.
        reset()
        for _ in range(4):
            tick()
        sync()
        if compare:
            reference = generated[:4].clone()
        reset()
        sync()
        graph = torch.cuda.CUDAGraph()
        if not rank:
            print("CAPTURE begin", flush=True)
        with torch.cuda.graph(graph, stream=stream):
            tick()
        sync()
        if not rank:
            print("CAPTURE complete", flush=True)
        if compare:
            for offset, count in ((0, 4), (126, 4), (steps - 2, 2)):
                if offset:
                    reset(offset)
                    for _ in range(count):
                        tick()
                    reference = generated[offset : offset + count].clone()
                reset(offset)
                for _ in range(count):
                    graph.replay()
                sync()
                matches = torch.equal(reference, generated[offset : offset + count])
                ok = torch.tensor(
                    [int(matches and cursor.item() == offset + count)], device=device
                )
                dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
                if not ok.item():
                    raise RuntimeError(f"graph disagrees with eager at offset {offset}")
            if not rank:
                print(
                    "PASS full-step graph eager comparison offsets=0,126,1022 steps=10 ranks=8",
                    flush=True,
                )
        else:
            # Warm the captured graph outside timing. Only replayed output is checked.
            reset()
            for _ in range(4):
                graph.replay()
            sync()
            assert cursor.item() == 4 and (generated[:4] >= 0).all()
            if not rank:
                print("GRAPH ready", batch, "eager_checks=0", flush=True)
        records = []
        for rep in (1, 2):
            reset()
            sync()
            t0 = time.perf_counter()
            for step in range(steps):
                graph.replay()
                if (step + 1) % 128 == 0:
                    stream.synchronize()
                    if not rank:
                        print(
                            "progress",
                            batch,
                            rep,
                            step + 1,
                            round(time.perf_counter() - t0, 3),
                            flush=True,
                        )
            stream.synchronize()
            elapsed = time.perf_counter() - t0
            sync()
            assert (
                cursor.item() == steps
                and ((generated >= 0) & (generated < 154880)).all()
            )
            digest = hashlib.sha256(generated.cpu().numpy().tobytes()).hexdigest()
            record = dict(
                rank=rank,
                batch=batch,
                repeat=rep,
                seconds=elapsed,
                tokens=generated.numel(),
                sha256=digest,
                history=prefix,
                steps=steps,
                main_bytes=runner.host.registered_bytes,
                graph_replays=cursor.item(),
                graph_eager_checks=10 if compare else 0,
                indices=runner.nidx,
                mla=runner.nmla,
                swa=runner.nwin,
                free=torch.cuda.mem_get_info()[0],
            )
            Path(f"b{batch}_r{rank}_{rep}.json").write_text(json.dumps(record))
            if not rank:
                print("round", record, flush=True)
                Path(f"ids{batch}_{rep}.json").write_text(
                    json.dumps(generated.cpu().tolist())
                )
            records.append(record)
        graph.reset()
        sync()
        return records
