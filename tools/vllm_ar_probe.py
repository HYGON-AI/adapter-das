# SPDX-License-Identifier: Apache-2.0
"""Two-device BF16 check for ordinary AITER all-reduce and CUDA Graph replay.

Use torch.distributed.run --standalone --nproc_per_node=2 on a reserved pair.
The raw vendor comparison needs its stock limit. The separate --adapter check
exercises the official vLLM wrapper, including its normal fallback decision.
"""
import argparse
from datetime import timedelta
import json
import os
from statistics import median

import torch
import torch.distributed as dist

MIB = 1024**2


def measure(operation):
    for _ in range(6):
        operation()
    torch.cuda.synchronize()
    dist.barrier()
    times = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(25):
            operation()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / 25)
    return round(median(times), 2)


def replay(comm, device, rank):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x = torch.full((4 * MIB,), rank + 1, dtype=torch.bfloat16, device=device)
        assert torch.equal(comm.custom_all_reduce(x), torch.full_like(x, 3))
        graph = torch.cuda.CUDAGraph()
        with comm.capture():
            with torch.cuda.graph(graph, stream=stream):
                output = comm.custom_all_reduce(x)
        for offset in (0, 7, 3, 15):
            x.fill_(rank + offset)
            graph.replay()
            assert torch.equal(output, torch.full_like(x, 1 + 2 * offset))
    torch.cuda.synchronize()
    print(json.dumps({"rank": rank, "graph_replays": 4, "status": "PASS"}), flush=True)


def probe(comm, device, rank, limit):
    if comm.disabled:
        raise RuntimeError("AITER all-reduce unavailable on this pair")
    for size in (65536, MIB, 4 * MIB, 8 * MIB - 16, 8 * MIB, 8 * MIB + 16, 16 * MIB, 32 * MIB):
        x = torch.full((size // 2,), rank + 1, dtype=torch.bfloat16, device=device)
        accepted = comm.should_custom_ar(x)
        if accepted != (size <= limit):
            raise RuntimeError(f"unexpected AR dispatch at {size} bytes with limit {limit}")
        ref = x.clone()
        dist.all_reduce(ref)
        if not accepted:
            if not rank:
                print(json.dumps({"bytes": size, "route": "fallback"}), flush=True)
            continue
        output = comm.custom_all_reduce(x)
        assert output is not None and torch.equal(output, ref)
        aiter_us = measure(lambda: comm.custom_all_reduce(x))
        ref.zero_()
        rccl_us = measure(lambda: dist.all_reduce(ref))
        if not rank:
            print(json.dumps({"bytes": size, "aiter_us": aiter_us, "rccl_us": rccl_us}), flush=True)
    replay(comm, device, rank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", action="store_true")
    args = parser.parse_args()
    if int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != 2 or int(os.environ.get("WORLD_SIZE", 0)) != 2:
        parser.error("requires two ranks on one node")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if args.adapter:
        # Mirror the EngineArgs/Worker lifecycle. Calling install() directly
        # bypasses the other owners and can mask missing entry points.
        from vllm.plugins import load_general_plugins

        load_general_plugins()
        from hcu_adapter.bridges import vllm_allreduce
        from vllm.distributed.device_communicators.aiter_custom_all_reduce import AiterCustomAllreduce

        state = vllm_allreduce.state()
        if not state.selected:
            raise RuntimeError("select AITER AR before using --adapter")
        limit = vllm_allreduce.requested_policy().dispatch_bytes
    else:
        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

        limit = int(os.environ.get("AITER_AR_MAX_SIZE_MB", 64)) * MIB
    if limit < 8 * MIB:
        parser.error("8 MiB graph probe requires admission at 8 MiB")
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        cpu = dist.new_group(backend="gloo")
        comm = (AiterCustomAllreduce(cpu, device) if args.adapter else
                CustomAllreduce(cpu, device, max_size=128 * MIB, enable_register_for_capturing=False))
        try:
            probe(comm, device, rank, limit)
        finally:
            comm.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
