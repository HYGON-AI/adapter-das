# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Two-rank vLLM communication checks. Launch via torchrun --standalone."""

import argparse
from datetime import timedelta
import inspect
import os
from pathlib import Path

from tools.vllm_upstream_gate import write_json


def collectives(group, rank):
    import torch
    import torch.distributed as dist

    data = torch.empty(1024, device="cuda", dtype=torch.bfloat16)
    gathered = torch.empty(2048, device="cuda", dtype=data.dtype)

    def run():
        dist.all_gather_into_tensor(gathered, data, group=group)
        dist.all_reduce(data, group=group)

    def check(offset):
        torch.testing.assert_close(data, torch.full_like(data, 2 * offset + 1))
        for src, row in enumerate(gathered.chunk(2)):
            torch.testing.assert_close(row, torch.full_like(row, offset + src))

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for i in range(3):
            data.fill_(rank + i)
            run()
            check(i)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    for i in (4, 7, 0):
        data.fill_(rank + i)
        graph.replay()
        check(i)


def _probe_tokens(rank, rows, hidden, device, *, fp8):
    import torch

    # A short batch must not repeat the previous prefix. Give each of the
    # two ranks and each wire format a separate stream for each row count.
    seed = 390 + 4 * rows + 2 * int(fp8) + rank
    rng = torch.Generator(device="cpu").manual_seed(seed)
    groups = hidden // 128
    signs = torch.randint(2, (rows, groups, 128), generator=rng, device="cpu") * 2 - 1

    # Three base-4 digits distinguish all 32 groups even in the 3-row case.
    # Rotate levels by row, batch size and rank. Powers of two avoid adding
    # rounding noise to the FP8 check.
    row = torch.arange(rows, device="cpu")[:, None]
    digit = (torch.arange(groups, device="cpu") >> (2 * (row % 3))) % 4
    levels = torch.tensor([1., 0.5, 0.25, 0.125], device="cpu")
    amplitude = levels[(digit + row + rows + rank) % 4]
    return (signs * amplitude.unsqueeze(-1)).reshape(rows, hidden).to(device=device, dtype=torch.bfloat16)


def _roundtrip_case(buffer, x, rank, capacity, experts, fp8):
    import torch

    rows = len(x)
    local = experts // 2
    ids = torch.arange(rows, device=x.device)[:, None] + torch.tensor([[0, local]], device=x.device)
    # The bridge consumes this caller-local name just as it does in Core.
    topk_weights = torch.tensor([[0.75, 0.25]], device=x.device, dtype=torch.float32).repeat(rows, 1)
    rx, counts, handle, _, hook = buffer.low_latency_dispatch(
        x, ids, capacity, experts, use_fp8=fp8, round_scale=False,
        use_ue8m0=False, async_finish=False, return_recv_hook=True)
    hook()
    if fp8:
        q, scale = rx
        rx = (q.float() * scale.repeat_interleave(128, -1)).bfloat16()
    # Expert i on rank 0 returns +x, expert i+local on rank 1 returns -x.
    # Swapping routes or ignoring weights now changes the expected result.
    if rank == 1:
        rx = -rx
    out = torch.empty_like(x)
    _, _, hook = buffer.low_latency_combine(
        rx, ids, topk_weights, handle, async_finish=False, zero_copy=False,
        return_recv_hook=True, out=out)
    hook()
    if x.is_cuda:
        torch.cuda.synchronize()
    expected_counts = [2] * rows + [0] * (local - rows)
    if counts.tolist() != expected_counts:
        raise RuntimeError(f"invalid expert counts {counts.tolist()} != {expected_counts}")
    expected = x * 0.5  # 0.75 * x + 0.25 * (-x), independent of dispatch metadata
    torch.testing.assert_close(out, expected, rtol=0.05 if fp8 else 0, atol=0)
    return (expected - out).abs().max().item()


def deep_ep_roundtrip(rank):
    import deep_ep
    import torch.distributed as dist
    from hcu_adapter.bridges import vllm_deep_ep

    if not vllm_deep_ep.install() or "topk_weight" not in inspect.signature(
            deep_ep.Buffer.low_latency_dispatch).parameters:
        raise RuntimeError("DTK DeepEP signature bridge unavailable")
    experts, hidden, capacity = 16, 4096, 64
    size = deep_ep.Buffer.get_low_latency_rdma_size_hint(
        capacity, hidden, 2, experts, quant_group_size=128)
    buffer = deep_ep.Buffer(dist.group.WORLD, num_rdma_bytes=size, low_latency_mode=True,
                            num_qps_per_rank=experts // 2, explicitly_destroy=True)
    errors = {}
    try:
        for fp8 in (False, True):
            buffer.clean_low_latency_buffer(capacity, hidden, experts,
                                            quant_group_size=128 if fp8 else 0, num_topk=2)
            for rows in (8, 3):
                x = _probe_tokens(rank, rows, hidden, "cuda", fp8=fp8)
                dist.barrier()
                errors[f"{'fp8' if fp8 else 'bf16'}-{rows}"] = _roundtrip_case(
                    buffer, x, rank, capacity, experts, fp8)
                dist.barrier()
    finally:
        buffer.destroy()
    return errors


def main():
    import torch
    import torch.distributed as dist

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    if (int(os.environ["WORLD_SIZE"]) != 2 or rank != int(os.environ["RANK"])
            or not torch.version.hip or torch.cuda.device_count() != 2):
        raise RuntimeError("requires a single node with exactly two reserved HCUs")
    torch.cuda.set_device(rank)
    result = dict(rank=rank, verdict="FAIL", master=os.environ.get("VLLM_HCU_USE_CUSTOM_OPS"))
    timeout = timedelta(seconds=120)
    dist.init_process_group("gloo", timeout=timeout)
    try:
        group = dist.new_group(backend="nccl", timeout=timeout)
        collectives(group, rank)
        result["collectives"] = "PASS"
        if result["master"] == "1":
            from tools.vllm_dcp_probe import causal_mtp

            result["dcp_mtp_max_abs_error"] = causal_mtp(group, rank)
        result["max_abs_error"] = deep_ep_roundtrip(rank)
        result["verdict"] = "PASS"
    finally:
        write_json(args.out / f"rank-{rank}.json", result)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
