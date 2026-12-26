# SPDX-License-Identifier: Apache-2.0
"""Rank-private host backing for live rows only. Dense device buffers for the graph."""

from types import SimpleNamespace

import torch
import torch.distributed as dist
from hcu_adapter.features.glm54.phase import ops
from hcu_vllm_das.parallel.minimax31_hisparse import MappedHostStorage

from numa_host import local_first_touch, record_history


def allocate(runner, peak, prefix, steps):
    bucket = runner.bucket
    m = bucket.width
    actual = bucket.local(peak, runner.rank)
    runner.device = runner.text.emb.device
    runner.phase = ops.Phase(runner.dp, False, bucket.size, runner.rank)
    runner.phase.decode = True
    runner.prefix = prefix
    runner.steps = steps
    runner.keys, runner.main, runner.tail, runner.swa = {}, {}, {}, {}
    runner.host = None
    status = torch.ones(1, device=runner.device, dtype=torch.int32)
    failure = None
    with local_first_touch(runner.device.index) as (pci, node):
        try:
            if actual:
                runner.host = MappedHostStorage(
                    (78, actual, prefix, 576), layer_bytes=actual * prefix * 576, zero=True, zero_threads=2
                )
            else:
                # No host region is registered on empty ranks. A never-read
                # device pointer keeps the launch signature valid.
                empty = torch.empty((78, 0, prefix, 576), device=runner.device, dtype=torch.uint8)
                runner.host = SimpleNamespace(storage=empty, registered_bytes=0)
            assert runner.host.registered_bytes == bucket.live_bytes(peak, runner.rank, prefix)
        except Exception as error:  # noqa: BLE001 - signal allocation failure on every rank
            failure = error
            status.zero_()
    dist.all_reduce(status, op=dist.ReduceOp.MIN, group=runner.dp)
    if not status.item():
        raise RuntimeError("private host allocation failed") from failure
    record_history(runner, pci, node)
    print(f"rank={runner.rank} live={actual}/{m} USERPTR {runner.host.registered_bytes} bytes", flush=True)
    dummy = torch.zeros(1, 1, 576, device=runner.device, dtype=torch.uint8) if not actual else None
    for slot in range(106):
        if 54 <= slot < 82:
            runner.swa[slot] = torch.zeros(m, 128, 576, device=runner.device, dtype=torch.uint8)
            continue
        layer = runner.layers[slot if slot < 54 else slot - 28]
        runner.main[slot] = runner.host.storage[len(runner.main)] if actual else dummy
        runner.tail[slot] = torch.zeros(m, steps, 576, dtype=torch.uint8, device=runner.device)
        if "index" in layer:
            runner.keys[slot] = torch.zeros(
                m, prefix + steps, 128, dtype=torch.bfloat16, device=runner.device
            )
    runner.reset()
