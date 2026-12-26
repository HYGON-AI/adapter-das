# SPDX-License-Identifier: Apache-2.0
"""Inject one-rank failures in both paths using real CPU collectives."""
import os
import tempfile
import unittest
from contextlib import ExitStack
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import history_storage
import numa_host
from buckets import Bucket
from goal_pipeline import GoalReplay
from hcu_adapter.features.glm54 import batch_decode


def exercise(rank, fixed, fault):
    runner = GoalReplay.__new__(GoalReplay)
    runner.rank, runner.dp = rank, dist.group.WORLD
    runner.text = SimpleNamespace(emb=torch.empty(0))
    runner.bucket = Bucket(1)
    runner.layers = [{} for _ in range(78)]
    runner.reset = lambda: None
    local_fault = fault if rank == 0 else None
    with ExitStack() as stack:
        def mock(obj, name, **kw):
            return stack.enter_context(patch.object(obj, name, **kw))

        mock(numa_host, "gpu_numa_node", return_value=("pci", 3))
        mock(numa_host, "node_cpus", return_value={3})
        mock(os, "sched_getaffinity", return_value={1} if local_fault == "entry" else {1, 3})
        affinity = mock(os, "sched_setaffinity", side_effect=[
            None, OSError("restore") if local_fault == "restore" else None
        ])
        mock(numa_host, "record_history", side_effect=OSError("log") if local_fault == "log" else None)
        owner = batch_decode if fixed else history_storage
        host = mock(owner, "MappedHostStorage", return_value=SimpleNamespace(
            registered_bytes=78 * (8 if fixed else 1) * 4096 * 576, storage=[None] * 78
        ), side_effect=OSError("register") if local_fault == "register" else None)
        try:
            if fixed:
                runner.allocate(64, 4096, 1)
            else:
                history_storage.allocate(runner, 8, 4096, 1)
        except RuntimeError as error:
            expected = "NUMA preflight" if fault == "entry" else "host history setup"
            assert fault and str(error).startswith(expected), error
        else:
            assert not fault
        assert host.call_count == int(fault != "entry")
        assert affinity.call_count == (0 if local_fault == "entry" else 2)
        dist.barrier()


def worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank,
                            timeout=timedelta(seconds=10))
    try:
        for fixed in (False, True):
            for fault in ("entry", "register", "restore", "log", None):
                exercise(rank, fixed, fault)
    finally:
        dist.destroy_process_group()


class TestNuma(unittest.TestCase):
    def test_peer_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, GLOO_SOCKET_IFNAME="lo", BS64_PIN_HOST_NUMA="1"
        ):
            mp.spawn(worker, args=(f"file://{tmp}/store",), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
