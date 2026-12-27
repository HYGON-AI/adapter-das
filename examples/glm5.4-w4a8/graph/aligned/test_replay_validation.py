# SPDX-License-Identifier: Apache-2.0
"""CPU fault injection for the dynamic token oracle and rank-local output."""

import errno
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import timedelta
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import dynamic_driver as driver
import sharded_logits
from buckets import HISTORY, STEPS, Bucket
from goal_pipeline import GoalReplay


def replay_on_cpu(mode, corrupt):
    # Exercise the real schedule, masking, finish(), token validation and writes.
    # Replace the model with tied logits whose first maximum is token 1.
    runner = GoalReplay.__new__(GoalReplay)
    runner.rank = 0
    runner.device = torch.device("cpu")
    runner.bucket = Bucket(1)
    runner.prefix = 4096 if mode == "check" else HISTORY
    runner.steps = 32 if mode == "check" else STEPS
    runner.host = SimpleNamespace(registered_bytes=runner.bucket.live_bytes(8, 0, runner.prefix))
    runner.phase = SimpleNamespace(collect=lambda rows: rows)
    runner.text = SimpleNamespace(tp=None, logits=lambda rows: rows)
    runner.nidx, runner.nmla, runner.nwin = 21, 106, 28
    runner.ep_packet_calls = runner.ipc_sites = 103
    runner.solutions = {}
    runner.reset = lambda: None
    runner.prepare = lambda flags: setattr(runner, "features", flags)
    logits = torch.tensor([[0.0, 1.0, 1.0]]).repeat(8, 1)

    def advance(ids, *, inspect):
        result = runner.finish(logits, inspect=inspect)
        runner.step.add_(1)
        return result

    runner.advance = advance

    # Use the same step function during replay instead of capturing a GPU graph.
    def capture(torch_module, stream, tick):
        return SimpleNamespace(replay=tick, reset=lambda: None)

    with (
        tempfile.TemporaryDirectory() as folder,
        patch.object(driver, "ROOT", Path(folder)),
        patch.object(driver, "packet_test"),
        patch.object(driver, "capture_step", capture),
        # A real device-to-host copy snapshots the output before reset reuses it.
        patch.object(torch.Tensor, "cpu", torch.Tensor.clone),
        patch.object(torch.cuda, "current_stream", return_value=Mock()),
        patch.object(torch.cuda, "mem_get_info", return_value=(0, 0)),
        patch.object(dist, "barrier"),
        patch.object(dist, "all_reduce"),
        patch.object(sharded_logits, "greedy", return_value=torch.full((8,), 2 if corrupt else 1)),
        redirect_stdout(StringIO()),
    ):
        (Path(folder) / "m1").mkdir()
        return driver.execute(runner, [8], mode, torch, dist)


def writer(rank, folder):
    dist.init_process_group(
        "gloo", init_method=f"file://{folder}/store", world_size=2, rank=rank, timeout=timedelta(seconds=15)
    )
    try:
        path = Path(folder) / f"tokens.rank{rank}.json"
        data = torch.tensor([[rank, 7]])
        for bad_rank in (0, 1):
            error = OSError(errno.ENOSPC, "injected disk full")
            effect = error if rank == bad_rank else None
            with patch.object(Path, "write_text", side_effect=effect):
                try:
                    driver.write_tokens(path, data, data.device, dist.group.WORLD)
                except RuntimeError as exc:
                    assert "token output failed" in str(exc)
                    assert exc.__cause__ is effect
                else:
                    raise AssertionError("a failed write must abort every rank")
            # If a peer diverged into another collective, this vote would time out.
            flag = torch.ones(1)
            dist.all_reduce(flag)
            assert flag.item() == 2
        driver.write_tokens(path, data, data.device, dist.group.WORLD)
        assert json.loads(path.read_text()) == data.tolist()
    finally:
        dist.destroy_process_group()


class TestReplayValidation(unittest.TestCase):
    def test_faulty_greedy(self):
        for mode, compared in (("check", 4), ("long", 32), ("full", STEPS)):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(RuntimeError, "graph token mismatch"):
                    replay_on_cpu(mode, corrupt=True)
                record = replay_on_cpu(mode, corrupt=False)
                fast = next(t for t in record["tests"] if t["kind"] == "optimized")
                self.assertEqual(fast["compared"], 8 * compared)

    def test_peer_write_error(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, GLOO_SOCKET_IFNAME="lo"):
            mp.spawn(writer, args=(folder,), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
