# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the online GLM-5.4 graph inside the vLLM image."""
import os
import sys
import tempfile
import unittest
from datetime import timedelta
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hcu_adapter.features.glm54.engine import decode_profile, token_pages
from hcu_adapter.features.glm54.online_graph import (
    DecodeBucket,
    OnlineDecodeGraph,
    ReplayCounterError,
    bucket_width,
)
from hcu_adapter.features.glm54.phase import GraphVerificationError, PhaseRunner


def warmup_faults(rank, store):
    timeout = timedelta(seconds=15)
    dist.init_process_group("gloo", init_method=store, world_size=2, rank=rank, timeout=timeout)
    try:
        dp = dist.new_group([0, 1], timeout=timeout)
        runner = PhaseRunner.__new__(PhaseRunner)
        runner.flashmla = runner.verify = runner.fast_step = True
        runner.dp = dp
        runner.expert = SimpleNamespace(ll=None, e=33)
        runner.text = SimpleNamespace(emb=torch.empty(0))
        runner.verified = set()
        graph = OnlineDecodeGraph(runner)
        x = torch.ones(17, 1)
        runner.graph_mla = SimpleNamespace(projection=Mock(return_value=x))
        for bad, fault in enumerate((None, RuntimeError("injected reference error"))):
            bucket = Mock(side_effect=lambda *args: runner.project(x, (x, None)))
            # Model the EP cleanup barrier on a group distinct from the DP vote.
            bucket.close.side_effect = dist.barrier
            graph.graphs[4] = bucket
            with patch("hcu_adapter.features.glm54.phase.ops.project",
                       side_effect=fault if rank == bad else None,
                       return_value=torch.zeros_like(x) if rank == bad else x):
                try:
                    graph(x, None, None, x, list(range(17)))
                except GraphVerificationError as exc:
                    assert f"rank {bad}" in str(exc)
                    assert (exc.__cause__ is not None) == (rank == bad)
                    if fault and rank == bad:
                        assert exc.__cause__ is fault
                else:
                    raise AssertionError("warm-up should fail on both ranks")
            bucket.close.assert_called_once()
            assert not graph.graphs and not runner.verified
            dist.barrier(group=dp)
    finally:
        dist.destroy_process_group()


def replay_faults(rank, store):
    timeout = timedelta(seconds=15)
    dist.init_process_group("gloo", init_method=store, world_size=2, rank=rank, timeout=timeout)
    try:
        ep = dist.new_group([0, 1], timeout=timeout)
        for bad, step in ((None, 0), (0, 1), (1, 64)):
            runner = PhaseRunner.__new__(PhaseRunner)
            runner.rank, runner.dp = rank, dist.group.WORLD
            runner.flashmla = True
            runner.expert = SimpleNamespace(ll=None, e=33)
            graph = OnlineDecodeGraph(runner)
            releases = []
            for width in (4, 2):
                bucket = graph.graphs[width] = DecodeBucket.__new__(DecodeBucket)
                bucket.runner = runner
                bucket.width, bucket.calls, bucket.seen = width, 0, set()
                bucket.stage, bucket.graph = Mock(), Mock()
                bucket.transport = None
                if width == 4:
                    ipc = bucket.transport = Mock(group=ep)
                    ipc.close.side_effect = lambda: dist.barrier(group=ep)
                bucket.output = torch.ones(8 * width, 1)
                bucket.counter = torch.zeros(1, dtype=torch.long)
                bucket.graph.replay.side_effect = lambda b=bucket: b.counter.add_(1)
                releases.append(bucket.graph.reset)

            def run(size, graph=graph):
                x = torch.ones(size, 1)
                graph(x, None, None, x, range(size))

            with (patch("torch.cuda.synchronize"),
                  patch.object(dist, "all_reduce", wraps=dist.all_reduce) as vote):
                try:
                    for i in range(1, 65):
                        if i == 32:
                            run(16)
                        if rank == bad and i == step:
                            graph.graphs[4].counter.sub_(1)
                        run(17)
                except ReplayCounterError as exc:
                    assert bad is not None and i == step and f"rank {bad}" in str(exc)
                else:
                    assert bad is None
                assert graph.failed == (bad is not None)
                # Two first-seen sizes plus the 64th width-4 call.
                assert vote.call_count == (1 if step == 1 else 3)
                if graph.failed:
                    try:
                        run(17)
                    except RuntimeError as exc:
                        assert "restart" in str(exc)
                    else:
                        raise AssertionError("replayed a failed graph")
                graph.clear_graphs()
                graph.clear_graphs()
                ipc.close.assert_called_once()
                for reset in releases:
                    reset.assert_called_once()
                assert not graph.graphs
            dist.barrier(group=ep)
    finally:
        dist.destroy_process_group()


class TestOnlineGraph(unittest.TestCase):
    def test_replay_counter_vote(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, GLOO_SOCKET_IFNAME="lo"):
            mp.spawn(replay_faults, args=((Path(root) / "store").as_uri(),), nprocs=2, join=True)

    def test_peer_warmup_failure(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, GLOO_SOCKET_IFNAME="lo"):
            mp.spawn(warmup_faults, args=((Path(root) / "store").as_uri(),), nprocs=2, join=True)

    def test_failed_collective_skips_ipc_barriers(self):
        runner = PhaseRunner.__new__(PhaseRunner)
        runner.flashmla = True
        runner.expert = SimpleNamespace(ll=None, e=33)
        graph = OnlineDecodeGraph(runner)
        bucket = graph.graphs[4] = Mock(side_effect=RuntimeError("communicator lost"))
        x = torch.ones(17, 1)
        with self.assertRaisesRegex(RuntimeError, "communicator lost"):
            graph(x, None, None, x, list(range(17)))
        graph.clear_graphs()
        bucket.close.assert_not_called()

    def test_mla_context_logging(self):
        runner = PhaseRunner.__new__(PhaseRunner)
        runner.rank = 0
        runner.graph_mla = SimpleNamespace(width=4, local_live=torch.tensor([2]),
                                           position=torch.tensor([11, 42, 42, 42]))
        runner.read = torch.arange(100)
        with patch("builtins.print") as log:
            runner.check_mla(torch.ones(1), False)
            self.assertIn("width=4 live_rows=2 context_lengths=[12, 43]", log.call_args.args[0])
            runner.graph_mla.local_live.zero_()
            runner.check_mla(torch.ones(1), True)
            self.assertIn("live_rows=0 context_lengths=[]", log.call_args.args[0])
            runner.graph_mla = None
            runner.check_mla(torch.ones(1), False)
            self.assertIn("context_length=100", log.call_args.args[0])


    def test_admission(self):
        def check(**opts):
            cfg = SimpleNamespace(additional_config={"glm54_decode": opts}, speculative_config=None,
                                  parallel_config=SimpleNamespace(prefill_context_parallel_size=1))
            return decode_profile(cfg)

        with patch.dict(os.environ, {}, clear=True):
            profile = "fp8_flashmla"
            self.assertTrue(check(profile=profile, cudagraph=True))
            self.assertTrue(check(profile=profile, cudagraph=False))
            with self.assertRaises(ValueError):
                check(cudagraph=True)
            for value in (1, "true", None):
                with self.assertRaises(ValueError):
                    check(profile=profile, cudagraph=value)
            os.environ["GLM54_DECODE_LL"] = "1"
            with self.assertRaises(ValueError):
                check(profile=profile, cudagraph=True)

    def test_compact_pages(self):
        raw = torch.zeros((32, 1, 16, 320), dtype=torch.bfloat16)
        pg = token_pages(raw, 16, fp8=True, compact=True)
        self.assertEqual(pg.shape, (512, 640))
        self.assertEqual(pg.data_ptr(), raw.data_ptr())
        with self.assertRaises(ValueError):
            token_pages(raw, 16, compact=True)
        with self.assertRaises(ValueError):
            token_pages(raw[:, :, :, :256], 16, fp8=True, compact=True)

    def test_tie_order(self):
        from hcu_adapter.features.glm54.online_ops import tie_order

        table = tie_order("cpu")
        self.assertEqual(table.shape, (128, 8))
        self.assertEqual(table.dtype, torch.int32)
        for code in range(128):
            order = table[code].tolist()
            self.assertEqual(sorted(order), list(range(8)))
            ranks = [0]
            for bit in range(7):
                ranks.append(ranks[-1] + ((code >> bit) & 1))
            self.assertEqual([ranks[i] for i in order], ranks)

    def test_packet_layout_checked_before_launch(self):
        from hcu_adapter.features.glm54.ep_ipc_bench import IpcTransport

        channel = IpcTransport.__new__(IpcTransport)
        channel.lib = SimpleNamespace(send_packets=None, collect_packets=None)
        channel.rows = 8
        channel.peers = torch.zeros(8, dtype=torch.int64)
        for send in (False, True):
            rows = 8 if send else 64
            for invalid in (
                torch.empty(rows, 6212),
                torch.empty(rows + 1, 6212, dtype=torch.uint8),
                torch.empty(6212, rows, dtype=torch.uint8).T,
                torch.empty(rows * 6212 + 1, dtype=torch.uint8)[1:].view(rows, 6212),
            ):
                with self.assertRaises(ValueError):
                    channel.packet(invalid, send)

    def test_width(self):
        for size in range(1, 129):
            width = bucket_width(size)
            self.assertIn(width, (1, 2, 4, 8, 12, 16))
            self.assertGreaterEqual(width * 8, size)
            self.assertLessEqual(width * 8, max(8, 2 * size))
        for invalid in (0, 129):
            with self.assertRaises(ValueError):
                bucket_width(invalid)

    def test_mixed_batch_single_replay(self):
        runner = PhaseRunner.__new__(PhaseRunner)
        runner.text = object()
        calls = []

        def graph(x, positions, table, write, rows):
            calls.append(rows)
            self.assertEqual(write.tolist(), (positions + 100).tolist())
            return x + 1

        runner.online_graph = graph
        runner.run = lambda x, pos, table, write, rows, decode: x + 2
        x = torch.arange(14)
        out = runner(x, x, [0, 1, 4, *range(5, 15)], None, x + 100)
        self.assertEqual(calls, [[0, *range(2, 12)]])
        expected = x + 1
        expected[1:4] += 1
        self.assertTrue(torch.equal(out, expected))

    def test_prompt_wave_boundaries(self):
        from hcu_adapter.features.glm54.phase import prompt_count

        starts = [0, 1, *[1 + 1024 * i for i in range(1, 11)], 10242, 11266]
        self.assertEqual(prompt_count(starts, 1), 8)
        self.assertEqual(prompt_count(starts, 9), 2)
        self.assertEqual(prompt_count(starts, 11), 0)
        self.assertEqual(prompt_count(starts, 12), 1)

    def test_prompt_wave_mixed_rows(self):
        runner = PhaseRunner.__new__(PhaseRunner)
        runner.text = object()
        runner.trace_dir = None
        calls = []

        def wave(x, positions, mapping):
            self.assertEqual(len(x), 3 * 1024)
            self.assertTrue(torch.equal(mapping, x + 10))
            calls.append("wave")
            return x + 3

        def graph(x, positions, table, mapping, rows):
            self.assertEqual(rows, [0, 4])
            calls.append("decode")
            return x + 1

        runner.prompt_wave = wave
        runner.online_graph = graph
        runner.run = lambda x, pos, table, write, rows, decode: x + 2
        starts = [0, 1, 1025, 2049, 3073, 3074, 4098]
        x = torch.arange(starts[-1])
        pos = torch.cat([torch.arange(b - a) for a, b in pairwise(starts)])
        out = runner(x, pos, starts, None, x + 10)
        expected = x + 2
        expected[1:3073] += 1
        expected[[0, 3073]] -= 1
        self.assertEqual(calls, ["wave", "decode"])
        self.assertTrue(torch.equal(out, expected))
        calls.clear()
        pos[1025] = 7
        out = runner(x, pos, starts, None, x + 10)
        self.assertEqual(calls, ["decode"])
        self.assertTrue(torch.equal(out[1:3073], x[1:3073] + 2))

    def test_wave_replaces_cp_graph(self):
        runner = PhaseRunner.__new__(PhaseRunner)
        runner.text = object()
        runner.trace_dir = None
        runner.online_graph = object()
        runner.prompt_wave = None
        runner.prompt_graph = SimpleNamespace(graph=Mock())
        old_handle = runner.prompt_graph.graph
        starts = [0, 1024, 2048, 3072]
        pos = torch.arange(1024).repeat(3)
        slots = torch.arange(3072)
        x = slots[:, None]

        def make_wave(r, inputs, positions):
            self.assertIsNone(r.prompt_graph)
            return lambda data, p, writes: data + 1

        with (
            patch("torch.cuda.synchronize") as sync,
            patch("torch.cuda.empty_cache"),
            patch("hcu_adapter.features.glm54.online_prompt.PromptWave", side_effect=make_wave) as wave,
        ):
            for _ in range(2):
                self.assertTrue(torch.equal(runner(x, pos, starts, None, slots), x + 1))
        sync.assert_called_once()
        old_handle.reset.assert_called_once()
        wave.assert_called_once()

    def test_cp_projection_plans(self):
        runner = PhaseRunner.__new__(PhaseRunner)
        runner.online_graph = object()
        weight = torch.empty(6144, 1)
        with patch("hcu_adapter.features.glm54.phase.ops.project", side_effect=lambda x, *a, **kw: x) as fn:
            for n, width in ((1, 16), (16, 16), (17, 128), (128, 128), (129, 256), (130, 256), (256, 256)):
                x = torch.arange(n * 2).reshape(n, 2)
                self.assertTrue(torch.equal(runner.project(x, (weight, None), swiglu=True), x))
                self.assertEqual(fn.call_args.args[0].shape, (width, 2))
                self.assertTrue(fn.call_args.kwargs["swiglu"])
            runner.online_graph = None
            runner.project(x[:3], (weight, None))
            self.assertEqual(fn.call_args.args[0].shape, (3, 2))

    def test_update_and_reuse(self):
        for rank in range(8):
            runner = SimpleNamespace(rank=rank, block=4, dp=None, capacity=2048, pages=[], graph_libs=dict.fromkeys((4, 8, 12, 16)),
                                         expert=SimpleNamespace(group=None))
            for width in (1, 2, 4, 8, 12, 16):
                x = torch.arange(128).view(-1, 1)
                with patch.object(torch.cuda, "Stream") as streams, patch(
                    "hcu_adapter.features.glm54.ep_ipc_bench.IpcTransport"
                ) as ipc:
                    g = DecodeBucket(runner, width, x, x[:, 0])
                    self.assertEqual(ipc.call_count, int(width >= 4))
                    self.assertEqual(streams.call_count, 3 if width in (8, 12, 16) else 0)
                for count in (8 * width, 8 * width - 1, 4 * width + 1):
                    table = torch.full((128, 8), -1)
                    rows = list(reversed(range(count)))
                    table[:, :2] = torch.arange(256).view(128, 2)
                    pos = torch.arange(count) % 4 + 4
                    slots = table[rows, 1] * 4 + pos % 4
                    g.stage(x[:count], pos, table, slots, rows)
                    self.assertTrue(torch.equal(g.write[:count], slots))
                    self.assertEqual(g.write[count:].tolist(), list(range(2048+count, 2048+8*width)))
                    self.assertEqual(g.local_live.item(), max(0, min(width, count - rank * width)))
                    for i in range(width):
                        local = min(rank*width+i, count-1)
                        self.assertEqual(g.hidden[i].item(), local)
                        self.assertEqual(g.position[i], pos[local])
                        self.assertEqual(g.rows[i,0].item(), 8*rows[local])
                        self.assertTrue((g.rows[i, pos[local]:] == slots[local]).all())

    def test_reachable_ipc_libraries(self):
        from hcu_adapter.features.glm54 import preload, runtime
        from hcu_vllm_das.parallel import glm54_decode, glm54_placement

        layout = glm54_placement.load(Path(preload.__file__).with_name("pcp_c4_08.json"))
        native = Mock()
        with (patch.object(preload, "static_layout", return_value=layout),
              patch.dict(sys.modules, deepgemm=SimpleNamespace(mega=SimpleNamespace(_C=native))),
              patch.object(glm54_decode, "IPC_ABI", 1, create=True),
              patch.object(glm54_decode, "load_ipc_library", create=True) as load):
            for n, widths in ((16, []), (17, [4]), (32, [4]), (33, [4, 8]), (64, [4, 8]),
                              (65, [4, 8, 12]), (96, [4, 8, 12]), (97, [4, 8, 12, 16]),
                              (128, [4, 8, 12, 16])):
                load.reset_mock()
                self.assertEqual(list(runtime.graph_libraries(n)), widths)
                self.assertEqual(load.call_args_list, [call(w) for w in widths])
            native.free_hip_ipc_buffer = None
            with self.assertRaisesRegex(RuntimeError, "free_hip_ipc_buffer"):
                runtime.graph_libraries(17)
            with patch.object(glm54_decode, "IPC_ABI", 0):
                self.assertEqual(runtime.graph_libraries(16), {})
                with self.assertRaisesRegex(RuntimeError, "IPC ABI"):
                    runtime.graph_libraries(17)

    def test_graph_startup_rejects_missing_library(self):
        from hcu_adapter.features.glm54 import preload, runtime
        from hcu_adapter.features.glm54.engine import GlmLoopForConditionalGeneration
        from hcu_vllm_das.parallel import glm54_decode

        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
            speculative_config=None, load_config=SimpleNamespace(load_format="ipc_cache"),
            model_config=SimpleNamespace(max_model_len=2048),
            scheduler_config=SimpleNamespace(max_num_seqs=128),
            additional_config={"glm54_decode": {"profile": "fp8_flashmla", "cudagraph": True}},
        )
        with (patch.dict(os.environ, {}, clear=True), patch.object(preload, "_use_08", True),
              patch.object(runtime, "decode_library"), patch.object(glm54_decode, "IPC_ABI", 1, create=True),
              patch.object(glm54_decode, "load_ipc_library", create=True,
                           side_effect=[Mock(), Mock(), FileNotFoundError("ep12.so")])):
            preload.static_layout.cache_clear()
            self.addCleanup(preload.static_layout.cache_clear)
            with self.assertRaisesRegex(FileNotFoundError, "ep12.so"):
                GlmLoopForConditionalGeneration(vllm_config=cfg)

    def test_layout_before_ipc(self):
        from hcu_adapter.features.glm54 import preload, runtime
        from hcu_vllm_das.parallel.glm54_placement import load

        other = load(Path(preload.__file__).with_name("pcp_c4_08.json"))
        other[0][0], other[0][1] = other[0][1], other[0][0]
        for rows in ([list(range(256))] * 75, other):
            with (patch.object(preload, "static_layout", return_value=rows),
                  self.assertRaisesRegex(ValueError, "08 layout")):
                runtime.graph_libraries(128)

    def test_graph_warmup_validation(self):
        r = PhaseRunner.__new__(PhaseRunner)
        r.verify = r.fast_step = True
        r.verified = set()
        r.text = SimpleNamespace(emb=torch.empty(0))
        r.dp = None
        r.graph_mla = SimpleNamespace(projection=Mock(return_value=torch.ones(1)))
        with (patch("torch.distributed.get_world_size", return_value=8),
              patch("torch.distributed.get_rank", return_value=3),
              patch("torch.distributed.all_reduce") as vote,
              patch("hcu_adapter.features.glm54.phase.ops.project", return_value=torch.zeros(1)) as ref):
            with self.assertRaisesRegex(RuntimeError, "nonfinite"), r.verification("FlashMLA"):
                r.check_mla(torch.tensor([float("inf")]), False)
            with self.assertRaisesRegex(RuntimeError, "projection mismatch"):
                r.project(torch.ones(1), (torch.empty(1), None))
            self.assertEqual(vote.call_count, 2)
            self.assertFalse(r.verified)
            r.verify = False
            r.project(torch.ones(1), (torch.empty(1), None))
            self.assertEqual(vote.call_count, 2)
            ref.assert_called_once()

    def test_graph_registry_cleanup(self):
        from vllm.compilation.cuda_graph import CUDAGraphWrapper


        runner = PhaseRunner.__new__(PhaseRunner)
        runner.flashmla = object()
        runner.expert = SimpleNamespace(ll=None, e=33)
        handles = [Mock(), Mock()]
        runner.prompt_graph, runner.prompt_wave = [SimpleNamespace(graph=h) for h in handles]
        order = []
        with patch.object(CUDAGraphWrapper, "_all_instances", set()):
            graph = OnlineDecodeGraph(runner)
            for w in (16, 4, 8):
                graph.graphs[w] = SimpleNamespace(close=lambda width=w: order.append(width))
            with patch("torch.cuda.synchronize"):
                CUDAGraphWrapper.clear_all_graphs()
                CUDAGraphWrapper.clear_all_graphs()
            for handle in handles:
                handle.reset.assert_called_once()
            self.assertIsNone(runner.prompt_graph)
            self.assertIsNone(runner.prompt_wave)
            self.assertEqual(order, [4, 8, 16])
            self.assertFalse(graph.graphs)

    def test_partial_ipc_open(self):
        from hcu_adapter.features.glm54.ep_ipc_bench import IpcTransport

        native = Mock()
        native.allocate_hip_ipc_buffer.return_value = (torch.empty(1), 42, b"local")
        native.open_hip_ipc_handles.side_effect = [[0, 55], RuntimeError("injected")]

        def gather(items, value, group):
            items[:] = [value] * 8

        with (patch.dict(sys.modules, deepgemm=SimpleNamespace(mega=SimpleNamespace(_C=native))),
              patch("torch.distributed.get_rank", return_value=0),
              patch("torch.distributed.get_world_size", return_value=8),
              patch("torch.distributed.all_gather_object", side_effect=gather),
              patch("torch.cuda.synchronize"), patch("torch.distributed.barrier")):
            with self.assertRaisesRegex(RuntimeError, "mapping failed"):
                IpcTransport(Mock(), None, 4)
            native.close_hip_ipc_handles.assert_called_once_with([0, 55, 0, 0, 0, 0, 0, 0])
            native.free_hip_ipc_buffer.assert_called_once_with(42)


if __name__ == "__main__":
    unittest.main()
