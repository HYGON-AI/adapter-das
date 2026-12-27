# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the online GLM-5.4 graph inside the vLLM image."""
import os
import unittest
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hcu_adapter.features.glm54.engine import decode_profile, token_pages
from hcu_adapter.features.glm54.online_graph import DecodeBucket, bucket_width
from hcu_adapter.features.glm54.phase import PhaseRunner


class TestOnlineGraph(unittest.TestCase):
    def test_admission(self):
        def check(**opts):
            cfg = SimpleNamespace(additional_config={"glm54_decode": opts}, speculative_config=None)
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
        runner.prompt_graph = object()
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
            runner = SimpleNamespace(rank=rank, block=4, dp=None, capacity=2048, pages=[],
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


if __name__ == "__main__":
    unittest.main()
