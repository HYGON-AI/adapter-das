# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import unittest
from functools import partial
from unittest.mock import Mock, patch

import torch

from hcu_adapter.kernels import humming_gemm_dtk as ops


class TestHummingPacking(unittest.TestCase):
    def test_pack_w8a8_preserves_signed_weights_and_scales(self):
        raw = torch.arange(-128, 128, dtype=torch.int8).repeat(8, 1)
        scale = torch.arange(1, 9, dtype=torch.float32).view(-1, 1)
        pack = Mock(return_value=object())
        with patch.object(ops, "_kernels", return_value=(pack, None)):
            packed, channel_scale = ops.pack_w8a8(raw, scale)
        pack.assert_called_once_with(raw)
        self.assertIs(packed, pack.return_value)
        self.assertTrue(torch.equal(channel_scale, scale))

    def test_invalid_layout_and_disabled_provider(self):
        w = torch.zeros(32, 64, dtype=torch.int8)
        scale = torch.ones(32, 1)
        with patch.object(ops, "_kernels") as kernels:
            for weight, scales in [(w.float(), scale), (w, scale[:, 0]), (w, scale.half())]:
                with self.assertRaises(ValueError):
                    ops.pack_w8a8(weight, scales)
            with (
                patch.dict(os.environ, HCU_DISABLE_OPS="humming_gemm"),
                self.assertRaisesRegex(RuntimeError, "HCU_DISABLE_OPS"),
            ):
                ops.pack_w8a8(w, scale)
            kernels.assert_not_called()

    def test_dense_passes_graph_owned_output_to_n32(self):
        x = torch.zeros(72, 64, dtype=torch.int8)
        scale = torch.ones(72, 1)
        channels = torch.ones(128, 1)
        packed = object()
        kernel = Mock(side_effect=lambda *args, **kw: kw["outputs"])
        with patch.object(ops, "_kernels", return_value=(None, kernel)):
            out = ops.dense_w8a8(x, packed, scale, channels, torch.bfloat16)
        self.assertEqual(out.shape, (72, 128))
        self.assertEqual(out.dtype, torch.bfloat16)
        kernel.assert_called_once_with(
            x, packed, scale, channels, outputs=out, output_dtype=torch.bfloat16,
            weight_format="mmac_n32", weight_dtype=torch.int8,
        )

    def test_empty_batch_does_not_launch(self):
        with patch.object(ops, "_kernels") as kernels:
            out = ops.dense_w8a8(
                torch.empty(0, 64, dtype=torch.int8), None, torch.empty(0, 1),
                torch.ones(128, 1), torch.bfloat16,
            )
            self.assertEqual(out.shape, (0, 128))
            kernels.assert_not_called()


@unittest.skipUnless(
    torch.version.hip and torch.cuda.is_available() and importlib.util.find_spec("humming"),
    "requires Humming with HIP PyTorch and an HCU",
)
class TestHummingDevice(unittest.TestCase):
    def setUp(self):
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        if arch not in ("gfx936", "gfx938"):
            self.skipTest("requires gfx936 or gfx938")
        self.rng = torch.Generator(device="cuda").manual_seed(4242)

    def _random(self, shape, bits):
        limit = 1 << (bits - 1)
        return torch.randint(-limit, limit, shape, dtype=torch.int8, device="cuda", generator=self.rng)

    def _capture(self, run):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
            run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = run()
        return graph, output

    def test_dense_graph(self):
        for n, k in [(640, 6144), (6144, 3072)]:
            w = self._random((n, k), 8)
            ws = torch.full((n, 1), 1 / 128, device="cuda")
            x = self._random((72, k), 8)
            xs = torch.full((72, 1), 1 / 32, device="cuda")
            packed, scale = ops.pack_w8a8(w, ws)
            graph, output = self._capture(
                partial(ops.dense_w8a8, x, packed, xs, scale, torch.bfloat16)
            )
            for _ in range(2):
                x.copy_(self._random(x.shape, 8))
                graph.replay()
                expected = ((x.float() @ w.float().t()) * xs * ws.t()).bfloat16()
                torch.testing.assert_close(output, expected, atol=0, rtol=0)
