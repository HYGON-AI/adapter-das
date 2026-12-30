# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

import torch

from hcu_adapter.kernels import humming_megamoe_dtk as ops


class TestNativeMegaMoE(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(
            os.environ, SGLANG_MOE_BACKEND="humming_native", HCU_DISABLE_OPS=""
        ))
        self.world = stack.enter_context(patch("torch.distributed.get_world_size", return_value=8))
        self.capture = stack.enter_context(patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ))
        stack.enter_context(patch.object(torch.cuda, "current_device", return_value=0))
        self.native = Mock()
        stack.enter_context(patch.object(ops, "_native", return_value=self.native))
        self.addCleanup(ops.close_runners)
        self.group, self.cpu = object(), object()
        self.w13, self.w2 = (object(), object()), (object(), object())

    def build(self, role="decode", capacity=128):
        return ops.build_runner(
            group=self.group, control_group=self.cpu, role=role, capacity=capacity,
            activation_limit=7.0, activation_alpha=1.702, activation_beta=1.0,
        )

    @staticmethod
    def inputs(rows):
        return (
            torch.empty((rows, 6144), dtype=torch.bfloat16),
            torch.zeros((rows, 4), dtype=torch.int32),
            torch.full((rows, 4), 0.5),
        )

    def test_disabled_before_native_import(self):
        for env in ({"SGLANG_MOE_BACKEND": ""}, {"HCU_DISABLE_OPS": "humming_megamoe"}):
            with patch.dict(os.environ, env):
                self.assertFalse(ops.enabled())
                with self.assertRaisesRegex(RuntimeError, "enabled"):
                    self.build()
                with self.assertRaisesRegex(RuntimeError, "enabled"):
                    ops.pack_w4a8(None, None)
        ops._native.assert_not_called()

    def test_pack_delegates_raw_scale_once(self):
        for width in (3072, 1536):
            raw = torch.empty((16, 6144, width), dtype=torch.int8, device="meta")
            scale = torch.empty((16, 6144, 1), device="meta")
            pack = self.native.prepare_slimquant_w4a8_n32
            self.assertIs(ops.pack_w4a8(raw, scale), pack.return_value)
            self.assertIs(pack.call_args.args[0], raw)
            self.assertIs(pack.call_args.args[1], scale)
        self.assertEqual(pack.call_count, 2)
        with self.assertRaises(ValueError):
            ops.pack_w4a8(raw, scale[0])
        with self.assertRaises(ValueError):
            ops.pack_w4a8(raw[..., :124], scale)
        self.assertEqual(pack.call_count, 2)

    def test_reuse_and_teardown(self):
        runner = self.build()
        self.assertIs(self.build(), runner)
        build = self.native.HummingMegaMoEDecodeWorkspace
        build.assert_called_once_with(
            self.group, torch.device("cuda:0"), control_group=self.cpu,
            num_experts=128, topk=4, hidden=6144, inter=3072, capacity=128,
            activation_clamp_mode="swigluoai", activation_alpha=1.702, activation_beta=1.0,
        )
        self.assertIsNot(runner, self.build("prefill", 4096))
        ops.close_runners()
        ops.close_runners()
        build.return_value.close.assert_called_once_with(collective=True)
        self.native.HummingMegaMoEPrefillWorkspace.return_value.close.assert_called_once_with(
            collective=True
        )
        with self.assertRaisesRegex(RuntimeError, "closed"):
            runner(*self.inputs(1), self.w13, self.w2)
        self.assertIsNot(runner, self.build())

    def test_reject_bad_capacity_group_and_capture(self):
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.build(capacity=129)
        self.world.return_value = 4
        with self.assertRaisesRegex(ValueError, "EP8"):
            self.build()
        self.world.return_value = 8
        self.capture.return_value = True
        with self.assertRaisesRegex(RuntimeError, "capture"):
            self.build()
        ops._native.assert_not_called()

    def test_prefill_native_chunking_and_fused_shared(self):
        runner = self.build("prefill", 4096)
        x, ids, weights = self.inputs(3)
        shared = torch.ones_like(x)
        result = runner(
            x, ids, weights, self.w13, self.w2, shared_out=shared, global_max_tokens=5000
        )
        forward = self.native.HummingMegaMoEPrefillWorkspace.return_value.forward
        self.assertIs(result, forward.return_value)
        forward.assert_called_once_with(
            None, None, ids, weights, self.w13, self.w2, x_bf16=x, shared_out=shared,
            routed_scale=1.0, activation_limit=7.0, global_max_tokens=5000,
        )
        runner(self.inputs(0)[0], None, None, self.w13, self.w2)
        self.assertEqual(forward.call_args.args[2].shape, (0, 4))
        self.assertIsNone(forward.call_args.kwargs["global_max_tokens"])
        with self.assertRaises(ValueError):
            runner(x, ids, weights, self.w13, self.w2, global_max_tokens=torch.tensor(3))

    def test_decode_capture_and_idle_rounds(self):
        runner = self.build()
        forward = self.native.HummingMegaMoEDecodeWorkspace.return_value.forward
        x, ids, weights = self.inputs(15)
        self.capture.return_value = True
        result = runner(x, ids, weights, self.w13, self.w2)
        self.assertIs(result, forward.return_value)
        forward.assert_called_once_with(
            x, ids, weights, self.w13, self.w2, shared_out=None,
            routed_scale=1.0, activation_limit=7.0,
        )
        rows = []

        def run_chunk(x, ids, weights, w13, w2, *, out, shared_out, routed_scale, activation_limit):
            rows.append(len(x))
            self.assertEqual(len(ids), len(x))
            self.assertEqual(len(weights), len(x))
            self.assertEqual((routed_scale, activation_limit), (1.0, 7.0))
            out.copy_(shared_out if shared_out is not None else x)

        forward.side_effect = run_chunk
        inputs = self.inputs(129)
        shared = torch.arange(129, dtype=torch.bfloat16)[:, None].expand_as(inputs[0])
        result = runner(*inputs, self.w13, self.w2, rounds=3, shared_out=shared)
        self.assertTrue(torch.equal(result, shared))
        self.assertEqual(rows, [128, 1, 0])
        result = runner(self.inputs(0)[0], None, None, self.w13, self.w2, rounds=3)
        self.assertEqual(result.shape, (0, 6144))
        self.assertEqual(rows[-3:], [0, 0, 0])
        with self.assertRaises(ValueError):
            runner(*inputs, self.w13, self.w2)
        with self.assertRaises(ValueError):
            runner(x, None, None, self.w13, self.w2)
