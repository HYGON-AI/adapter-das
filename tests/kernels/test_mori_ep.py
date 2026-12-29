# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hcu_adapter.kernels.mori_ep import EpShape, MoriLowLatency, MoriNormal


class TestMoriEP(unittest.TestCase):
    def setUp(self):
        self.group = SimpleNamespace(
            rank_in_group=1, world_size=8, broadcast_object=Mock(return_value="ep_uid")
        )
        self.shape = EpShape(6144, 4, 128, 128)
        self.comm = Mock()
        self.info = dict(rank=1, world_size=8, lsa_rank=1, lsa_size=8)
        self.comm.get_info.return_value = self.info
        self.cco = Mock()
        self.cco.init.return_value = self.comm
        self.op = Mock()
        self.construct = Mock(return_value=self.op)
        self.plan = Mock()
        self.plan.describe.return_value = {"arenaBytes": 4096}
        self.cuda = Mock()
        self.cuda.is_current_stream_capturing.return_value = False
        modules = {
            "torch": SimpleNamespace(cuda=self.cuda, bfloat16="bf16"),
            "mori.cco": SimpleNamespace(Communicator=self.cco),
            "mori.ops.dispatch_combine_v2": SimpleNamespace(
                EpLowLatencyConfig=SimpleNamespace, EpLowLatencyOp=self.construct,
                EpDispatchCombineConfig=SimpleNamespace, EpDispatchCombineOp=self.construct,
            ),
            "mori.ops.dispatch_combine_v2.ep_plans": SimpleNamespace(
                EpLowLatencyDispatchPlan=self.plan,
            ),
        }
        modules_patch = patch.dict(sys.modules, modules)
        modules_patch.start()
        self.addCleanup(modules_patch.stop)

    def test_ordered_ep_group_and_int8_transport(self):
        ll = MoriLowLatency(self.group, self.shape)
        self.group.broadcast_object.assert_called_once_with(None, src=0)
        self.cco.init.assert_called_once_with(8, 1, "ep_uid", 4096 + (512 << 20))
        cfg, _ = self.construct.call_args.args
        self.assertEqual(cfg.num_experts_per_rank, 16)
        self.assertEqual(cfg.num_experts_per_token, 4)
        self.op.low_latency_dispatch.return_value = (("x", "s"), "counts", "route")
        _, _, handle = ll.dispatch("input", "ids", "weights")
        self.op.low_latency_dispatch.assert_called_once_with(
            "input", "ids", "weights", 128, 128,
            quant_type=1, quant_group_size=0, fp8_round_scale=False,
        )
        ll.combine("expert", "ids", "weights", handle)
        self.op.low_latency_combine.assert_called_once_with("expert", "ids", "weights", "route")
        ll.close()
        ll.close()
        self.op.close.assert_called_once()
        self.comm.destroy.assert_called_once()

    def test_split_order(self):
        calls = []
        for leg in ("dispatch", "combine"):
            for part in ("send", "recv"):
                name = f"low_latency_{leg}_{part}"
                getattr(self.op, name).side_effect = lambda *a, n=name, **kw: calls.append(n)
        ll = MoriLowLatency(self.group, self.shape, split=True)
        ll.dispatch("x", "i", "w", lambda: calls.append("gate_up"))
        ll.combine("y", "i", "w", "h", lambda: calls.append("down"))
        self.assertEqual(calls, [
            "low_latency_dispatch_send", "gate_up", "low_latency_dispatch_recv",
            "low_latency_combine_send", "down", "low_latency_combine_recv",
        ])

    def test_split_domain_rejected_before_allocating(self):
        self.group.world_size = 16
        self.info["world_size"] = 16
        with self.assertRaisesRegex(RuntimeError, "LSA"):
            MoriLowLatency(self.group, self.shape)
        self.construct.assert_not_called()
        self.comm.destroy.assert_called_once()

    def test_alignment_and_capture_checks_before_collectives(self):
        with self.assertRaises(ValueError):
            MoriLowLatency(self.group, EpShape(6000, 4, 128, 128))
        self.cuda.is_current_stream_capturing.return_value = True
        with self.assertRaisesRegex(RuntimeError, "capture"):
            MoriLowLatency(self.group, self.shape)
        self.cco.init.assert_not_called()

    def test_normal_internode_uses_cco_topology_and_fixed_kernel(self):
        self.group.world_size = 16
        self.group.rank_in_group = 9
        self.info.update(rank=9, world_size=16)
        engine = MoriNormal(self.group, self.shape)
        cfg, comm = self.construct.call_args.args
        self.assertIs(comm, self.comm)
        self.assertEqual(engine.first_expert, 72)
        self.assertEqual(cfg.gpu_per_node, 8)
        self.assertEqual(cfg.internode_kernel, "v2_ll")
        self.assertEqual(cfg.kernel_backend, "hip")
        self.assertEqual(cfg.quant_type, "none")
        self.assertEqual(cfg.num_experts_per_rank, 8)
        x, ids, weights = Mock(dtype="bf16", shape=(128, 6144)), Mock(), Mock()
        with self.assertRaisesRegex(ValueError, "exceed capacity"):
            engine.dispatch(Mock(dtype="bf16", shape=(129, 6144)), ids, weights)
        self.op.dispatch.assert_not_called()
        engine.dispatch(x, ids, weights)
        self.op.dispatch.assert_called_once_with(
            x.contiguous(), weights.float().contiguous(), None, ids.int().contiguous(),
            return_routing=True,
        )
        self.op.combine.return_value = ("out", None)
        self.assertEqual(engine.combine(x, "handle"), "out")
        self.op.combine.assert_called_once_with(x.contiguous(), weights=None, routing="handle")
        engine.close()
        engine.close()
        self.comm.destroy.assert_called_once()

    def test_normal_prefill_and_bad_rank_order(self):
        shape = EpShape(6144, 4, 128, 32768)
        engine = MoriNormal(self.group, shape)
        cfg, _ = self.construct.call_args.args
        self.assertEqual(cfg.internode_kernel, "v2")
        self.assertEqual(cfg.max_num_inp_token_per_rank, 32768)
        with self.assertRaisesRegex(TypeError, "BF16"):
            engine.dispatch(Mock(dtype="int8"), Mock(), Mock())
        engine.close()
        self.info["lsa_rank"] = 0
        with self.assertRaisesRegex(RuntimeError, "LSA"):
            MoriNormal(self.group, shape)
        self.assertEqual(self.comm.destroy.call_count, 2)


@unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1", "Run with TRITON_INTERPRET=1")
class TestMoriPrefillRoutes(unittest.TestCase):
    def test_counts_and_valid_prefix_match_reference(self):
        import torch
        from hcu_adapter.kernels.mori_routes_triton import prefill_routes

        rng = torch.Generator().manual_seed(21)
        for first, experts in ((0, 16), (48, 16), (120, 8)):
            ids = torch.randint(-1, 128, (257, 4), dtype=torch.int32, generator=rng)
            ids[0] = torch.tensor([first, first, first - 1, first + experts])
            ids[1].fill_(-1)
            ids[2].fill_(first + experts - 1)
            for n in (0, 1, 2, 3, 63, 64, 65, 256, 257):
                with self.subTest(first=first, experts=experts, rows=n):
                    data = ids.clone()
                    data[n:].fill_(first)
                    total = torch.tensor([n], dtype=torch.int32)
                    local, stats = prefill_routes(data, total, first, experts)
                    reference = ids[:n].long() - first
                    reference[(reference < 0) | (reference >= experts)] = -1
                    counts = torch.bincount(reference[reference >= 0], minlength=experts)
                    self.assertTrue(torch.equal(local[:n], reference))
                    self.assertEqual(stats.tolist(), [n, *counts.tolist()])
                    self.assertEqual(local.dtype, torch.int64)
                    self.assertEqual(stats.dtype, torch.int32)
                    self.assertEqual(total.item(), n)

    def test_empty_nonlocal_and_full_capacity(self):
        import torch
        from hcu_adapter.kernels.mori_routes_triton import prefill_routes

        total = torch.tensor([0], dtype=torch.int32)
        _, stats = prefill_routes(torch.empty((0, 4), dtype=torch.int32), total, 16, 16)
        self.assertEqual(stats.tolist(), [0] * 17)
        ids = torch.full((34816, 4), 32, dtype=torch.int32)
        ids[-1] = torch.tensor([16, 18, -1, 16])
        local, stats = prefill_routes(ids, total.fill_(len(ids)), 16, 16)
        self.assertEqual(stats.tolist(), [34816, 2, 0, 1] + [0] * 13)
        self.assertTrue((local[:-1] == -1).all())
        self.assertEqual(local[-1].tolist(), [0, 2, -1, 0])
        _, stats = prefill_routes(ids, total.fill_(len(ids) + 1), 16, 16)
        self.assertEqual(stats[0].item(), len(ids) + 1)


if __name__ == "__main__":
    unittest.main()
