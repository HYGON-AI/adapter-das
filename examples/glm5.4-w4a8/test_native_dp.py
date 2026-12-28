# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for native DP8, run in the vLLM 0.33 environment."""
import unittest
from dataclasses import make_dataclass, replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hcu_adapter.features.glm54 import dp_sparse
from hcu_adapter.features.glm54.ipc_loader import GlmIpcLoader, producer_key
from hcu_adapter.features.glm54.native_dp import LocalBucket, PromptLayout, prompt_batches, prompt_waves


class NativeDPTest(unittest.TestCase):
    def test_ipc_only(self):
        for opts in (None, {}, {"fallback": False}):
            loader = GlmIpcLoader(SimpleNamespace(model_loader_extra_config=opts))
            self.assertFalse(loader.fallback)
        with self.assertRaises(ValueError):
            GlmIpcLoader(SimpleNamespace(model_loader_extra_config={"fallback": True}))

    def test_producer_identity(self):
        attrs = dict(tp_size=1, tp_rank=0, dp_size=8, dp_rank=0, pp_size=1, pp_rank=0,
                     is_draft=False, model_arch="GlmLoopForConditionalGeneration",
                     enable_expert_parallel=True, revision="keep", device_uuid="gpu")
        key = make_dataclass("Key", attrs.keys(), frozen=True)(**attrs)
        for rank in range(8):
            self.assertEqual(producer_key(replace(key, dp_rank=rank), rank),
                             replace(key, tp_rank=rank, tp_size=8, dp_size=1))
        for field, value in dict(dp_size=1, dp_rank=1, tp_size=8, tp_rank=1, pp_size=2,
                                 enable_expert_parallel=False, is_draft=True, model_arch="other").items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                producer_key(replace(key, **{field: value}), 0)

    def test_private_padding_and_block_table(self):
        bucket = object.__new__(LocalBucket)
        bucket.runner = SimpleNamespace(block=4, limit=4096, sparse_dp=True)
        bucket.width, bucket.capacity = 2, 16
        bucket.rows = torch.empty(2, 2048, dtype=torch.long)
        bucket.hidden = torch.empty(2, 1)
        bucket.position = torch.empty(2, dtype=torch.long)
        bucket.local_live = torch.empty(1, dtype=torch.int32)
        bucket.padding = torch.arange(16, 32)
        table = torch.tensor([[3, 1], [-1, -1]], dtype=torch.int32)
        with patch.object(bucket, "_step", return_value=None):
            bucket.forward(torch.ones(2, 1), torch.tensor([5, -1]), table, torch.tensor([5, -1]))
        self.assertEqual(bucket.local_live.item(), 1)
        self.assertEqual(bucket.write.tolist(), [5, 17])
        self.assertEqual(bucket.rows[0, :6].tolist(), [12, 13, 14, 15, 4, 5])
        self.assertTrue((bucket.rows[1] == 17).all())
        self.assertTrue((bucket.window[1] == 17).all())
        self.assertTrue((bucket.table[1] == 0).all())

    def test_sparse_position_beyond_dense_bank(self):
        bucket = object.__new__(LocalBucket)
        bucket.runner = SimpleNamespace(block=16, limit=4096, sparse_dp=True)
        bucket.width, bucket.capacity = 1, 4096
        bucket.rows = torch.empty(1, 2048, dtype=torch.long)
        bucket.hidden = torch.empty(1, 1)
        bucket.position = torch.empty(1, dtype=torch.long)
        bucket.local_live = torch.empty(1, dtype=torch.int32)
        bucket.padding = torch.arange(4096, 4104)
        table = torch.arange(256, dtype=torch.int32)[None]
        with patch.object(bucket, "_step", return_value=None):
            bucket.forward(torch.ones(1, 1), torch.tensor([2065]), table, torch.tensor([2065]))
        self.assertEqual(bucket.rows[0, -1].item(), 2047)
        self.assertEqual(bucket.window[0, -1].item(), 2065)
        self.assertEqual(bucket.write.item(), 2065)

    def test_mixed_cache_tail_and_idle_ranks(self):
        groups = [[129, 16, 17], [1, 2], [], [], [2065], [], [32], []]
        prefix, tail, decode = prompt_waves(groups, 16)
        self.assertEqual(prefix[0], [(0, 0, 128), (2, 145, 161)])
        self.assertEqual(tail[0], [(1, 129, 145)])
        self.assertEqual(decode[0], [(0, 128, 129), (2, 161, 162)])
        self.assertEqual(decode[4], [(0, 2064, 2065)])
        for rank, lengths in enumerate(groups):
            indices = [i for wave in (prefix, tail, decode) for _, a, b in wave[rank] for i in range(a, b)]
            self.assertEqual(sorted(indices), list(range(sum(lengths))))

    def test_bounded_last_block_batches(self):
        groups = [[16] * 16, [1], [], [], [], [], [], [3]]
        first, second, decode = list(prompt_batches(groups, 16))
        self.assertFalse(first[0] or second[0])
        self.assertTrue(decode[0])
        self.assertEqual(len(first[1][0]), 8)
        self.assertEqual(second[1][0][0], (8, 128, 144))
        self.assertEqual(first[1][7], [(0, 0, 3)])
        self.assertEqual(second[1][7], [])

    def test_ragged_prompt_reduction(self):
        groups = [[], [9], [], [1, 2], [], [], [8, 2], []]
        plans = [PromptLayout(groups, rank, "cpu") for rank in range(8)]
        plan = plans[0]
        self.assertEqual(plan.width, 10)
        self.assertEqual(plan.stride, 6)
        self.assertEqual(len(plan.live), 22)
        self.assertEqual(len(plan.dest.unique()), 22)
        self.assertEqual(plan.dest[:9].tolist(), [0, 1, 6, 7, 12, 13, 18, 19, 24])
        self.assertEqual(plan.live[9:12].tolist(), [30, 31, 32])
        torch.testing.assert_close(torch.cat([p.owned for p in plans]), plan.dest)
        self.assertEqual(plans[4].owned.numel(), 0)

    def test_swa_after_selected_history(self):
        main = SimpleNamespace(data=torch.arange(4096).view(-1, 1).expand(-1, 576))
        tail = SimpleNamespace(data=main.data + 5000)
        ids = torch.arange(2048)[None].repeat(2, 1)
        last = torch.stack([torch.arange(128), torch.arange(3968, 4096)])
        out = dp_sparse.read(main, tail, ids, last, torch.tensor([1, 4095]))
        self.assertEqual(out[0, :4, 0].tolist(), [0, 1, 5000, 5001])
        self.assertEqual(out[1, 2047:2050, 0].tolist(), [2047, 8968, 8969])
        self.assertEqual(out[1, -1, 0].item(), 9095)
