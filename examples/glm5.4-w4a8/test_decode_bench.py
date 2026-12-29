# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace as NS

import torch
from hcu_adapter.features.glm54.decode_bench import clear_blocks
from hcu_adapter.features.glm54.ifb_config import fake_decode
from hcu_adapter.features.glm54.serving import native_widths


class TestBench(unittest.TestCase):
    def test_selected_noncontiguous_blocks(self):
        for packed in (True, False):
            width = 576 if packed else 640
            cache = torch.full((7, 1, 16, 320), 1, dtype=torch.bfloat16)
            keys = torch.ones(7 * 16 + 1, 128, dtype=torch.bfloat16)
            old = cache.clone()
            clear_blocks(cache, keys, torch.tensor([6, 1]), packed)
            for i in range(7):
                span = slice(i * width * 16, (i + 1) * width * 16)
                raw = cache.view(torch.uint8).flatten()[span]
                if i in (1, 6):
                    self.assertFalse(raw.any())
                else:
                    self.assertTrue(torch.equal(raw, old.view(torch.uint8).flatten()[span]))
                self.assertTrue((keys[i * 16:(i + 1) * 16] == int(i not in (1, 6))).all())
            self.assertTrue(keys[-1].all())
            self.assertTrue(torch.equal(cache.flatten()[width * 56:], old.flatten()[width * 56:]))

    def test_truncated(self):
        cache = torch.ones(7, 1, 16, 320, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            clear_blocks(cache, torch.ones(111, 128), torch.tensor([1]), True)

    def test_method(self):
        cfg = NS(load_config=NS(load_format="glm54_ipc"))
        self.assertEqual(native_widths(4, False), [1, 2, 4])
        cfg.speculative_config = NS(method="mtp")
        self.assertEqual(native_widths(4, True), [4, 8, 12, 16])
        with self.assertRaises(ValueError):
            native_widths(5, True)
        cfg.kv_transfer_config = NS(kv_connector="Glm54DecodeBenchConnector")
        self.assertFalse(fake_decode(cfg))
        cfg.kv_transfer_config.kv_connector_module_path = "hcu_adapter.features.glm54.decode_bench"
        self.assertTrue(fake_decode(cfg))

    def test_shortened_mtp_tail_and_idle_rank(self):
        from hcu_adapter.features.glm54.native_dp import NativeDP, verification_owners

        groups = [[(1, 15), (3, 0)], [], [(2, 1)]]
        owners = verification_owners(groups)
        self.assertEqual(owners, [[0, 1, 1, 1], [], [0, 0]])
        for rank, ids in enumerate(owners):
            def forward(x, positions, table, write):
                self.assertEqual(table[:, 0].tolist(), [10 + i for i in ids] + [0] * (4 - len(ids)))
                self.assertEqual(write.tolist(), list(range(len(ids))) + [-1] * (4 - len(ids)))
                return x
            bucket = NS(runner=NS(), forward=forward)
            r = NS(rank=rank, widths=[4, 8], online_graph=NS(graphs={4: bucket}))
            x = torch.ones(4, 2)
            meta = NS(block_table=torch.tensor([[10], [11]])) if ids else None
            output = NativeDP.single_step(r, x, torch.arange(4), meta, torch.arange(4),
                                          torch.arange(len(ids)), owners)
            self.assertTrue(torch.equal(output, x[:len(ids)]))
