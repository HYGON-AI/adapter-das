# SPDX-License-Identifier: Apache-2.0
"""CPU-only. Use vLLM's actual partitioning and stop before model execution."""

import contextlib
import io
import unittest
from types import SimpleNamespace as NS

import numpy as np
import torch
from hcu_adapter.features.glm54.pcp_forward import PCPForward
from hcu_vllm_das.parallel import glm54_c4 as c4
from vllm.v1.worker.gpu.pcp_manager import PCPManager


class BeforeCompute(Exception):
    pass


class Text:
    def __init__(self, rank):
        self.rank = rank

    def __call__(self, *args, **kwargs):
        raise BeforeCompute()


def probe(rank, start, count, shared=True, mls=False):
    m = PCPManager.__new__(PCPManager)
    m.pcp_world_size = 8
    m.shard_decode_requests = True
    m.dcp_world_size = 1
    m.pcp_rank = rank
    lengths = np.array([16384] * count)
    offsets = np.array([0, *lengths.cumsum()])
    flags = np.array([True] * count)
    m._global_batch = NS(
        num_tokens=count * 16384,
        idx_mapping_np=np.arange(count),
        num_scheduled_tokens=lengths,
        num_computed_tokens_np=np.broadcast_to(start, (count,)),
        has_prefill=True,
        is_prefilling_np=flags,
        query_start_loc_np=offsets,
    )
    m._hidden_restore_idx = torch.arange(16384 * count)
    m._global_batch_slot_mappings = torch.arange(16384 * count)[None]
    starts = m.global_batch.num_computed_tokens_np
    cols = (max(starts) + 16384) // 64
    table = torch.arange(cols).repeat(count, 1)
    for j in range(count):
        table[j, starts[j] // 64 if shared else 0 :] += j * cols
    m._block_tables = NS(block_tables=[NS(gpu=table)])
    segs = m._get_rank_segments(rank, lengths, flags, offsets)
    positions = torch.cat(
        [
            torch.arange(
                s.global_batch_slice.start % 16384,
                s.global_batch_slice.start % 16384 + s.num_tokens,
            )
            + int(starts[s.global_batch_req_idx])
            for s in segs
        ]
    )
    r = PCPForward.__new__(PCPForward)
    r.text = Text(rank)
    r.c4 = c4
    r.ep = NS(mls=object() if mls else None)
    r.block = 64
    r.tiers = True
    r.seen = set()
    r.workspace = (None, None)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r(torch.empty(len(positions), 1), positions, m)
    except BeforeCompute:
        return "optimized" if r.suffix else "fallback"


class TestSuffix(unittest.TestCase):
    def test_rank_consensus(self):
        for args, expected in [
            ((0, 1), "fallback"),
            ((65536, 1), "fallback"),
            ((130048, 1), "fallback"),
            (([131072, 130048], 2), "fallback"),
            ((131072, 1), "optimized"),
            ((131072, 2, False), "fallback"),
            ((131072, 2, True), "optimized"),
            ((131072, 2, True, True), "fallback"),
            ((131072, 3), "optimized"),
        ]:
            with self.subTest(args=args):
                self.assertEqual([probe(rank, *args) for rank in range(8)], [expected] * 8)

    def test_bad_partition_rejected(self):
        runner = PCPForward.__new__(PCPForward)
        runner.c4, runner.real, runner.common = c4, 2048, 131072
        batch = NS(has_prefill=True, num_tokens=16384, num_scheduled_tokens=[16384],
                   is_prefilling_np=[True], num_computed_tokens_np=[131072])
        with self.assertRaisesRegex(RuntimeError, "partition"):
            runner._full_suffix(batch, [NS(num_tokens=1024, global_batch_req_idx=1)] * 2, 2048)


if __name__ == "__main__":
    unittest.main()
