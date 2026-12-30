# SPDX-License-Identifier: Apache-2.0
"""Exercise the native DP write order and the actual dense Triton gather on CPU."""
from types import SimpleNamespace as NS

import pytest
import torch
from triton.runtime.interpreter import InterpretedFunction

from hcu_adapter.features.glm54 import online_kv
from hcu_adapter.features.glm54.native_dp import LocalBucket


@pytest.mark.parametrize("start,owners", [
    (16, [0, 0, 0, 0]),
    (126, [0, 1, 0, 1, 0, 1, 0, 1, -1, -1, -1, -1]),
    (2044, [0, 0, 0, 0]),
])
def test_dense_mtp_causal_kv(monkeypatch, start, owners):
    # Interpret only this kernel. Switching all of vLLM to interpreter mode
    # would also affect unrelated GPU tests in the same process.
    gather = online_kv._gather_blocks
    if not isinstance(gather, InterpretedFunction):
        monkeypatch.setattr(online_kv, "_gather_blocks", InterpretedFunction(gather.fn))
    width = len(owners)
    block, capacity = 16, 4096
    # Reverse physical page order and give each request its own pages.
    pages = torch.arange(255, -1, -1, dtype=torch.int32).view(2, 128)
    table = pages[torch.tensor(owners).clamp_min(0)]
    positions = torch.tensor([start + owners[:i].count(o) if o >= 0 else -1
                              for i, o in enumerate(owners)])
    slots = torch.tensor([int(pages[o, p // block]) * block + p % block if o >= 0 else -1
                          for o, p in zip(owners, positions.tolist())])
    banks = {s: NS(data=torch.full((capacity + width, 576), v, dtype=torch.uint8))
             for s, v in ((0, 99), (26, 97), (54, 98))}
    bucket = object.__new__(LocalBucket)
    bucket.runner = NS(block=block, limit=2048, sparse_dp=False, mtp=True, hs=None,
                       kv_page=banks.__getitem__)
    bucket.width, bucket.capacity = width, capacity
    bucket.rows = torch.empty(width, 2048, dtype=torch.long)
    bucket.hidden = torch.zeros(width, 1)
    bucket.position = torch.empty_like(positions)
    bucket.local_live = torch.empty(1, dtype=torch.int32)
    bucket.padding = torch.arange(capacity, capacity + width)
    bucket.kv = online_kv.StepKV(list(banks.values()), width, "cpu")

    def verify():
        for slot in (0, 26, 54):
            main = banks[26 if slot == 54 else slot]
            tail = banks[54] if slot == 54 else None
            actual = bucket.read_kv(main, tail, slot)
            for i, owner in enumerate(owners):
                if owner < 0:
                    continue
                p = positions[i].item()
                prior = [j for j in range(i + 1) if owners[j] == owner]
                expected = torch.full((p + 1, 576), 99 if slot == 0 else 97, dtype=torch.uint8)
                expected[start:] = bucket.kv.current[prior, 26 if tail else slot]
                if tail:
                    window = torch.full_like(expected, 98)
                    window[start:] = bucket.kv.current[prior, slot]
                    expected = torch.cat((expected, window[-128:]))
                torch.testing.assert_close(actual[i, :len(expected)], expected)

    bucket._step = verify
    # Reject the proposals, then overwrite the same slots with different KV.
    for base in (10, 50):
        for slot, offset in ((0, 0), (26, 10), (54, 20)):
            bucket.kv.current[:, slot] = torch.arange(width)[:, None] + base + offset
        bucket.forward(bucket.hidden, positions, table, slots)
        for slot, bank in banks.items():
            assert torch.equal(bank.data[bucket.write], bucket.kv.current[:, slot])
