# SPDX-License-Identifier: Apache-2.0
"""Run only on CPU under the Triton interpreter (TRITON_INTERPRET=1)."""

import os

import torch

from kv_frames import _packed_main, _packed_window, fill_main
from masked import _store_key

assert os.environ["TRITON_INTERPRET"] == "1" and not torch.cuda.is_initialized()
torch.manual_seed(508)


def kv_check(m, active):
    prefix, steps, page = 16, 4, 4
    local = torch.tensor([active], dtype=torch.int32)
    pos = torch.tensor([1], dtype=torch.long)
    # Use sentinel bytes for unused slots. No invalid host memory is exposed
    # even if a later kernel regression accidentally reads an inactive row.
    host = torch.randint(1, 255, (m, prefix, 576), dtype=torch.uint8)
    tail = torch.randint(1, 255, (m, steps, 576), dtype=torch.uint8)
    frames = torch.randint(1, 255, (2, m, page + 128, 576), dtype=torch.uint8)
    sel = torch.tensor([[prefix + 1, 1, 2, 3]] * m, dtype=torch.long)
    match = torch.tensor([[-1, -1, 0, -1]] * m, dtype=torch.int32)
    reference = torch.stack([tail[:, 1], host[:, 1], frames[0, :, 0], host[:, 3]], 1)
    reference[active:].zero_()
    params = (prefix, steps, page + 128, m, page)
    fill_main[(page, m)](host, tail, sel, match, frames, pos, local, *params, False, True)
    assert torch.equal(frames[1, :, :page], reference)
    for variants in ([(False, False)], [(True, False), (False, True)]):
        frames[1].fill_(90)
        for flags in variants:
            _packed_main[(1, m)](
                host.view(torch.int32),
                tail.view(torch.int32),
                sel,
                match,
                frames.view(torch.int32),
                pos,
                local,
                *params,
                *flags,
            )
        assert torch.equal(frames[1, :, :page], reference)
    win = torch.randint(1, 255, (m, 128, 576), dtype=torch.uint8)
    order = (torch.arange(128) + 19) % 128
    _packed_window[(32, m)](win.view(torch.int32), order, frames.view(torch.int32), pos, local, m, page)
    assert torch.equal(frames[1, :active, page:], win[:active, order])
    assert not frames[1, active:, page:].any()
    keys = torch.zeros((m, prefix, 128), dtype=torch.int16)
    key = torch.randint(1, 32760, (m, 128), dtype=torch.int16)
    _store_key[(m,)](key, keys, pos, local, prefix)
    assert torch.equal(keys[:active, 1], key[:active]) and not keys[active:].any()


for m, n in [(1, 0), (1, 1), (3, 1), (8, 7), (16, 15), (16, 10), (16, 0), (16, 16)]:
    kv_check(m, n)
    print(f"CPU KV width={m} active={n} PASS", flush=True)
assert not torch.cuda.is_initialized()
print("PASS CPU masked KV kernels")
