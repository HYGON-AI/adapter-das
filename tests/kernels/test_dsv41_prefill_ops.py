# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Equivalence checks for the optional DSV4.1 prefill paths."""
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(autouse=True)
def _enable_prefill_providers(monkeypatch):
    # Exercise eligible kernels even when the parent process requests rollback.
    # Master-off coverage lives in tests/test_prefill_top512_dispatch.py.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")


def test_cpu_metadata_and_query_decline():
    from hcu_adapter.kernels import dsv41_prefill_ops_triton as ops

    x = torch.zeros(1, dtype=torch.int32)
    chunk = SimpleNamespace(token_to_seq=x, cu_seq_lens=x, block_table=x[:, None], total_seq_lens=1)
    assert ops.slots_for_prefill(chunk, x.device, 64) is None
    q = torch.zeros((128, 32, 128), dtype=torch.bfloat16)
    assert ops.rotate_prefill(q, x, q) is None


gfx938 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or getattr(torch.cuda.get_device_properties(0), 'gcnArchName', '').split(':')[0] != 'gfx938',
    reason='requires gfx938',
)


@gfx938
@pytest.mark.parametrize('page', [16, 32, 64, 128])
def test_slots_page_boundaries_and_padded_table(page):
    from hcu_adapter.kernels.dsv41_prefill_ops_triton import slots_for_prefill

    lengths = [1, page, page * 2 + 1, 259]
    offsets = torch.tensor([0] + lengths, device='cuda').cumsum(0).int()
    request = torch.repeat_interleave(torch.arange(4), torch.tensor(lengths)).to('cuda')
    table = torch.arange(4 * 24, device='cuda', dtype=torch.int32).view(4, 24)[:, :-2]
    chunk = SimpleNamespace(token_to_seq=request, cu_seq_lens=offsets, block_table=table,
                            total_seq_lens=sum(lengths))
    local = torch.arange(sum(lengths), device='cuda') - offsets[request]
    expected = table[request, local // page].long() * page + local % page
    slots = slots_for_prefill(chunk, table.device, page)
    assert slots.dtype == expected.dtype and torch.equal(slots, expected)
    assert slots_for_prefill(chunk, table.device, 48) is None


@gfx938
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_rope_preserves_prefix_and_rounding(dtype):
    from hcu_adapter.kernels.dsv41_prefill_ops_triton import rotate_prefill

    q = torch.randn((257, 32, 128), dtype=torch.bfloat16, device='cuda')
    positions = torch.arange(256, -1, -1, device='cuda', dtype=torch.int32)
    rope = torch.randn((257, 64), dtype=dtype, device='cuda')
    cos, sin = rope[positions.long()].float().unsqueeze(1).chunk(2, dim=-1)
    even, odd = q[..., 64::2].float(), q[..., 65::2].float()
    expected = q.clone()
    expected[..., 64::2] = even * cos - odd * sin
    expected[..., 65::2] = odd * cos + even * sin
    result = rotate_prefill(q, positions, rope)
    assert result.dtype == q.dtype and torch.equal(result, expected)
    assert rotate_prefill(q[:127], positions[:127], rope) is None
    assert rotate_prefill(q, positions, rope[:, ::2]) is None


@gfx938
def test_wide_top512_direct_and_strided_output(monkeypatch):
    from hcu_adapter.kernels import indexer_prefill_wide_topk_triton as wide

    rows, width = 128, 32772
    logits = torch.randn((rows, width + 4), device='cuda')[:, :width]
    logits[::3].round_()
    logits[1::3].fill_(-0.0)
    logits[1::3, ::13] = 0.0
    logits[2::3, ::7] = float('nan')
    starts = torch.full((rows,), 7, device='cuda', dtype=torch.int32)
    ends = torch.full_like(starts, width)
    ends[:4] = starts[:4] + torch.tensor([0, 1, 512, 513], device='cuda')
    cols = torch.arange(width, device='cuda')
    logits.masked_fill_((cols < starts[:, None]) | (cols >= ends[:, None]), -float('inf'))
    ref = torch.empty((rows, 512), device='cuda', dtype=torch.int32)
    monkeypatch.delenv('HCU_DSV41_PREFILL_TOP512', raising=False)
    assert wide.select_wide_prefill_topk(logits, starts, ends, ref)
    monkeypatch.setenv('HCU_DSV41_PREFILL_TOP512', '1')
    out = torch.empty_like(ref)
    with monkeypatch.context() as direct:
        direct.setattr(wide, 'finish_topk', lambda *args: pytest.fail('unexpected fallback'))
        assert wide.select_wide_prefill_topk(logits, starts, ends, out)
    assert torch.equal(out, ref)
    strided = torch.empty((rows, 1024), device='cuda', dtype=torch.int32)[:, ::2]
    assert wide.select_wide_prefill_topk(logits, starts, ends, strided)
    assert torch.equal(strided, ref)


@gfx938
@pytest.mark.parametrize('field', ['starts', 'lengths'])
def test_top512_preserves_overlapping_metadata(monkeypatch, field):
    from hcu_adapter.kernels import indexer_prefill_wide_topk_triton as wide

    rows, width = 128, 32772
    out = torch.empty((rows, 512), device='cuda', dtype=torch.int32)
    starts = torch.arange(rows, device='cuda', dtype=torch.int32)
    lengths = starts + 513
    lengths[::2] -= 2
    cols = torch.arange(width, device='cuda')
    logits = torch.randn((rows, width), device='cuda')
    logits.masked_fill_((cols < starts[:, None]) | (cols >= lengths[:, None]), -float('inf'))
    ref = torch.empty_like(out)
    monkeypatch.delenv('HCU_DSV41_PREFILL_TOP512', raising=False)
    assert wide.select_wide_prefill_topk(logits, starts, lengths, ref)
    alias = out[0, 17:17 + rows]
    if field == 'starts':
        starts = alias.copy_(starts)
    else:
        lengths = alias.copy_(lengths)
    monkeypatch.setenv('HCU_DSV41_PREFILL_TOP512', '1')
    monkeypatch.setattr(wide, '_emit512', None)
    assert wide.select_wide_prefill_topk(logits, starts, lengths, out)
    assert torch.equal(out, ref)


@gfx938
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires a second device')
def test_top512_uses_logits_device_and_restores_caller(monkeypatch):
    from hcu_adapter.kernels import indexer_prefill_wide_topk_triton as wide

    if getattr(torch.cuda.get_device_properties(1), 'gcnArchName', '').split(':')[0] != 'gfx938':
        pytest.skip('requires gfx938 on device 1')
    with torch.cuda.device(1):
        logits = torch.randn((128, 32772), device='cuda')
        starts = torch.zeros(128, device='cuda', dtype=torch.int32)
        lengths = torch.full_like(starts, logits.shape[1])
        ref = torch.empty((128, 512), device='cuda', dtype=torch.int32)
        monkeypatch.delenv('HCU_DSV41_PREFILL_TOP512', raising=False)
        assert wide.select_wide_prefill_topk(logits, starts, lengths, ref)
    with torch.cuda.device(0):
        out = torch.empty_like(ref)
        monkeypatch.setenv('HCU_DSV41_PREFILL_TOP512', '1')
        assert wide.select_wide_prefill_topk(logits, starts, lengths, out)
        assert torch.cuda.current_device() == 0
        assert torch.equal(out, ref)
