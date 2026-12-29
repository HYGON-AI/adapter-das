# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise prefill dispatch without importing Triton or LightOp."""
import ast
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from hcu_adapter.infra import hcu_env


def _load(ns, filename, function):
    source = Path(__file__).resolve().parents[1] / 'hcu_adapter' / 'kernels' / filename
    tree = ast.parse(source.read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == function]
    assert len(tree.body) == 1
    exec(compile(tree, str(source), 'exec'), ns)
    return ns[function]


class _Launch:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        return self.fn


@pytest.mark.parametrize('master', ['0', 'off', None, '1'])
def test_prefill_providers_honor_master_without_plugin(monkeypatch, master):
    if master is None:
        monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS', raising=False)
    else:
        monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', master)
    monkeypatch.setenv('HCU_DSV41_PREFILL_SLOTS', '1')
    monkeypatch.setenv('HCU_DSV41_PREFILL_ROPE', '1')
    device = torch.device('cuda', 0)

    def tensor(shape, dtype=torch.int32):
        t = MagicMock(shape=shape, ndim=len(shape), dtype=dtype, device=device, is_cuda=True)
        t.is_neg.return_value = False
        t.is_contiguous.return_value = True
        t.numel.return_value = shape[0]
        t.stride.return_value = 1
        return t

    api = MagicMock(wraps=torch, int32=torch.int32, int64=torch.int64, bfloat16=torch.bfloat16)
    api.version.hip = 'mock'
    api.cuda.device.return_value = nullcontext()
    api.empty.return_value = api.empty_like.return_value = object()
    slots, rotate = MagicMock(), MagicMock()
    ns = dict(torch=api, hcu_env=hcu_env, triton=MagicMock(), _supported_device=lambda _: True,
              _physical_slots=_Launch(slots), _prefill_rope=_Launch(rotate))
    filename = 'dsv41_prefill_ops_triton.py'
    chunk = SimpleNamespace(token_to_seq=tensor((1,)), cu_seq_lens=tensor((2,)),
                            block_table=tensor((1, 1)), total_seq_lens=1)
    out = _load(ns, filename, 'slots_for_prefill')(chunk, device, 64)
    q = tensor((128, 32, 128), torch.bfloat16)
    rotated = _load(ns, filename, 'rotate_prefill')(q, tensor((128,)), tensor((128, 64), torch.bfloat16))
    allowed = master in (None, '1')
    assert (out is not None) == (rotated is not None) == allowed
    assert slots.call_count == rotate.call_count == int(allowed)


@pytest.mark.parametrize('master, offset, direct', [
    (None, -128, True), (None, -127, False), (None, 0, False), (None, 17, False),
    (None, 128 * 512 - 1, False), (None, 128 * 512, True),
    ('0', -128, False), ('off', -128, False), ('1', -128, True),
])
@pytest.mark.parametrize('field', ['starts', 'lengths'])
def test_metadata_ranges(monkeypatch, field, master, offset, direct):
    rows, width = 128, 32772
    buf = torch.empty(rows * 514, dtype=torch.int32)
    out = buf[rows:-rows].view(rows, 512)
    metadata = buf[rows + offset:2 * rows + offset]
    starts = metadata if field == 'starts' else torch.empty_like(metadata)
    lengths = metadata if field == 'lengths' else torch.empty_like(metadata)
    starts.fill_(7)
    lengths.fill_(width)
    if master is None:
        monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS', raising=False)
    else:
        monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', master)
    monkeypatch.setenv('HCU_DSV41_PREFILL_TOP512', '1')
    monkeypatch.setattr(torch.cuda, 'device', lambda target: nullcontext())
    calls = []

    def finish(*args):
        calls.append('temporary')
        return torch.full_like(out, 11)

    def emit(scores, idx, perm, s, e, dst, **kwargs):
        calls.append('direct')
        dst.fill_(11)

    def read_values(x, idx, values, pitch, **kw):
        calls.append('values')
        values.zero_()

    ns = dict(torch=torch, os=os, hcu_env=hcu_env, select_topk_candidates=lambda *args, **kw: object(),
              _order_wide_top512=_Launch(lambda x, cand, limit, idx, pitch, **kw: idx.zero_()),
              _values512=_Launch(read_values),
              _emit512=_Launch(emit), finish_topk=finish)
    select = _load(ns, 'indexer_prefill_wide_topk_triton.py', 'select_wide_prefill_topk')
    # Exercise the CUDA-only dispatcher using real CPU storage for alias checks.
    data = torch.zeros(rows, width)
    assert not select(data, starts, lengths, out)
    logits = MagicMock(wraps=data, shape=data.shape, ndim=2, device=data.device, is_cuda=True)
    assert select(logits, starts, lengths, out)
    assert calls == (['values', 'direct'] if direct else ['temporary'])
    assert (out == 11).all()


def test_launch_device_and_restoration(monkeypatch):
    monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS', raising=False)
    current, calls = [0], []
    dev = SimpleNamespace(index=1, type='cuda')

    @contextmanager
    def device(target):
        current.append(target.index)
        try:
            yield
        finally:
            current.pop()

    def tensor(shape, dtype, **kwargs):
        t = MagicMock(shape=shape, device=dev, ndim=len(shape), dtype=dtype, is_cuda=True)
        t.stride.side_effect = lambda dim: 1 if dim else shape[1]
        t.is_neg.return_value = False
        t.is_contiguous.return_value = True
        t.data_ptr.return_value = 0 if len(shape) == 1 else 4096
        t.nbytes = 4 * shape[0] * shape[-1] if len(shape) == 2 else 4 * shape[0]
        return t

    def record(name):
        return _Launch(lambda *args, **kw: calls.append((name, current[-1])))

    api = MagicMock(float32='float', int64='long', int32='int')
    api.cuda.device = device
    api.cuda.get_device_properties.return_value.multi_processor_count = 64
    api.empty.side_effect = tensor
    ns = dict(torch=api, os=os, hcu_env=hcu_env, triton=SimpleNamespace(cdiv=lambda x, y: (x + y - 1) // y),
              _supported_device=lambda i: i == 1,
              _topk_live_scores=record('scores'), _order_wide_top512=record('order'),
              _values512=record('values'), _emit512=record('emit'))
    _load(ns, 'indexer_topk_lightop.py', '_validate_candidates_inputs')
    _load(ns, 'indexer_topk_lightop.py', 'select_topk_candidates')
    select = _load(ns, 'indexer_prefill_wide_topk_triton.py', 'select_wide_prefill_topk')
    x = tensor((128, 65536), 'float')
    x.new_empty.return_value.sort.return_value = (tensor((128, 512), 'float'), object())
    s, e = tensor((128,), 'int'), tensor((128,), 'int')
    e.clamp.return_value = e
    provider = SimpleNamespace(topk_transform_ragged_v2=record('native').fn)
    monkeypatch.setitem(sys.modules, 'lightop.fuse_topk_transform', provider)
    monkeypatch.setenv('HCU_DSV41_PREFILL_TOP512', '1')
    assert select(x, s, e, tensor((128, 512), 'int'))
    x.new_empty.return_value.sort.assert_called_once_with(dim=1, descending=True, stable=True)
    assert current == [0]
    assert calls == [(name, 1) for name in ('scores', 'native', 'order', 'values', 'emit')]
