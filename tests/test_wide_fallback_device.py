# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the torch.topk fallback on a non-current device without LightOp."""
from contextlib import contextmanager
import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from test_wide_prefill_topk_device import load


def test_wide_local_topk_fallback_uses_input_device():
    current = [0]
    launches = []
    dev = NS(index=1)

    @contextmanager
    def device(target):
        current.append(target.index)
        try:
            yield
        finally:
            current.pop()

    def tensor(shape, dtype, **kwargs):
        obj = MagicMock(shape=shape, ndim=len(shape), is_cuda=True, device=dev, dtype=dtype)
        obj.is_contiguous.return_value = True
        obj.is_neg.return_value = False
        obj.stride.side_effect = lambda dim: 1 if dim == 1 else shape[1]
        return obj

    torch = MagicMock(float32='float', int32='int', int64='long')
    torch.cuda.device = device
    torch.cuda.current_device.side_effect = lambda: current[-1]
    torch.version.hip = 'mock'
    torch.empty.side_effect = tensor
    torch.full.side_effect = lambda shape, value, **kw: tensor(shape, **kw)
    post = MagicMock()
    post.__getitem__.return_value.side_effect = lambda *args, **kw: launches.append(current[-1])
    ns = dict(torch=torch, _supported_device=lambda index: index == 1, _indexer_topk_post=post)
    load('features/dsv41/v41_fp8_indexer.py', {'local_topk'}, ns)
    load('kernels/indexer_topk_lightop.py',
         {'select_topk', '_validate_candidates_inputs', 'select_topk_candidates'}, ns)
    load('kernels/indexer_prefill_wide_topk_triton.py', {'select_wide_prefill_topk'}, ns)
    load('kernels/indexer_topk_post_triton.py', {'finish_topk'}, ns)
    scores = tensor((2, 65536), 'float')
    scores.topk.return_value = NS(values=tensor((2, 512), 'float'), indices=tensor((2, 512), 'long'))
    starts, ends = tensor((2,), 'int'), tensor((2,), 'int')
    modules = {'lightop.fuse_topk_transform': None}
    for name in ('indexer_topk_lightop', 'indexer_prefill_wide_topk_triton', 'indexer_topk_post_triton'):
        modules['hcu_adapter.kernels.' + name] = NS(**ns)
    with patch.dict(sys.modules, modules):
        ns['local_topk'](scores, starts, ends, 512, prefill=True)
    scores.topk.assert_called_once_with(512, dim=-1)
    assert current == [0]
    assert launches == [1]
