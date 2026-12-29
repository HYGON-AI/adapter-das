# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Verify wide Top512 dispatch and caller device restoration on CPU."""
import ast
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(path, names, ns):
    tree = ast.parse((ROOT / "hcu_adapter" / path).read_text(encoding="utf8"))
    tree.body = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(tree, str(path), "exec"), ns)


@pytest.mark.parametrize("bounded", [True, False])
def test_wide_topk_uses_logits_device_and_restores_caller(bounded):
    current = 0
    dev = SimpleNamespace(index=1)
    log = []

    @contextmanager
    def device(target):
        nonlocal current
        previous, current = current, target.index
        try:
            yield
        finally:
            current = previous

    def tensor(shape, dtype, **kwargs):
        t = MagicMock(shape=shape, device=dev, ndim=len(shape), dtype=dtype, is_cuda=True)
        t.stride.side_effect = lambda d: 1 if d == 1 else shape[1]
        t.is_neg.return_value = False
        t.is_contiguous.return_value = True
        if dtype == "long":
            t.__lt__.return_value = "mask"
            t.gather.return_value = t
        return t

    def kernel(name):
        k = MagicMock()
        k.__getitem__.return_value.side_effect = lambda *args, **kwargs: log.append((name, current))
        return k

    torch = MagicMock(float32="float", int64="long", int32="int")
    torch.cuda.device = device
    torch.cuda.get_device_properties.return_value.multi_processor_count = 72
    torch.empty.side_effect = tensor
    torch.full.side_effect = lambda shape, val, **kw: tensor(shape, **kw)
    ns = dict(torch=torch, _supported_device=lambda i: i == 1,
              triton=SimpleNamespace(cdiv=lambda x, y: (x+y-1) // y),
              _topk_live_scores=kernel("scores"),
              _order_wide_top512=kernel("order"), _indexer_topk_post=kernel("post"))
    load("kernels/indexer_prefill_wide_topk_triton.py", {"select_wide_prefill_topk"}, ns)
    load("kernels/indexer_topk_lightop.py", {"_validate_candidates_inputs", "select_topk_candidates"}, ns)
    load("kernels/indexer_topk_post_triton.py", {"finish_topk"}, ns)
    logits = tensor((2, 65536), "float")
    scores = tensor((2, 512), "float")
    logits.gather.return_value.masked_fill_.return_value.sort.return_value = (scores, object())
    starts, ends = tensor((2,), "int"), tensor((2,), "int")
    ends.clamp.return_value = ends
    provider = SimpleNamespace(topk_transform_ragged_v2=lambda *a, **kw: log.append(("native",current)))
    with patch.dict(sys.modules, {"lightop.fuse_topk_transform": provider}):
        assert ns["select_wide_prefill_topk"](logits, starts, ends, tensor((2, 512), "int"), bounded=bounded)
    assert current == 0
    assert log == [("scores", 1), ("native", 1), ("order", 1), ("post", 1)]
