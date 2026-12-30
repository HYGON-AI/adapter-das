# SPDX-License-Identifier: Apache-2.0
"""Numerical checks for installed Decode kernels. No checkpoint or daemon access."""
from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx938"),
    reason="Requires gfx938",
)


def bf(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")


@pytest.mark.parametrize("m", [4, 8, 12, 16, 32, 48, 64])
def test_decode_replay(m):
    from hcu_adapter.features.glm54.hs_exact import graph_norm
    from hcu_adapter.features.glm54.hs_index import paired_features
    from hcu_adapter.features.glm54.model import index_features

    with torch.cuda.stream(torch.cuda.Stream()):
        x, delta, packed = bf(m, 6144), bf(m, 6144), bf(m, 2624)
        w, wq, wk = bf(6144), bf(2048), bf(512)
        q, k = bf(m, 32, 128), bf(m, 1, 128)
        cs = bf(m, 1, 32), bf(m, 1, 32)

        def fused():
            return (*graph_norm(x, w, delta), graph_norm(packed[:, :2048], wq)[1],
                    graph_norm(packed[:, 2048:2560], wk)[1], *paired_features(q, k, cs))

        fused()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            output = fused()
        for step in range(8):
            for tensor in (x, delta, packed, q, k, *cs):
                tensor.normal_()
            if step == 1:
                delta.copy_(-x)
            z = x + delta
            expected = (z, F.rms_norm(z, (6144,), w, 1e-5),
                        F.rms_norm(packed[:, :2048], (2048,), wq, 1e-5),
                        F.rms_norm(packed[:, 2048:2560], (512,), wk, 1e-5),
                        index_features(q, cs), index_features(k, cs))
            graph.replay()
            for i, (actual, reference) in enumerate(zip(output, expected, strict=True)):
                assert torch.equal(actual, reference), (m, step, i)


@pytest.mark.parametrize("prefix,owners", [(4096, 16), (65536, 12), (131072, 8), (147456, 8)])
def test_decode_packed_index(prefix, owners):
    from hcu_adapter.features.glm54 import hs_dsa10
    from hcu_adapter.features.glm54.hs_scan import scan
    from hcu_adapter.features.glm54.serving import native_widths

    n, m = prefix + 1024, owners * 4
    hs = NS(fast=True, wide=True, real=False, radix=True)
    hs_dsa10.install(NS(hs=hs, rank=0, block=16, widths=native_widths(owners, True, True),
                        mtp=True, limit=n, capacity=owners*n))
    page = bf(owners*n + 128, 128)
    packed = page.view(-1, 16, 4, 2, 4, 4).permute(0, 2, 4, 1, 3, 5).contiguous().view_as(page)
    q, k = bf(m, 32, 128), bf(m, 128)
    w = torch.randn(m, 32, device="cuda")
    row = torch.arange(m, device="cuda")
    lanes = row // 4
    blocks = torch.randperm(owners*n // 16, device="cuda", dtype=torch.int32).view(owners, -1)
    table = blocks[lanes]
    pos = prefix - 1 + row % 4
    slots = table.gather(1, pos[:, None] // 16).flatten().long()*16 + pos % 16
    ref = torch.empty((m, n), device="cuda")
    actual = torch.empty_like(ref)
    page.index_copy_(0, slots, k)
    scan[(n // 64, m // 4)](q, page, w, table, pos, ref, lanes, table.stride(0),
                            n, 16, False, False, num_warps=4)
    hs_dsa10.update_score(q, packed, w, table, pos, actual, lanes, k, slots)
    assert torch.equal(actual, ref)
