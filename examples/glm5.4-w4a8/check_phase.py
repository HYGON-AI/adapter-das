# SPDX-License-Identifier: Apache-2.0
"""Phase operator checks against the original eager GLM implementation."""
import sys
from unittest.mock import patch
import torch
import torch.nn.functional as F

from hcu_adapter.features.glm54 import model
from hcu_adapter.features.glm54.phase import PhaseRunner
from hcu_vllm_das.parallel import glm54_ops as kernels
from hcu_vllm_das.parallel import glm54_parallel as ops


def partitions():
    for n in (1, 2, 7, 8, 9, 127, 128, 949, 1024):
        original = torch.arange(n)
        parts = [ops.Phase(None, False, n, i).shard(original) for i in range(8)]
        assert torch.equal(torch.cat(parts)[:n], original)
    for n in range(1, 9):
        parts = [ops.Phase(None, True, n, i).shard(torch.arange(n)) for i in range(8)]
        assert torch.equal(torch.cat(parts)[:n], torch.arange(n))
    print("PASS CP padding and DP row order")


def attention(device):
    for size, begin, length in [(3, 0, 2), (145, 130, 4), (2053, 2046, 1), (2053, 2050, 3)]:
        pos = torch.arange(begin, begin + length, device=device)
        q = torch.randn(length, 3, 256, device=device)
        first = torch.randn(size, 2, 3, 256, device=device)
        second = torch.randn_like(first)
        selected = None
        if size > 2048:
            selected = torch.arange(1, 2049, device=device).expand(length, -1)
        for loop in (False, True):
            banks = [first, second] if loop else [first]
            window = second[max(0, begin - 127):] if loop else None
            actual = ops.attend(q, first, pos, selected, window)
            torch.testing.assert_close(actual, model.attention(q, banks, pos, selected),
                                       atol=2.e-5, rtol=2.e-5)
    print("PASS causal, DSA and trimmed second-cycle window")


def migration():
    runner = PhaseRunner.__new__(PhaseRunner)
    runner.cp = runner.dp = runner.previous = runner.trace_dir = None
    runner.rank, runner.block, runner.logged = 0, 4, set()
    runner.hot = [torch.empty(5)]
    runner.text = lambda x, *a, **kw: x
    table = torch.tensor([[2, 4], [3, 1]])

    def step(row, positions):
        pos = torch.tensor(positions)
        ids = table[row, pos // 4] * 4 + pos % 4
        runner.run(pos, pos, table, ids, [row], len(pos) == 1)
        return runner.hit

    with patch.object(ops.Phase, "collect", lambda _, x: x):
        assert not step(0, [0, 1])
        assert step(0, [2])
        assert not step(1, [3])
        assert step(1, [4])
        assert not step(1, [5])
        assert not step(0, [0])
        assert not step(1, [0, 1])
    print("PASS physical page migration, hot capacity and invalidation")


def projections():
    for k in (2048, 12288, 16384):
        pair = (torch.randint(-127, 128, (6144, k), dtype=torch.int8, device="cuda"),
                torch.rand(6144, 1, device="cuda") * .001)
        for m in (1, 8, 96, 97, 119, 128):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            if m == 8:
                x[0].zero_()
            ref = model.w8(x, pair)
            out = kernels.project(x, pair)
            error = (ref.float() - out.float()).norm() / ref.float().norm()
            assert out.dtype == ref.dtype and error < 0.001, (m, k, error)
            print(f"M={m} K={k} solution={kernels.plan(x.device, m, k)} rel={error.item():.6g}")


def moe():
    def weight(*shape):
        return torch.randint(0, 256, shape, device="cuda", dtype=torch.uint8)

    def scale(n):
        return torch.full((32, n, 1), .001, device="cuda", dtype=torch.bfloat16)

    packed = (weight(32, 4096, 3072), weight(32, 6144, 1024), scale(4096), scale(6144))
    router = torch.randn(256, 6144, device="cuda") / 100
    bias = torch.zeros(256, device="cuda")
    layer = dict(router=router, bias=bias, packed=packed)
    for m in (1, 8, 33, 128):
        x = torch.randn(m, 6144, device="cuda", dtype=torch.bfloat16)
        if m == 33:
            x = x[:1].repeat(m, 1)
        score = F.linear(x.float(), router).sigmoid()
        ids = score.topk(8, dim=-1).indices
        weights = score.gather(1, ids)
        weights *= 2.5 / weights.sum(1, keepdim=True)
        rank = int(ids[0, 0]) // 32
        actual = kernels.experts(x, ids, weights, packed, rank)
        ref = model.routed(x, layer, rank)
        error = (ref - actual).norm() / ref.norm()
        print(f"EP M={m} rel={error.item():.6g}")
        assert error < .002, (m, error)


if __name__ == "__main__":
    torch.manual_seed(760)
    partitions()
    attention("cpu")
    migration()
    if "--gpu" in sys.argv:
        projections()
        moe()
