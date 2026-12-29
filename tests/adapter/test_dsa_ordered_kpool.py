# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU execution of the actual KPool selection network and address transforms."""

import ctypes
import shutil
import subprocess

import pytest
import torch

from hcu_adapter.features.dsa import dsa_topk
from hcu_adapter.features.glm53_determinism import kpool_topk as pool


@pytest.fixture(scope="module")
def serial_cta(tmp_path_factory):
    # A block of size one visits every comparator of each disjoint stage,
    # then every output column. This tests the actual C++ logic, not GPU barriers.
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("a C++17 compiler is required for serial CTA execution")
    lib = tmp_path_factory.mktemp("kpool") / "serial.so"
    source = r"""
#include <cstring>
#define __device__
#define __global__
#define __launch_bounds__(x)
#define __forceinline__ inline
#define __shared__
#define __syncthreads() ((void)0)
// Surface the device overflow trap to pytest without terminating the CPU runner.
bool overflow;
#define __builtin_trap() do { overflow = true; return; } while (0)
struct Dim { int x; } blockDim{1}, threadIdx{0}, blockIdx{0};
unsigned __float_as_uint(float f) {
  unsigned u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}
"""
    source += pool._SOURCE[pool._SOURCE.index("#include <cstdint>"):].split("using Tensor =")[0]
    source += r"""
extern "C" int run(int k, int rows, const float* s, int64_t stride, int64_t width,
                    const int* n, int* dst, int pool, int cols, const int* page,
                    int64_t ps, int pr, int pc, const int* ids, const int* off,
                    const int* starts, const int* seq) {
  overflow = false;
  for (blockIdx.x = 0; blockIdx.x < rows; ++blockIdx.x) {
    switch (k) {
#define CALL(K) case K: select_groups<K>(s,stride,width,n,dst,pool,cols,page,ps,pr,pc,ids,off,starts,seq); break
      CALL(128); CALL(160); CALL(192); CALL(224); CALL(256); CALL(512);
    }
  }
  return overflow;
}
} }
"""
    subprocess.run([compiler, "-std=c++17", "-O2", "-shared", "-fPIC", "-x", "c++",
                    "-", "-o", str(lib)], input=source, text=True, check=True)
    run = ctypes.CDLL(str(lib)).run
    i, p, stride = ctypes.c_int, ctypes.c_void_p, ctypes.c_int64
    run.argtypes = [i, i, p, stride, stride, p, p, i, i, p, stride, i, i, p, p, p, p]
    run.restype = i

    def ptr(x):
        return None if x is None else x.data_ptr()

    def launch(k, score, n, dst, size, pages, offsets, starts, seq, ids):
        layout = (0, 0, 0) if pages is None else (pages.stride(0), *pages.shape)
        if run(k, score.size(0), ptr(score), score.stride(0), score.size(1), ptr(n),
               ptr(dst), size, dst.size(1), ptr(pages), *layout, ptr(ids), ptr(offsets),
               ptr(starts), ptr(seq)):
            raise OverflowError("KPool token or offset exceeds int32")

    return launch


@pytest.fixture
def select(monkeypatch, serial_cta):
    monkeypatch.setattr(pool, "_launch", serial_cta)
    return pool.fast_kpool_topk_transform_fused


def _i(values):
    return torch.tensor(values, dtype=torch.int32)


def _reference(scores, ntokens, k, size=4, tail=True):
    n, remainder = divmod(ntokens, size)
    # The native float bit transform distinguishes -0 and +0, including infinities.
    bits = scores[:n].view(torch.int32).tolist()

    def rank(g):
        return (~bits[g] if bits[g] < 0 else bits[g] + 2**31), -g

    selected = sorted(range(n), key=rank, reverse=True)[:k]
    tokens = [g * size + s for g in sorted(selected) for s in range(size)]
    if tail:
        tokens.extend(range(n * size, n * size + remainder))
    width = k * size + (size - 1 if tail else 0)
    return _i(tokens + [-1] * (width - len(tokens)))


@pytest.mark.parametrize("k", [128, 160, 192, 224, 256, 512])
@pytest.mark.parametrize("tied", [True, False])
def test_windows_ties_tail_and_transforms(select, k, tied):
    tokens = [0, 1, 3, 4*k-1, 4*k, 4*k+4, 2048, 2049, 2597, 4098, 8192, 4*5003+3]
    lengths = _i(tokens)
    n = lengths // 4
    b = len(tokens)
    starts = torch.arange(2*b, dtype=torch.int32)[::2]
    width = max(tokens)//4 + 2*b
    storage = torch.full((b, width + 9), float("inf"))
    scores = storage[:, 3:3+width]
    expected = []
    for row, count in enumerate(tokens):
        m = count // 4
        x = scores[row, 2*row:2*row+m]
        if tied:
            x.fill_(-3.0)
        else:
            x.copy_((torch.arange(m) * 47) % 19 - 9)
            if m > k:
                x[-5:] = torch.tensor([-0., 0., -float("inf"), float("inf"), 1.000001])
        expected.append(_reference(x, count, k))
    expected = torch.stack(expected)
    args = {"score": scores, "lengths": n, "kpool": 4, "topk": k*4, "row_starts": starts, "seq_lens": lengths}
    assert torch.equal(select(**args), expected)
    offsets = _i([i * 30000 for i in range(b)])
    translated = torch.where(expected < 0, -1, expected + offsets[:, None])
    assert torch.equal(select(**args, topk_indices_offset=offsets), translated)
    pages = (torch.arange(3*25000, dtype=torch.int32).reshape(3, -1) * 13)[:, :22000]
    ids = torch.arange(b, dtype=torch.int32) % 3
    physical = torch.where(expected < 0, -1, pages[ids[:, None], expected.long()])
    assert torch.equal(select(**args, page_table=pages, page_table_row_index=ids), physical)
    assert torch.equal(select(**args, page_table=pages[ids]), physical)


def test_mixed_batch_width_prefix_split_and_reuse(select):
    # The first 1280 tokens bypass scoring. Extend gathers the same 320 prefix
    # groups and 329 new groups at a different absolute column in each batch.
    data = (torch.arange(649) % 11).float()
    baseline = select(data[None], _i([649]), 4, 2048, seq_lens=_i([2597]))[0]
    assert baseline[-3:].tolist() == [2596, -1, -1]
    for batch, width in ((1, 649), (1, 2048), (2, 1298), (8, 5216)):
        starts = _i([row * 649 for row in range(batch)])
        scores = torch.full((batch, width), float("inf"))
        seq = _i([2597] * batch)
        n = seq // 4
        for length, values in ((2597, data), (1280, data), (2597, -data), (2597, data)):
            seq.copy_(_i([50, 2048, 2049, 512, 2597, 129, 0, 2597][:batch]))
            seq[-1] = length
            n.copy_(seq // 4)
            for i, start in enumerate(starts):
                scores[i, start:start+320] = values[:320]
                scores[i, start+320:start+649] = values[320:]
            got = select(scores, n, 4, 2048, row_starts=starts, seq_lens=seq)
            ref = torch.stack([_reference(values, t, 512) for t in seq.tolist()])
            assert (got - ref).abs().max().item() == 0
            if length == 2597:
                assert torch.equal(got[-1], baseline) == (values is data)


def test_ieee_key_and_boundary_ties(select):
    x = torch.full((1, 649), -float("inf"))
    x[0, :240] = -0.0
    x[0, 240:550] = 0.0
    x[0, 605:] = 2.0
    result = select(x, _i([649]), 4, 2048, seq_lens=_i([2597]))[0]
    assert torch.equal(result, _reference(x[0], 2597, 512))
    assert (result[1:2049] > result[:2048]).all()
    assert result[4*158] == 240*4  # 44 positive groups, then 310 +0 groups win over -0


@pytest.mark.parametrize("size", [2, 4, 8])
def test_no_tail_zero_width_and_invalid_arguments(select, size):
    score = torch.linspace(-1, 1, 1025)[None]
    assert torch.equal(select(score, _i([1025]), size, 160*size)[0],
                       _reference(score[0], 1025*size, 160, size, False))
    empty = torch.empty(1, 0)
    assert select(empty, _i([0]), size, 128*size, seq_lens=_i([1]))[0, :2].tolist() == [0, -1]
    assert select(score[:0], _i([]), size, 128*size).shape == (0, 128*size)
    with pytest.raises(OverflowError, match="int32"):
        select(torch.empty((0, 2**31)), _i([]), size, 128*size)
    with pytest.raises(OverflowError, match="int32"):
        select(score, _i([1]), 2**24, 128 * 2**24)
    limit = 2**31 - 1
    last = select(score, _i([1]), size, 128*size, topk_indices_offset=_i([limit-size+1]))
    assert last[0, size-1].item() == limit
    with pytest.raises(OverflowError, match="int32"):
        select(score, _i([1]), size, 128*size, topk_indices_offset=_i([limit-size+2]))
    with pytest.raises(OverflowError, match="int32"):
        select(score, _i([2**31 // size + 1]), size, 128*size)
    pages = _i([[]])
    assert (select(score, _i([1]), size, 128*size, page_table=pages) == -1).all()
    with pytest.raises(ValueError):
        select(score, _i([1]), size, 128*size, page_table=pages, topk_indices_offset=_i([1]))
    with pytest.raises(ValueError):
        select(score, _i([1]), size, 130*size)
    with pytest.raises(ValueError):
        select(score, _i([1]), size, 128*size, page_table_row_index=_i([0]))


def test_ordinary_dsa_stable_ties_and_default(monkeypatch):
    scores = torch.tensor([[999., 2., 6., 1., 6., 2.], [1., 3., 2., 3., 7., 1.]])
    n, starts = _i([5, 2]), _i([1, 2])
    monkeypatch.setattr(dsa_topk, "_ordered", False)
    assert dsa_topk.fast_topk_v2(scores, n, 3, starts)[1].tolist() == [1, 0, -1]
    monkeypatch.setattr(dsa_topk, "_ordered", True)
    local = dsa_topk.fast_topk_v2(scores, n, 3, starts)
    assert local.tolist() == [[0, 1, 3], [0, 1, -1]]
    offset = dsa_topk.fast_topk_transform_ragged_fused(scores, n, _i([40, 50]), 3, starts)
    assert offset.tolist() == [[40, 41, 43], [50, 51, -1]]
    paged = dsa_topk.fast_topk_transform_fused(scores, n, _i([[12, 6, 4, 9, 8]]),
                                              _i([0, 2]), 3, starts)
    assert paged.tolist() == [[12, 6, 9], [12, 6, -1]]
    pages = _i([[12, 6, 4, 9, 8], [72, 16, 14, 19, 18]])
    packed = dsa_topk.fast_topk_transform_fused(scores, n, pages, _i([0, 0, 2]), 3, starts)
    assert packed.tolist() == [[72, 16, 19], [72, 16, -1]]
    expanded = dsa_topk.fast_topk_transform_fused(scores, n, pages, _i([0, 2]), 3, starts)
    assert expanded.tolist() == [[12, 6, 9], [72, 16, -1]]
    assert dsa_topk.fast_topk_v2(torch.zeros(1, 2597), _i([2597]), 2048).tolist()[0] == list(range(2048))
