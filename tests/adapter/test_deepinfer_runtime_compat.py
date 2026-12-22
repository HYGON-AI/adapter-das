# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DeepInfer runtime compatibility: V4.1 decode wrap and host Engram tables."""

from types import SimpleNamespace

import pytest
import torch

from hcu_adapter.kernels.deepep_dtk import EngramBuffer, GraphEngramBuffer
from hcu_adapter.kernels.mla_v41_decode_emu import wrap_flash_mla_with_kvcache


def _vendor_decode(q, k_cache, block_table, cache_seqlens, head_dim_v,
                   tile_scheduler_metadata, num_splits=None, softmax_scale=None,
                   causal=False, is_fp8_kvcache=False, indices=None, attn_sink=None,
                   extra_k_cache=None, extra_indices_in_kvcache=None,
                   topk_length=None, extra_topk_length=None):
    return ("vendor", k_cache.shape[-1], q, indices)


def test_wrap_drops_unknown_kwargs_and_keeps_vendor_cache():
    wrapped = wrap_flash_mla_with_kvcache(_vendor_decode)
    cache = torch.zeros(2, 4, 1, 64)
    q = torch.zeros(1, 1, 2, 8)
    indices = torch.zeros(1, 1, 4, dtype=torch.int32)
    kind, width, got_q, got_indices = wrapped(
        q=q, k_cache=cache, block_table=None, cache_seqlens=None,
        head_dim_v=8, tile_scheduler_metadata=None, indices=indices,
        enable_batch_invariant=True,
    )
    assert kind == "vendor" and width == 64
    assert got_q is q and got_indices is indices
    assert wrapped._hcu_v41_decode is True


def test_wrap_routes_v41_cache_to_sparse_decode(monkeypatch):
    seen = {}

    def fake_decode(q, cache, indices, head_dim_v, softmax_scale, **kwargs):
        seen.update(q=q, cache=cache, indices=indices, head_dim_v=head_dim_v,
                    softmax_scale=softmax_scale, kwargs=kwargs)
        return "decoded"

    monkeypatch.setattr("hcu_adapter.kernels.mla_v41_decode_emu.sparse_decode", fake_decode)
    wrapped = wrap_flash_mla_with_kvcache(_vendor_decode)
    cache = torch.zeros(2, 4, 1, 528, dtype=torch.uint8)
    q = torch.zeros(1, 1, 2, 8)
    indices = torch.zeros(1, 1, 4, dtype=torch.int32)
    assert wrapped(q=q, k_cache=cache, block_table=None, cache_seqlens=None,
                   head_dim_v=8, tile_scheduler_metadata=None, indices=indices,
                   softmax_scale=0.5, enable_batch_invariant=False) == "decoded"
    assert seen["cache"] is cache and seen["head_dim_v"] == 8
    assert seen["softmax_scale"] == 0.5


def test_engram_accepts_host_tables_and_graph_rejects_them():
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
    host = EngramBuffer(group, 0, 0, True, 0, 0)
    assert host.use_cpu_rdma_storage is True
    with pytest.raises(NotImplementedError, match="GPU Engram tables"):
        GraphEngramBuffer(group, 0, 0, True, 0, 0)
