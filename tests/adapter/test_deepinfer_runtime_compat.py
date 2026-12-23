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


def _fp8_v41_cache(num_blocks, block_size, seed):
    """A V4.1 FP8 token cache [512 E4M3 | 16 UE8M0 per 32] with unit scales."""
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(num_blocks, block_size, 512, generator=generator).mul(0.5)
    token = torch.empty(num_blocks, block_size, 528, dtype=torch.uint8)
    token[..., :512] = values.to(torch.float8_e4m3fn).view(torch.uint8)
    token[..., 512:] = 127  # 2 ** (127 - 127) == 1
    return token


def test_sparse_decode_lse_layout_beyond_single_token():
    torch.manual_seed(11)
    from hcu_adapter.kernels.mla_attention_emu import _dequant_main_cache_rows
    from hcu_adapter.kernels.mla_v41_decode_emu import sparse_decode

    batch, seqlen, heads, dim, head_dim_v, topk = 2, 3, 4, 512, 64, 8
    k_cache = _fp8_v41_cache(2, 8, seed=3)
    num_rows = k_cache.shape[0] * k_cache.shape[1]
    indices = torch.stack([
        torch.randperm(num_rows, generator=torch.Generator().manual_seed(7))[:topk]
        for _ in range(batch * seqlen)
    ]).reshape(batch, seqlen, topk).to(torch.int32)
    q = torch.randn(batch, seqlen, heads, dim, generator=torch.Generator().manual_seed(5))

    out, lse = sparse_decode(q, k_cache, indices, head_dim_v, None)

    kv = _dequant_main_cache_rows(k_cache, indices.reshape(batch * seqlen, -1).long())
    scores = torch.bmm(q.float().reshape(batch * seqlen, heads, dim),
                       kv.transpose(1, 2)) * dim ** -0.5
    lse_ref = torch.logsumexp(scores, dim=-1).view(batch, seqlen, heads).transpose(1, 2)
    out_ref = torch.bmm(torch.softmax(scores, dim=-1), kv[..., :head_dim_v])

    assert lse.shape == (batch, heads, seqlen)
    assert torch.allclose(lse, lse_ref.view(batch, heads, seqlen), atol=1e-5)
    assert torch.allclose(out.float(), out_ref.view(batch, seqlen, heads, head_dim_v), atol=1e-5)
