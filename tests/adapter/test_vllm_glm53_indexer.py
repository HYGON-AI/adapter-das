# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hcu_adapter.bridges.vllm_glm53_indexer import _adapt_indexer


class Query:
    pass


@pytest.fixture
def indexer():
    base = type("SparseAttnIndexerKpool", (), {})
    pool, plain = Mock(), Mock()
    adapter = _adapt_indexer(base, pool, plain, lambda name: ("encoded", name), Query)()
    adapter.k_cache = SimpleNamespace(prefix="layer.k", kv_cache="cache")
    adapter.tail_cache = SimpleNamespace(prefix="layer.tail", kv_cache="tail")
    adapter.use_fp4_cache = False
    adapter.quant_block_size = 128
    adapter.scale_fmt = "ue8m0"
    adapter.topk_tokens = 2048
    adapter.head_dim = 128
    adapter.max_pool_len = 1024
    adapter.max_total_seq_len = 4096
    adapter.topk_indices_buffer = "indices"
    adapter.skip_k_cache_insert = True
    adapter.topk_backend = "auto"
    return adapter, pool, plain


def test_pooled_path_preserves_tail_and_routing(indexer):
    op, pool, plain = indexer
    query = Query()
    result = op.forward_hip("hidden", query, "key", "weights", gate_score="gate",
                            compress_ape="ape", index_kpool=4, positions="positions")
    assert result is pool.return_value
    pool.assert_called_once_with(
        "hidden", "layer.k", "cache", query, None, "key", "weights",
        128, "ue8m0", 2048, 128, 1024, 4096, "indices", True,
        use_fp4_cache=False, gate_score="gate", compress_ape="ape", index_kpool=4,
        positions="positions", tail_kv_cache="tail", tail_prefix="layer.tail",
        topk_backend="auto",
    )
    plain.assert_not_called()


def test_unpooled_path_preserves_official_call(indexer):
    op, pool, plain = indexer
    query = Query()
    assert op.forward_hip("hidden", query, "key", "weights") is plain.return_value
    plain.assert_called_once_with(
        "hidden", ("encoded", "layer.k"), "cache", query, "key", "weights",
        128, "ue8m0", 2048, 128, 1024, 4096, "indices", skip_k_cache_insert=True,
    )
    pool.assert_not_called()


def test_rejects_fp4_before_using_either_backend(indexer):
    op, pool, plain = indexer
    op.use_fp4_cache = True
    with pytest.raises(NotImplementedError, match="requires FP8"):
        op.forward_hip("hidden", Query(), "key", "weights")
    pool.assert_not_called()
    plain.assert_not_called()


def test_rope_free_mla_builder_reuses_stock_build_without_aiter_metadata(monkeypatch):
    import torch

    from hcu_adapter.bridges.vllm_glm53_mla import (
        Glm53SparseMLAMetadataBuilder,
        ROCMAiterMLASparseMetadataBuilder,
        SparseMLACommonMetadataBuilder,
    )

    def fake_base(self, kv_cache_spec, layer_names, vllm_config, device):
        self.topk_tokens = 12

    monkeypatch.setattr(SparseMLACommonMetadataBuilder, "__init__", fake_base)
    monkeypatch.setattr(Glm53SparseMLAMetadataBuilder, "_init_reorder_batch_threshold",
                        Mock())
    text = SimpleNamespace(model_type="glm5_next_text", qk_rope_head_dim=0, kv_lora_rank=512)
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text, dtype=torch.bfloat16),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        compilation_config=SimpleNamespace(static_forward_context={
            "layer": SimpleNamespace(impl=SimpleNamespace(use_aiter_sparse_mla=False)),
        }),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4),
    )

    builder = Glm53SparseMLAMetadataBuilder(None, ["layer"], cfg, torch.device("cpu"))
    assert builder.build.__func__ is ROCMAiterMLASparseMetadataBuilder.build
    assert builder.qo_indptr.tolist() == [0, 1, 2, 3, 4]
    assert builder.paged_kv_indices.shape == (48,)
    assert builder._use_persistent_metadata is False

    text.qk_rope_head_dim = 64
    with pytest.raises(ValueError, match="rope-free BF16"):
        Glm53SparseMLAMetadataBuilder(None, ["layer"], cfg, torch.device("cpu"))


def test_glm53_draft_metadata_updates_existing_buffer():
    import torch
    from hcu_adapter.bridges.vllm_glm53_mla import Glm53SparseMLAMetadataBuilder

    builder = object.__new__(Glm53SparseMLAMetadataBuilder)
    seq_lens = torch.tensor([11], dtype=torch.int32)
    indptr = torch.tensor([0, -1], dtype=torch.int32)
    metadata = SimpleNamespace(
        num_actual_tokens=1, num_reqs=1, num_prefills=0, num_decode_tokens=1,
        max_query_len=1, seq_lens=seq_lens, paged_kv_indptr=indptr,
        topk_tokens=12, remapped_buf=object(), remapped_epoch=2,
    )
    for length, expected in [(11, 11), (12, 12), (13, 12), (0, 0)]:
        seq_lens.fill_(length)
        metadata.remapped_epoch = 2
        builder.update_draft_decode_metadata(metadata)
        assert indptr.tolist() == [0, expected]
        assert metadata.paged_kv_indptr is indptr
        assert metadata.remapped_epoch == -1
        assert metadata.remapped_buf is None

    metadata.num_reqs = 2
    with pytest.raises(ValueError, match="one decode token"):
        builder.update_draft_decode_metadata(metadata)


def test_fused_mqa_only_rebinds_glm_prefill(monkeypatch):
    from functools import wraps
    import sys

    from hcu_adapter.bridges.vllm_glm53_indexer import _bind_indexer_logits

    module_name = "vllm.v1.attention.ops.rocm_aiter_mla_sparse"
    stock, fused = Mock(return_value="original"), Mock(return_value="native")
    paged = Mock(return_value="paged")
    module = SimpleNamespace(rocm_fp8_mqa_logits=stock, rocm_fp8_paged_mqa_logits=paged)
    monkeypatch.setitem(sys.modules, module_name, module)
    namespace = {"rocm_fp8_mqa_logits": stock}
    exec(
        "def pool(decode=False):\n"
        "    if decode:\n"
        "        from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_fp8_paged_mqa_logits\n"
        "        return rocm_fp8_paged_mqa_logits()\n"
        "    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_fp8_mqa_logits\n"
        "    return rocm_fp8_mqa_logits()\n"
        "def plain():\n"
        "    return rocm_fp8_mqa_logits()\n",
        namespace,
    )

    def capture_wrapper(body):
        @wraps(body)
        def wrapped(*args, **kwargs):
            return body(*args, **kwargs)
        return wrapped

    official_pool = capture_wrapper(namespace["pool"])
    official_plain = capture_wrapper(namespace["plain"])
    pool, plain = _bind_indexer_logits(official_pool, official_plain, capture_wrapper, fused)
    assert pool() == plain() == "native"
    assert pool(decode=True) == "paged"
    assert official_pool() == official_plain() == "original"
    assert module.rocm_fp8_mqa_logits is stock
    fused_paged = Mock(return_value="PS16")
    pool, plain = _bind_indexer_logits(
        official_pool, official_plain, capture_wrapper, fused, fused_paged,
    )
    assert pool(decode=True) == "PS16"
    assert plain() == "native"
    assert official_pool(decode=True) == "paged"
    assert module.rocm_fp8_paged_mqa_logits is paged
