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


def test_fused_prefill_rejects_device_mismatch_before_dispatch():
    import torch

    from hcu_adapter.bridges.vllm_glm53_indexer import _make_fused_prefill_logits

    fused = Mock()
    logits = _make_fused_prefill_logits(torch, fused)
    q = torch.empty((1, 32, 128), dtype=torch.float8_e4m3fn)
    k = torch.empty((1, 128), dtype=q.dtype, device="meta")
    weights = torch.ones(1, 32)
    starts = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(ValueError, match="fused prefill"):
        logits(q, (k, torch.ones(1)), weights, starts, starts + 1)
    fused.assert_not_called()


@pytest.mark.parametrize("layout", ["zero_page", "overlapping_pages", "misaligned", "wrong_device"])
def test_paged_mqa_rejects_invalid_storage(layout):
    import torch

    from hcu_adapter.kernels.glm53_paged_mqa_logits_triton import paged_mqa_ps16

    shape = (2, 16, 1, 132)
    if layout == "zero_page":
        cache = torch.empty((2, 0, 1, 132), dtype=torch.uint8)
    elif layout == "overlapping_pages":
        cache = torch.empty(shape, dtype=torch.uint8).as_strided(shape, (4, 132, 132, 1))
    elif layout == "misaligned":
        cache = torch.empty(2 * 16 * 132 + 1, dtype=torch.uint8)[1:].view(shape)
    else:
        cache = torch.empty(shape, dtype=torch.uint8, device="meta")
    q = torch.empty((1, 1, 32, 128), dtype=torch.float8_e4m3fn)
    table = torch.zeros((1, 1), dtype=torch.int32)
    with pytest.raises(ValueError, match="incompatible FP8 cache"):
        paged_mqa_ps16(q, cache, torch.ones(1, 32), table[0], table, 16)


def _require_gfx938():
    import torch

    if not torch.cuda.is_available() or not getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ).startswith("gfx938"):
        pytest.skip("requires AMD HCU gfx938")


def test_prefill_mqa_matches_native_ragged_reference():
    import torch

    from hcu_adapter.kernels.glm53_mqa_logits_triton import fused_prefill_mqa_logits
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import fp8_mqa_logits_torch

    _require_gfx938()
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(53)
    q = torch.randn((17, 32, 128), device=device, generator=generator).to(torch.float8_e4m3fn)
    k = torch.randn((35, 128), device=device, generator=generator).to(q.dtype)
    scales = torch.rand(35, device=device, generator=generator)
    weights = torch.rand((17, 32), device=device, generator=generator)
    starts = torch.arange(17, device=device, dtype=torch.int32)
    ends = 35 - starts
    ends[0] = starts[0]
    args = (q, (k, scales), weights, starts, ends)
    torch.testing.assert_close(fused_prefill_mqa_logits(*args), fp8_mqa_logits_torch(*args))


@pytest.mark.parametrize("page", [16, 32])
def test_paged_mqa_captured_replay_uses_live_lengths_and_remapped_pages(page):
    import torch

    from hcu_adapter.kernels.glm53_paged_mqa_logits_triton import paged_mqa_ps16

    _require_gfx938()
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(page)
    pages, heads, dim, next_n = 2, 32, 128, 2
    columns = 2 * page - 3
    values = torch.randn((pages, page, dim), device=device, generator=generator).to(torch.float8_e4m3fn)
    scales = torch.rand((pages, page), device=device, generator=generator)
    # PS16 stores all values before the scales, with K tiled in 16x16 groups.
    payload = torch.cat((
        values.view(torch.uint8).reshape(pages, page // 16, 16, dim // 16, 16)
        .transpose(2, 3).reshape(pages, -1),
        scales.view(torch.uint8),
    ), dim=1)
    storage = torch.empty((pages, page * (dim + 4) + 64), dtype=torch.uint8, device=device)
    storage[:, :payload.shape[1]].copy_(payload)
    cache = storage[:, :payload.shape[1]].view(pages, page, 1, dim + 4)
    q = torch.randn((1, next_n, heads, dim), device=device, generator=generator).to(values.dtype)
    weights = torch.rand((next_n, heads), device=device, generator=generator)
    lengths = torch.tensor([0], dtype=torch.int32, device=device)
    table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    args = (q, cache, weights, lengths, table, columns)
    paged_mqa_ps16(*args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = paged_mqa_ps16(*args)
    offsets = torch.arange(columns, device=device)
    for limit, mapping in [(columns, [1, 0]), (page + 2, [0, -1]), (0, [0, 1])]:
        lengths.fill_(limit)
        table.copy_(torch.tensor([mapping], dtype=torch.int32))
        graph.replay()
        mapped = table[0, offsets // page].long()
        keys = values.view(torch.uint8)[mapped.clamp_min(0), offsets % page].view(values.dtype)
        dots = (keys.float() @ q[0].float().transpose(1, 2)).clamp_min_(0)
        ref = (dots * weights[:, None, :]).sum(-1) * scales[mapped.clamp_min(0), offsets % page]
        lens = lengths - torch.arange(next_n - 1, -1, -1, device=device)
        ref.masked_fill_((offsets >= lens[:, None]) | (mapped < 0), float("-inf"))
        torch.testing.assert_close(result, ref, rtol=1e-4, atol=1e-4)


def test_lightop_provider_requires_both_native_entrypoints(monkeypatch):
    import sys

    from hcu_adapter.bridges.vllm_glm53_indexer import (
        _mqa_provider_for_policy,
        _select_mqa_provider,
    )

    prefill, paged = Mock(), Mock()
    op = SimpleNamespace(fp8_mqa_logits_bf16_scores=Mock())
    monkeypatch.setitem(sys.modules, "lightop", SimpleNamespace(op=op))
    monkeypatch.setitem(sys.modules, "lightop.attention",
                        SimpleNamespace(mqa_logits=prefill, paged_mqa_logits=paged))
    assert _mqa_provider_for_policy("auto") == "triton"
    with pytest.raises(RuntimeError, match="BF16-score and PS16"):
        _select_mqa_provider("lightop")
    op.fp8_paged_mqa_logits_ps16 = Mock()
    assert _mqa_provider_for_policy("auto") == "lightop"
    assert _mqa_provider_for_policy("triton") == "triton"

    score_prefill, score_paged = _select_mqa_provider("lightop")
    scales = Mock()
    score_prefill("q", ("keys", scales), "weights", "starts", "ends")
    scales.reshape.assert_called_once_with(-1)
    prefill.assert_called_once_with(
        "q", "keys", "weights", "starts", "ends", scales.reshape.return_value,
        clean_logit=True, round_scores_bf16=True,
    )
    score_paged("q", "cache", "weights", "lengths", "table", 128)
    paged.assert_called_once_with(
        "q", "cache", "weights", "lengths", "table", None, 128, cache_layout="ps16",
    )


def test_required_glm53_extension_respects_startup_kill_switch(monkeypatch):
    from hcu_adapter.bridges import vllm_glm53_indexer as glue

    monkeypatch.setattr(glue, "op_disabled", lambda name: name == "vllm_glm53_sparse_attention")
    with pytest.raises(RuntimeError, match="disabled via HCU_DISABLE_OPS"):
        glue.activate(SimpleNamespace(requested_capabilities={glue.CAPABILITY}))


@pytest.mark.parametrize("failure_point", ["backend", "health"])
def test_publication_failure_restores_vllm_and_adapter_registries(monkeypatch, failure_point):
    from hcu_adapter.bridges import vllm, vllm_glm53_indexer as glue
    from hcu_adapter.extensions import ExtensionCommitError
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.models.glm5next.amd.sparse_indexer import SparseAttnIndexerKpool
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends import registry

    backend = registry.AttentionBackendEnum.ROCM_AITER_MLA_SPARSE
    key = SparseAttnIndexerKpool.__name__
    default_path = backend.get_path()
    assert key not in op_registry_oot
    assert not backend.is_overridden()
    before = glue.adapter_registry.records()
    monkeypatch.setattr(glue, "_failed", False)
    monkeypatch.setattr(glue, "_owner", None)
    monkeypatch.setattr(vllm, "detect_hcu",
                        lambda: SimpleNamespace(detected=True, architecture="gfx938"))
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(glue, "op_disabled", lambda name: False)
    monkeypatch.setattr(glue, "resolve", lambda name: ("triton", "default"))

    def fail_after_publication(*args):
        assert key in op_registry_oot
        assert backend.get_path() == glue._MLA_PATH
        raise ValueError("failure after publication")

    if failure_point == "backend":
        register = registry.register_backend

        def fail_after_backend_write(*args):
            register(*args)
            fail_after_publication()

        monkeypatch.setattr(registry, "register_backend", fail_after_backend_write)
    else:
        monkeypatch.setattr(glue, "check_health", fail_after_publication)

    context = SimpleNamespace(vllm_version="0.33.0", requested_capabilities={glue.CAPABILITY})
    try:
        with pytest.raises(ExtensionCommitError, match="publication failed") as failure:
            glue.activate(context)
        assert isinstance(failure.value.__cause__, ValueError)
        assert key not in op_registry_oot
        assert not backend.is_overridden()
        assert backend.get_path() == default_path
        assert glue.adapter_registry.records() == before
        assert glue._owner is None
        with pytest.raises(ExtensionCommitError, match="previously failed"):
            glue.activate(context)
    finally:
        op_registry_oot.pop(key, None)
        backend.clear_override()
