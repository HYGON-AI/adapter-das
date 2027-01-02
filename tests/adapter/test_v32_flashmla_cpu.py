# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for per-instance V3.2 attention selection, without HCU imports."""
from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from hcu_adapter.features.dsa import v32_flashmla


@pytest.mark.parametrize("backend", [None, "FLASHMLA_SPARSE"])
@pytest.mark.parametrize("rope", [0, 64])
def test_boltops_delegates_only_single_bank_bf16(monkeypatch, backend, rope):
    from hcu_adapter.bridges import vllm_sparse_flashmla as bridge

    monkeypatch.setattr(bridge, "_publication", NS(boltops=True))
    monkeypatch.setattr(bridge, "op_disabled", lambda _: False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    cfg = _engine("deepseek_v32")
    cfg.attention_config.backend = backend
    cfg.model_config.hf_text_config.qk_rope_head_dim = rope
    cfg.parallel_config.prefill_context_parallel_size = 1
    assert not v32_flashmla._selected(cfg, native_owner=True)
    cfg.cache_config.cache_dtype = "auto"
    assert v32_flashmla._selected(cfg, native_owner=True)
    assert not v32_flashmla._selected(cfg, packed_banks=True)
    cfg.parallel_config.decode_context_parallel_size = 2
    assert not v32_flashmla._selected(cfg, native_owner=True)
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.attention_config.backend = "OTHER"
    assert not v32_flashmla._selected(cfg, native_owner=True)


def _engine(family, draft=False):
    target = NS(hf_text_config=NS(model_type=family))
    text = NS(model_type="deepseek_mtp" if draft else family,
              kv_lora_rank=512, qk_rope_head_dim=64)
    return NS(model_config=NS(hf_text_config=text),
              attention_config=NS(backend=NS(name="FLASHMLA_SPARSE"), hisparse_config=None),
              cache_config=NS(cache_dtype="fp8_ds_mla"),
              parallel_config=NS(decode_context_parallel_size=1),
              speculative_config=NS(target_model_config=target))


@pytest.mark.parametrize("family", ["glm_moe_dsa", "deepseek_v32"])
@pytest.mark.parametrize("draft", [False, True])
def test_explicit_v32_main_and_draft_use_same_contract(monkeypatch, family, draft):
    from hcu_adapter.bridges import vllm_sparse_flashmla as bridge

    checked = []
    monkeypatch.setattr(bridge, "require_available", lambda: checked.append(True))
    cfg = _engine(family, draft)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert v32_flashmla._selected(cfg)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not v32_flashmla._selected(cfg)
    assert checked == [True]


@pytest.mark.parametrize("family", ["glm_loop_text", "glm_loop_mtp", "deepseek_v41",
                                    "hy_v4", "deepseek_v3"])
@pytest.mark.parametrize("draft", [False, True])
def test_other_owners_keep_their_cache_protocol(family, draft):
    assert not v32_flashmla._selected(_engine(family, draft))


@pytest.mark.parametrize("draft", [False, True])
def test_core_v32_uses_target_indexer_even_with_legacy_model_type(monkeypatch, draft):
    from hcu_adapter.bridges import vllm_sparse_flashmla as bridge

    monkeypatch.setattr(bridge, "require_available", lambda: None)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    cfg = _engine("deepseek_v3", draft)
    target = cfg.speculative_config.target_model_config if draft else cfg.model_config
    assert not v32_flashmla._selected(cfg, native_owner=True)
    target.hf_text_config.index_topk = 2048
    assert v32_flashmla._selected(cfg, native_owner=True)
    # A subclass with a second KV bank cannot inherit this permission.
    assert not v32_flashmla._selected(cfg, native_owner=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not v32_flashmla._selected(cfg, native_owner=True)


@pytest.mark.parametrize("family", ["glm_loop_text", "glm_loop_mtp"])
def test_recurrent_layers_require_explicit_dual_bank_capability(monkeypatch, family):
    from hcu_adapter.bridges import vllm_sparse_flashmla as bridge

    monkeypatch.setattr(bridge, "require_available", lambda: None)
    cfg = _engine(family, False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert not v32_flashmla._selected(cfg)
    assert v32_flashmla._selected(cfg, packed_banks=True)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not v32_flashmla._selected(cfg, packed_banks=True)


@pytest.mark.parametrize("backend, dtype", [(None, "fp8_ds_mla"), ("FLASHMLA_SPARSE", "auto"),
                                           ("FLASHMLA_SPARSE", "fp8_e5m2"),
                                           ("ROCM_AITER_MLA_SPARSE", "fp8_ds_mla")])
def test_no_implicit_kv_conversion_or_backend_override(backend, dtype):
    cfg = _engine("glm_moe_dsa")
    cfg.attention_config.backend = backend
    cfg.cache_config.cache_dtype = dtype
    assert not v32_flashmla._selected(cfg)
    assert cfg.attention_config.backend == backend and cfg.cache_config.cache_dtype == dtype


@pytest.mark.parametrize("invalid", ["dcp", "hisparse", "nope", "rank"])
def test_incompatible_cache_layout_fails_before_constructor(monkeypatch, invalid):
    cfg = _engine("deepseek_v32")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    if invalid == "dcp":
        cfg.parallel_config.decode_context_parallel_size = 2
    elif invalid == "hisparse":
        cfg.attention_config.hisparse_config = object()
    elif invalid == "nope":
        cfg.model_config.hf_text_config.qk_rope_head_dim = 0
    else:
        cfg.model_config.hf_text_config.kv_lora_rank = 256
    with pytest.raises(ValueError, match="D576"):
        v32_flashmla._selected(cfg)


class ROCMAiterMLASparseBackend:
    @staticmethod
    def get_name():
        return "ROCM_AITER_MLA_SPARSE"


class _CoreAttention:
    def __init__(self, cfg, config, prefix, topk, *, attn_backend, index_group_builder):
        self.args = (config, prefix, topk, index_group_builder)
        self.attn_backend = attn_backend or cfg.selected_backend
        self.kv_cache_dtype = cfg.dtype
        self._fp8_query = cfg.fp8_query
        self.indexer = None


def _config(selected=True, *, dtype="fp8_ds_mla", fp8_query=False):
    return NS(selected=selected, dtype=dtype, fp8_query=fp8_query,
              cache_config=NS(cache_dtype=dtype),
              selected_backend=NS(get_name=lambda: "FLASHMLA_SPARSE"))


@pytest.fixture
def module(monkeypatch):
    class DeepseekV32MLAAttention(_CoreAttention):
        def __init__(self, vllm_config, config, prefix, topk_indices_buffer=None,
                     index_group_builder=None):
            super().__init__(vllm_config, config, prefix, topk_indices_buffer,
                             attn_backend=ROCMAiterMLASparseBackend,
                             index_group_builder=index_group_builder)
            self._fp8_kv = self.kv_cache_dtype.startswith("fp8")
            self._fp8_kv_needs_view = getattr(
                vllm_config, "needs_view", self._fp8_kv and self.kv_cache_dtype != "fp8_ds_mla")

    monkeypatch.setattr(v32_flashmla, "_selected", lambda cfg, **kwargs: cfg.selected)
    return NS(DeepseekV32MLAAttention=DeepseekV32MLAAttention,
              ROCMAiterMLASparseBackend=ROCMAiterMLASparseBackend)


def test_mixed_instances_keep_private_selection_and_query_format(module):
    layer = module.DeepseekV32MLAAttention
    original = layer.__init__
    v32_flashmla.install(module)
    installed = layer.__init__
    v32_flashmla.install(module)
    assert layer.__init__ is installed

    config, topk, builder = object(), object(), object()
    ordinary = layer(_config(False, dtype="fp8_e5m2"), config, "ordinary")
    target = layer(_config(), config, "target", topk, builder)
    draft = layer(vllm_config=_config(fp8_query=True), config=config, prefix="draft",
                  topk_indices_buffer=topk, index_group_builder=builder)
    other = layer(_config(False), config, "other")
    assert target.args == (config, "target", topk, builder)
    assert draft.args == (config, "draft", topk, builder)
    for instance in (target, draft):
        assert instance.attn_backend.get_name() == "FLASHMLA_SPARSE"
        assert instance.kv_cache_dtype == "fp8_ds_mla"
        assert instance._fp8_kv_needs_view is False
    assert target._fp8_kv is False and draft._fp8_kv is True
    assert ordinary.attn_backend is other.attn_backend is ROCMAiterMLASparseBackend
    assert ordinary._fp8_kv and ordinary._fp8_kv_needs_view
    assert other._fp8_kv and not other._fp8_kv_needs_view
    assert original.__globals__["ROCMAiterMLASparseBackend"] is module.ROCMAiterMLASparseBackend


@pytest.mark.parametrize("mismatch", ["backend", "dtype", "view"])
def test_selected_layer_rejects_core_mismatch(module, mismatch):
    v32_flashmla.install(module)
    cfg = _config()
    if mismatch == "backend":
        cfg.selected_backend = ROCMAiterMLASparseBackend
    elif mismatch == "dtype":
        # A BF16 cache also has no FP8 view, so the dtype check must be independent.
        cfg.dtype = "bfloat16"
    else:
        cfg.needs_view = True
    with pytest.raises(RuntimeError):
        module.DeepseekV32MLAAttention(cfg, object(), "target")


def test_target_core_constructor_and_query_contract(module):
    root = os.environ.get("VLLM_TARGET_ROOT")
    if not root:
        pytest.skip("set VLLM_TARGET_ROOT to exercise the Core 0.36 source")
    path = Path(root) / "vllm/models/deepseek_v32/amd/rocm.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    owner, = (n for n in tree.body if isinstance(n, ast.ClassDef)
              and n.name == "DeepseekV32MLAAttention")
    # Keep the actual class cell for zero-argument super() and exercise both
    # consumers of the query format flag without importing Torch or AITER.
    methods = {n.name: n for n in owner.body if isinstance(n, ast.FunctionDef)}
    owner.body = [methods["__init__"], methods["_build_q_for_attn"]]
    namespace = dict(DeepseekV32Attention=_CoreAttention,
                     ROCMAiterMLASparseBackend=ROCMAiterMLASparseBackend,
                     is_quantized_kv_cache=lambda dtype: dtype.startswith("fp8"))
    exec(compile(ast.Module(body=[owner], type_ignores=[]), str(path), "exec"), namespace)
    module.DeepseekV32MLAAttention = namespace[owner.name]
    v32_flashmla.install(module)
    fused_q, = (n for n in ast.walk(methods["_fused_attention"]) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == "fused_q")
    query, = (kw.value for kw in fused_q.keywords if kw.arg == "quantize_mqa")
    expected = ast.parse("self._fp8_kv and not use_mha", mode="eval").body
    assert ast.dump(query) == ast.dump(expected)
    layer = module.DeepseekV32MLAAttention(_config(), object(), "target")
    assert layer.attn_backend.get_name() == "FLASHMLA_SPARSE"
    assert not layer._fp8_kv
    assert layer._build_q_for_attn([1, 2], [3, 4], 1) == ([1], [3])


@pytest.mark.parametrize("family", ["glm_loop_text", "glm_loop_mtp"])
@pytest.mark.parametrize("backend", [None, "FLASHMLA_SPARSE"])
@pytest.mark.parametrize("dtype", ["fp8_ds_mla", "bfloat16", "auto"])
def test_dual_bank_constructor_delegates_per_layer(monkeypatch, family, backend, dtype):
    from hcu_adapter.bridges import vllm_sparse_flashmla as bridge

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(bridge, "require_available", lambda: None)
    monkeypatch.setattr(bridge, "op_disabled", lambda op: False)
    cfg = _engine(family)
    cfg.attention_config.backend = backend
    cfg.cache_config.cache_dtype = dtype
    cfg.cache_config.kv_cache_dtype_skip_layers = ["0"]
    cfg.fp8_query = False
    cfg.selected_backend = NS(get_name=lambda: "FLASHMLA_SPARSE")

    class Layer(_CoreAttention):
        supports_packed_sparse_banks = True

        def __init__(self, vllm_config, prefix):
            super().__init__(vllm_config, None, prefix, None,
                             attn_backend=ROCMAiterMLASparseBackend, index_group_builder=None)
            self._fp8_kv_needs_view = False
            self._fp8_kv = self.kv_cache_dtype == "fp8_ds_mla"

    v32_flashmla.install(NS(DeepseekV32MLAAttention=Layer,
                            ROCMAiterMLASparseBackend=ROCMAiterMLASparseBackend))
    for index, layer_dtype in enumerate(("auto", dtype)):
        cfg.dtype = layer_dtype
        layer = Layer(cfg, f"model.layers.{index}")
        assert layer.attn_backend is cfg.selected_backend
        assert layer.kv_cache_dtype == cfg.dtype
        assert layer._fp8_kv is False
    assert cfg.attention_config.backend == backend
    assert cfg.cache_config.cache_dtype == dtype


def test_skip_quantization_keeps_ordinary_v32_layer_unpacked(module):
    v32_flashmla.install(module)
    cfg = _config(dtype="auto", fp8_query=True)
    cfg.cache_config = NS(cache_dtype="fp8_ds_mla", kv_cache_dtype_skip_layers=["0"])
    skipped = module.DeepseekV32MLAAttention(cfg, None, "model.layers.0")
    assert not skipped._fp8_kv
    cfg.dtype = "fp8_ds_mla"
    packed = module.DeepseekV32MLAAttention(cfg, None, "model.layers.1")
    assert packed._fp8_kv


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("draft", [False, True])
def test_core_shuffled_cache_uses_shared_indexer(monkeypatch, heads, draft):
    from hcu_adapter.bridges import vllm_sparse_flashmla as provider
    from hcu_adapter.features.dsa import glm_sparse_indexer as dsa

    class Cache:
        @property
        def uses_shuffled_layout(self):
            pytest.fail("cache is not allocated in the constructor")

    class Layer(_CoreAttention):
        def __init__(self, vllm_config):
            super().__init__(vllm_config, None, None, None,
                             attn_backend=ROCMAiterMLASparseBackend, index_group_builder=None)
            self.indexer_op = vllm_config.op
            self.indexer = NS(n_head=vllm_config.model_config.hf_text_config.index_n_heads)
            self._fp8_kv_needs_view = False

    cfg = _engine("deepseek_v32" if heads == 64 else "glm_moe_dsa", draft)
    cfg.model_config.quantization = None
    cfg.dtype, cfg.fp8_query = "fp8_ds_mla", False
    cfg.selected_backend = NS(get_name=lambda: "FLASHMLA_SPARSE")
    cfg.model_config.hf_text_config.index_n_heads = heads
    cfg.op = NS(k_cache=Cache(), cache_layout=None, _hcu_glm_flashmla=False,
                skip_k_cache_insert=True, use_pcp=False)
    calls = []
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(provider, "op_disabled", lambda op: False)
    monkeypatch.setattr(provider, "require_available", lambda: None)
    monkeypatch.setattr(dsa, "prepare", lambda op, config: calls.append((op, config)))
    v32_flashmla.install(NS(DeepseekV32MLAAttention=Layer, DeepseekV32ROCmIndexerCache=Cache,
                            ROCMAiterMLASparseBackend=ROCMAiterMLASparseBackend))
    for obj, key, value in (
        (cfg.op, "k_cache", object()), (cfg.op, "cache_layout", "NORMAL"),
        (cfg.op, "use_pcp", True), (cfg.op, "skip_k_cache_insert", False),
        (cfg.model_config.hf_text_config, "index_n_heads", 16),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            assert not Layer(cfg).indexer_op._hcu_glm_flashmla
    assert not calls
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not Layer(cfg).indexer_op._hcu_glm_flashmla
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert Layer(cfg).indexer_op._hcu_glm_flashmla
    assert cfg.op._hcu_index_heads == heads
    Layer(cfg)
    assert calls == [(cfg.op, cfg)]


def test_auto_dual_banks_preserve_platform_boundaries(monkeypatch):
    from hcu_adapter.bridges import vllm_sparse_flashmla as bridge

    cfg = _engine("glm_loop_text")
    cfg.attention_config.backend = None
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(bridge, "require_available", lambda: pytest.fail("not applicable"))
    cfg.cache_config.cache_dtype = "fp8_e5m2"
    assert not v32_flashmla._selected(cfg, packed_banks=True)
    cfg.cache_config.cache_dtype = "auto"
    cfg.parallel_config.decode_context_parallel_size = 2
    assert not v32_flashmla._selected(cfg, packed_banks=True)
    cfg.parallel_config.decode_context_parallel_size = 1
    monkeypatch.setattr(bridge, "op_disabled", lambda op: True)
    assert not v32_flashmla._selected(cfg, packed_banks=True)
    monkeypatch.setattr(bridge, "op_disabled", lambda op: False)
    cfg.attention_config.backend = NS(name="OTHER")
    assert not v32_flashmla._selected(cfg, packed_banks=True)
