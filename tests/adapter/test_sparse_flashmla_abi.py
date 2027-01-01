# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Portable sparse FlashMLA ABI checks; no GPU or model qualification."""
from types import SimpleNamespace

import pytest
import torch

from hcu_adapter.kernels import vllm_sparse_flashmla_dtk as kernel


@pytest.fixture
def packed_config(monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor import custom_op
    from hcu_adapter.infra import hcu_env

    class Indexer:
        name = 'sparse_attn_indexer_kpool'

    class Pooled(Indexer):
        supports_packed_kpool = staticmethod(lambda cfg: True)

    monkeypatch.setitem(custom_op.op_registry, Indexer.name, Indexer)
    monkeypatch.setitem(custom_op.op_registry_oot, Indexer.__name__, Pooled)
    monkeypatch.setattr(rocm_aiter_ops, 'is_enabled', lambda: False)
    for name in ('top_k_per_row_prefill', 'top_k_per_row_decode'):
        if not hasattr(torch.ops._C, name):
            monkeypatch.setattr(torch.ops._C, name, object(), raising=False)
    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    monkeypatch.setattr(hcu_env, 'vllm_custom_ops_allowed', lambda: True)
    ns = SimpleNamespace
    text = ns(kv_lora_rank=512, qk_rope_head_dim=0,
              num_attention_heads=64, index_topk=2048, index_kpool=4, index_head_dim=128,
              index_n_heads=32, index_kpool_compress=True)
    parallel = ns(tensor_parallel_size=8, pipeline_parallel_size=1, data_parallel_size=1, nnodes=1,
                  prefill_context_parallel_size=1, decode_context_parallel_size=1,
                  enable_expert_parallel=True)
    return ns(model_config=ns(hf_text_config=text, dtype=torch.bfloat16),
              parallel_config=parallel, speculative_config=None,
              kernel_config=ns(sparse_indexer_topk_backend='auto'),
              cache_config=ns(cache_dtype='fp8_ds_mla'),
              attention_config=ns(backend='FLASHMLA_SPARSE', hisparse_config=None))


@pytest.mark.parametrize('tp,heads', [(4, 64), (8, 64), (2, 32), (8, 128)])
@pytest.mark.parametrize('ep', [False, True])
def test_packed_nope_requires_qualified_layout(monkeypatch, packed_config, tp, heads, ep):
    from hcu_adapter.infra import hcu_env

    cfg = packed_config
    ns = SimpleNamespace
    parallel = cfg.parallel_config
    parallel.tensor_parallel_size, parallel.enable_expert_parallel = tp, ep
    text = cfg.model_config.hf_text_config
    text.num_attention_heads = heads
    enabled = kernel.supports_packed_nope
    assert enabled(cfg)
    assert not enabled(None)
    assert not enabled(ns(model_config=ns(hf_text_config=ns(kv_lora_rank=512))))
    text.model_type = 'other'
    for method in ('slimquant_w4a8', 'compressed-tensors', 'hcu_channel_w4a8', 'fp8', None):
        cfg.model_config.quantization = method
        assert enabled(cfg)
    assert kernel.supports_glm5next_packed_nope(cfg, 'gfx938')
    with monkeypatch.context() as patch:
        patch.setattr(cfg, 'kv_transfer_config', ns(kv_role='kv_consumer'), raising=False)
        assert not enabled(cfg)
    for obj, attr, value in (
        (text, 'index_head_dim', 64), (text, 'qk_rope_head_dim', 64),
        (text, 'kv_lora_rank', 448), (text, 'index_topk', 1024),
        (text, 'index_n_heads', 16), (text, 'index_kpool_compress', False),
        (text, 'index_kpool', 1), (text, 'num_attention_heads', heads + 1),
        (text, 'num_attention_heads', tp * 12),
        (cfg.model_config, 'dtype', torch.float16), (cfg, 'speculative_config', object()),
        (parallel, 'nnodes', 2), (parallel, 'tensor_parallel_size', 1), (parallel, 'data_parallel_size', 2),
        (parallel, 'prefill_context_parallel_size', 2),
        (parallel, 'decode_context_parallel_size', 2), (parallel, 'pipeline_parallel_size', 2),
        (cfg.cache_config, 'cache_dtype', 'bfloat16'),
        (cfg.cache_config, 'cache_dtype', 'fp8_e5m2'),
        (cfg.attention_config, 'backend', None), (cfg.attention_config, 'hisparse_config', object()),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, attr, value)
            assert not enabled(cfg), attr
    with monkeypatch.context() as patch:
        patch.setenv('HCU_DISABLE_OPS', 'vllm_sparse_flashmla')
        assert not enabled(cfg)
    monkeypatch.setattr(hcu_env, 'vllm_custom_ops_allowed', lambda: False)
    assert not enabled(cfg)


@pytest.mark.parametrize('tp', [4, 8])
@pytest.mark.parametrize('topk', ['auto', 'torch', 'per_row'])
def test_packed_nope_checks_registered_kpool(monkeypatch, packed_config, tp, topk):
    import sys
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor import custom_op

    cfg = packed_config
    cfg.parallel_config.tensor_parallel_size = tp
    cfg.kernel_config.sparse_indexer_topk_backend = topk
    cfg.model_config.quantization = 'slimquant_w4a8'
    enabled = kernel.supports_packed_nope
    assert enabled(cfg)
    impl = custom_op.op_registry_oot['Indexer']
    monkeypatch.delattr(impl, 'supports_packed_kpool')

    # The old automatic provider asks Adapter about the same reader layout.
    def legacy(config):
        return (config.parallel_config.tensor_parallel_size == 4
                and kernel.supports_glm5next_packed_nope(config, 'gfx938'))

    monkeypatch.setattr(sys.modules[impl.__module__], '_eligible', legacy, raising=False)
    assert enabled(cfg) is (tp == 4 and topk == 'auto')
    monkeypatch.delitem(custom_op.op_registry_oot, 'Indexer')
    assert not enabled(cfg)
    monkeypatch.setattr(rocm_aiter_ops, 'is_enabled', lambda: True)
    assert enabled(cfg)
    cfg.kernel_config.sparse_indexer_topk_backend = 'flashinfer'
    assert not enabled(cfg)


@pytest.mark.parametrize('op', ['top_k_per_row_prefill', 'top_k_per_row_decode'])
def test_packed_nope_needs_core_topk(monkeypatch, packed_config, op):
    ops = SimpleNamespace(top_k_per_row_prefill=object(), top_k_per_row_decode=object())
    delattr(ops, op)
    monkeypatch.setattr(torch.ops, '_C', ops)
    assert not kernel.supports_packed_nope(packed_config)
    packed_config.kernel_config.sparse_indexer_topk_backend = 'torch'
    assert kernel.supports_packed_nope(packed_config) is (op == 'top_k_per_row_decode')


def vendor_sparse(q, kv, indices, sm_scale, d_v=512, attn_sink=None,
                  topk_length=None):
    return q[..., :d_v] + 1, 'maximum', 'lse'


def test_sparse_output_buffer_and_sink_reach_vendor():
    calls = []

    def provider(q, kv, indices, sm_scale, d_v=512, attn_sink=None,
                 topk_length=None):
        calls.append((q, kv, indices, sm_scale, d_v, attn_sink, topk_length))
        return vendor_sparse(q, kv, indices, sm_scale, d_v, attn_sink, topk_length)

    wrapped = kernel.sparse_entry(provider)
    q = torch.zeros(2, 64, 576, dtype=torch.bfloat16)
    kv, indices = object(), object()
    sinks, lengths = object(), object()
    out = torch.empty(2, 64, 512, dtype=q.dtype)
    result, maximum, lse = wrapped(q, kv, indices, .25,
        attn_sink=sinks, topk_length=lengths, out=out)
    assert result is out
    assert torch.equal(result, torch.ones_like(out))
    assert (maximum, lse) == ('maximum', 'lse')
    assert calls == [(q, kv, indices, .25, 512, sinks, lengths)]


def test_no_output_buffer_keeps_vendor_result_identity():
    expected = (object(), object(), object())
    wrapped = kernel.sparse_entry(lambda *args, **kwargs: expected)
    assert wrapped(None, None, None, .5) is expected


def test_private_bind_preserves_original_globals_and_defaults():
    def dependency():
        return 'original'

    # A real function namespace, not a mutation of the caller's module globals.
    namespace = {'dependency': dependency}
    exec('def native(value=3):\n return dependency(), value\n', namespace)
    original = namespace['native']
    bound = kernel.bind_native(original, {'dependency': lambda: 'vendor'})
    assert bound() == ('vendor', 3)
    assert original() == ('original', 3)
    assert bound.__code__ is original.__code__
    assert bound.__defaults__ is original.__defaults__
    assert namespace['dependency'] is dependency
    with pytest.raises(RuntimeError, match='anchor'):
        kernel.bind_native(original, {'missing': dependency})


def test_built_classes_retain_core_forward_metadata_and_sink_validation():
    """Actual installed Core classes; no constructor or native launch."""
    from vllm.models.hy_v4.nvidia.flashmla_sparse import (
        HYV4FlashMLASparseImpl as Native,
    )
    from vllm.v1.attention.backends.mla.flashmla_sparse import (
        FlashMLASparseMetadataBuilder as Builder,
    )
    vendor = SimpleNamespace(flash_mla_sparse_fwd=vendor_sparse,
        flash_mla_with_kvcache=lambda **kwargs: None,
        get_mla_metadata=lambda *args, **kwargs: None)
    backend = kernel.build_backend(vendor)
    impl, builder = backend.get_impl_cls(), backend.get_builder_cls()
    assert backend.get_name() == 'FLASHMLA_SPARSE'
    assert backend.supports_sink()
    assert not backend.supports_dcp()
    assert impl.forward_mqa is Native.forward_mqa
    # Main wraps construction for GLM current-stream top-k; keep its owner.
    assert Native in impl.__mro__
    assert impl._sinks_for_query is Native._sinks_for_query
    assert builder.build is Builder.build
    assert impl._bf16_flash_mla_kernel.__code__ is Native._bf16_flash_mla_kernel.__code__
    assert impl._fp8_flash_mla_kernel.__code__ is Native._fp8_flash_mla_kernel.__code__
    assert impl._bf16_flash_mla_kernel is Native._bf16_flash_mla_kernel
    assert impl._bf16_prefill_kernel.__code__ is Native._bf16_prefill_kernel.__code__
    assert impl._bf16_prefill_kernel.__globals__ is not Native._bf16_prefill_kernel.__globals__
    assert impl._fp8_flash_mla_kernel.__globals__['get_mla_metadata'] is vendor.get_mla_metadata
    assert impl._fp8_flash_mla_kernel.__globals__['flash_mla_with_kvcache'] is vendor.flash_mla_with_kvcache


def test_registration_uses_public_backend_registry_and_checks_owner(monkeypatch):
    import importlib
    from hcu_adapter.bridges import vllm_sparse_flashmla as bridge_module
    from hcu_adapter.bridges import vllm as host
    from hcu_adapter.infra import registry
    bridge = importlib.reload(bridge_module)
    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    monkeypatch.setattr(host, 'detect_hcu', lambda: host.HcuDetection(True, 'gfx938', ''))
    monkeypatch.setattr(host, '_installed_vllm_version', lambda: '0.33.0')
    monkeypatch.setattr(registry, '_RECORDS', {})
    monkeypatch.setattr(registry, '_BOUND', {})

    class Enum:
        current = 'stock.Backend'

        def is_overridden(self):
            return self.current != 'stock.Backend'

        def get_path(self):
            return self.current

        def get_class(self):
            return cls

    enum = Enum()
    def register(key, path):
        assert key is enum
        enum.current = path
    fake_registry = SimpleNamespace(AttentionBackendEnum=SimpleNamespace(FLASHMLA_SPARSE=enum),
                                    register_backend=register)
    monkeypatch.setattr(bridge, '_backend_registry', lambda: fake_registry)
    vendor = SimpleNamespace(flash_mla_sparse_fwd=vendor_sparse,
        flash_mla_with_kvcache=lambda **kwargs: None,
        get_mla_metadata=lambda: None)
    monkeypatch.setattr(bridge, '_native_provider', lambda: vendor)
    cls = type('Backend', (), {'__module__': 'hcu_adapter.kernels.vllm_sparse_flashmla_dtk'})
    monkeypatch.setattr(kernel, 'build_backend', lambda vendor: cls)
    assert bridge.install()
    assert enum.get_path() == bridge.BACKEND
    bridge.require_available()
    assert registry.get(bridge.OP)['mechanism'] == registry.MECH_SEAM
    enum.current = 'foreign.Backend'
    with pytest.raises(RuntimeError, match='owner|publication'):
        bridge.require_healthy()
    enum.current = bridge.BACKEND
    with pytest.raises(RuntimeError):
        bridge.require_healthy()
    importlib.reload(bridge)


def test_killed_registration_does_not_probe_vendor(monkeypatch):
    import importlib
    from hcu_adapter.bridges import vllm_sparse_flashmla as bridge_module
    bridge = importlib.reload(bridge_module)
    monkeypatch.setenv('HCU_DISABLE_OPS', bridge.OP)
    monkeypatch.setattr(bridge, '_native_provider', lambda: pytest.fail('vendor import'))
    assert bridge.install() is False
    with pytest.raises(RuntimeError, match='unavailable'):
        bridge.require_available()
    importlib.reload(bridge)


def test_index_group_uses_native_decode_capacity_not_prefill_budget(monkeypatch):
    from vllm.v1.attention.backends.mla import index_group
    import vllm.config
    cfg = SimpleNamespace(scheduler_config=SimpleNamespace(
        max_num_batched_tokens=98304, max_num_seqs=256),
        speculative_config=SimpleNamespace(num_speculative_tokens=3, max_num_new_slots_for_drafting=0),
        use_v2_model_runner=True, attention_config=SimpleNamespace(hisparse_config=None))
    monkeypatch.setattr(vllm.config, 'get_current_vllm_config', lambda: cfg)
    from unittest.mock import Mock
    # Keep the real meta allocations and isolate only device resources.
    ops = Mock(wraps=torch)
    ops.Stream = lambda device: object()
    ops.Event = object
    ops.int32 = torch.int32
    monkeypatch.setattr(index_group, 'torch', ops)
    logical = torch.empty((98304, 2048), dtype=torch.int32, device='meta')
    builder = kernel.make_index_group_builder(logical)
    group, _ = builder.register_layer(True, cfg)
    assert group.logical_topk_indices is logical
    assert group.physical_topk_indices.shape == (1025, 2048)
    assert group.valid_topk_counts.shape == (1025,)


def test_owned_mro_binds_capacity_without_changing_native_constructor():
    from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLACommonImpl
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl
    vendor = SimpleNamespace(flash_mla_sparse_fwd=vendor_sparse,
        flash_mla_with_kvcache=lambda **kwargs: None, get_mla_metadata=lambda: None)
    impl = kernel.build_backend(vendor).get_impl_cls()
    middle = impl.__mro__[impl.__mro__.index(FlashMLASparseImpl) + 1]
    assert middle is not SparseMLACommonImpl
    assert middle.__init__.__code__ is SparseMLACommonImpl.__init__.__code__
    assert middle.__init__.__globals__['SparseMLAIndexGroupBuilder'] is kernel.make_index_group_builder
    assert SparseMLACommonImpl.__init__.__globals__['SparseMLAIndexGroupBuilder'] is not kernel.make_index_group_builder


def test_prefill_larger_than_decode_capacity_uses_native_temporary_converter(monkeypatch):
    from vllm.v1.attention.backends.mla import index_group
    group = index_group.SparseMLAIndexGroup.__new__(index_group.SparseMLAIndexGroup)
    group.physical_topk_indices = torch.empty((3, 8), device='meta', dtype=torch.int32)
    logical = torch.empty((4, 8), device='meta', dtype=torch.int32)
    req_ids = torch.empty((4,), device='meta', dtype=torch.int32)
    table = torch.empty((2, 4), device='meta', dtype=torch.int32)
    calls = []
    sentinel = object()
    monkeypatch.setattr(index_group, 'triton_convert_req_index_to_global_index',
        lambda *args, **kwargs: calls.append((args, kwargs)) or sentinel)
    assert group._convert_once(0, logical, req_ids, table, 64,
        block_stride_rows=None, return_valid_counts=True) is sentinel
    assert calls[0][0] == (req_ids, table, logical)
    assert calls[0][1]['return_valid_counts'] is True
    assert 'out' not in calls[0][1]


@pytest.mark.parametrize('case,expected', [
    ('packed', True), ('skip_layer', True), ('bf16', True), ('follower', True),
    ('hisparse', False), ('subclass', False), ('no_group', False),
    ('pcp', False), ('dcp', False), ('disabled', False), ('op_disabled', False),
])
def test_plain_sparse_topk_is_not_bound_to_a_model_name(monkeypatch, case, expected):
    from vllm.models.hy_v4.nvidia.flashmla_sparse import HYV4FlashMLASparseImpl as Native
    from vllm.v1.attention.backends.mla import index_group, sparse_utils
    import vllm.config as config
    from hcu_adapter.infra import hcu_env, kill_switch

    monkeypatch.setattr(hcu_env, 'vllm_custom_ops_allowed', lambda: case != 'disabled')
    monkeypatch.setattr(kill_switch, 'op_disabled', lambda op: case == 'op_disabled')
    group_cls = (index_group.HiSparseMLAIndexGroup if case == 'subclass'
                 else index_group.SparseMLAIndexGroup)
    group = None if case == 'no_group' else object.__new__(group_cls)
    dtype = {'skip_layer': 'auto', 'bf16': 'bfloat16'}.get(case, 'fp8_ds_mla')
    calls = []
    def native_init(self, *args, **kwargs):
        calls.append((args, kwargs))
        self.index_group = group
        self.index_group_index = int(case == 'follower')
        self.kv_cache_dtype = kwargs['kv_cache_dtype']
        self.group_conversion_decode_only = False
    monkeypatch.setattr(Native, '__init__', native_init)
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=object() if case == 'hisparse' else None),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=2 if case == 'pcp' else 1,
                                        decode_context_parallel_size=2 if case == 'dcp' else 1))
    monkeypatch.setattr(config, 'get_current_vllm_config', lambda: cfg)
    vendor = SimpleNamespace(flash_mla_sparse_fwd=vendor_sparse,
        flash_mla_with_kvcache=lambda **kwargs: None,
        get_mla_metadata=lambda *args, **kwargs: None)
    impl = kernel.build_backend(vendor).get_impl_cls()
    value = impl(16, 576, kv_cache_dtype=dtype)
    assert calls == [((16, 576), {'kv_cache_dtype': dtype})]
    assert value.kv_cache_dtype == dtype
    assert value._sync_topk is expected
    assert value.group_conversion_decode_only is expected
    assert value.index_group is (None if expected else group)
    if not expected:
        return
    # AOT tracing must not reach a stream event. Preserve physical stride,
    # effective query rows and valid counts, including for a reused logical row.
    value.record_logical_topk_ready()
    logical = torch.empty((2, 8), device='meta', dtype=torch.int32)
    metadata = SimpleNamespace(req_id_per_token=[0, 1, 2], block_table=object(), block_size=64)
    monkeypatch.setattr(sparse_utils, 'triton_convert_req_index_to_global_index',
                        lambda *a, **kw: (a, kw))
    args, kwargs = value._convert_logical_to_physical_topk(
        logical, metadata, block_stride_rows=80, return_valid_counts=True)
    assert args == ([0, 1], metadata.block_table, logical)
    assert kwargs == dict(BLOCK_SIZE=64, BLOCK_STRIDE_ROWS=80,
                          NUM_TOPK_TOKENS=8, return_valid_counts=True)


@pytest.mark.parametrize('dtype', [None, 'auto', 'float16', 'bfloat16', 'fp8_e5m2', 'fp8_ds_mla'])
def test_nope_checks_effective_layer_cache_dtype(monkeypatch, dtype):
    from vllm.models.hy_v4.nvidia.flashmla_sparse import HYV4FlashMLASparseBackend

    vendor = SimpleNamespace(flash_mla_sparse_fwd=vendor_sparse,
        flash_mla_with_kvcache=lambda **kwargs: None, get_mla_metadata=lambda: None)
    backend = kernel.build_backend(vendor)
    monkeypatch.setattr(HYV4FlashMLASparseBackend, 'supports_combination',
                        classmethod(lambda cls, *args, **kwargs: 'native reason'))
    args = (torch.bfloat16, dtype, 64, True, False, True, False, SimpleNamespace(major=9))
    assert backend.supports_combination(576, *args) == 'native reason'
    result = backend.supports_combination(512, *args)
    if dtype == 'fp8_ds_mla':
        assert result == 'native reason'
        assert 'BF16' in backend.supports_combination(512, torch.float16, *args[1:])
    else:
        assert 'fp8_ds_mla' in result


@pytest.mark.parametrize('positional', [False, True])
def test_cached_nope_backend_rechecks_current_config_before_native_init(
        monkeypatch, positional, packed_config):
    import vllm.config as config
    from vllm.model_executor import custom_op
    from vllm.models.hy_v4.nvidia.flashmla_sparse import HYV4FlashMLASparseImpl as Native

    ns = SimpleNamespace
    cfg = packed_config
    cfg.model_config.hf_text_config.model_type = 'glm5_next_text'
    monkeypatch.setattr(config, 'get_current_vllm_config', lambda: cfg)
    monkeypatch.setattr(config, 'get_current_vllm_config_or_none', lambda: cfg)
    calls = []
    monkeypatch.setattr(Native, '__init__', lambda self, *a, **kw: calls.append((a, kw)))
    vendor = ns(flash_mla_sparse_fwd=vendor_sparse, flash_mla_with_kvcache=lambda **kw: None,
                get_mla_metadata=lambda: None)
    backend = kernel.build_backend(vendor)
    impl = backend.get_impl_cls()

    def build(size, dtype='fp8_ds_mla'):
        if positional:
            return impl(8, size, 1., 1, None, None, dtype)
        return impl(num_heads=8, head_size=size, kv_cache_dtype=dtype)

    assert 512 in backend.get_supported_head_sizes()
    build(512)
    with pytest.raises(ValueError, match='local query heads'):
        impl(num_heads=16, head_size=512, kv_cache_dtype='fp8_ds_mla')
    with monkeypatch.context() as patch:
        patch.setattr(custom_op, 'op_registry_oot', {})
        assert backend.get_supported_head_sizes() == [576]
        assert 'KPool' in backend.supports_combination(512, torch.bfloat16, 'fp8_ds_mla')
        with pytest.raises(ValueError, match='D512.*KPool.*Plugin'):
            build(512)
    with pytest.raises(ValueError, match='D512.*fp8_ds_mla.*layer'):
        build(512, 'auto')
    for attr, value in (('index_n_heads', 16), ('index_kpool_compress', False)):
        with monkeypatch.context() as patch:
            patch.setattr(cfg.model_config.hf_text_config, attr, value)
            with pytest.raises(ValueError, match='D512'):
                build(512)
    cfg.speculative_config = ns(method='mtp', num_speculative_tokens=3, enable_adaptive_verification=False)
    with pytest.raises(ValueError, match='D512.*without MTP'):
        build(512)
    build(576)
    assert len(calls) == 2


@pytest.mark.parametrize("role,pcp,dp", [("kv_producer", 8, 1), ("kv_consumer", 1, 8)])
def test_packed_nope_pd(monkeypatch, role, pcp, dp):
    from hcu_adapter.bridges import vllm as bridge
    from hcu_adapter.infra import hcu_env
    from vllm import config
    from vllm.models.hy_v4.nvidia.flashmla_sparse import (
        HYV4FlashMLASparseImpl as Native,
    )

    monkeypatch.setattr(hcu_env, "vllm_custom_ops_allowed", lambda: True)
    ns = SimpleNamespace
    text = ns(model_type="glm5_next_text", kv_lora_rank=512, qk_rope_head_dim=0,
              index_kpool=4, n_routed_experts=288)
    pc = ns(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=dp,
            prefill_context_parallel_size=pcp, decode_context_parallel_size=1,
            enable_expert_parallel=True, all2all_backend="deepep_low_latency")
    transfer = ns(kv_role=role, kv_connector="MooncakeConnector")
    if role == "kv_producer":
        transfer.kv_connector_module_path = "hcu_vllm_das.glm_pcp"
    cfg = ns(model_config=ns(hf_text_config=text, dtype=torch.bfloat16, enforce_eager=pcp == 8,
                             quantization="hcu_glm5next_pd_channel_fp8"),
             parallel_config=pc, kernel_config=ns(moe_backend="deep_gemm"),
             cache_config=ns(cache_dtype="fp8_ds_mla"), attention_config=ns(hisparse_config=None),
             speculative_config=ns(method="mtp", num_speculative_tokens=3),
             kv_transfer_config=transfer)
    assert not kernel.supports_packed_nope(cfg)
    assert kernel.supports_glm5next_packed_nope(cfg, "gfx938")
    assert not kernel.supports_glm5next_packed_nope(cfg, "gfx936")
    for obj, key, value in [(cfg.model_config, "quantization", "compressed-tensors"),
                            (cfg.kernel_config, "moe_backend", "auto"),
                            (pc, "all2all_backend", "allgather_reducescatter"),
                            (text, "n_routed_experts", 256),
                            (cfg.speculative_config, "num_speculative_tokens", 1),
                            (pc, "data_parallel_size", 4), (text, "kv_lora_rank", 448),
                            (cfg.cache_config, "cache_dtype", "auto"),
                            (cfg.kv_transfer_config, "kv_connector", "other")]:
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            assert not kernel.supports_glm5next_packed_nope(cfg, "gfx938")

    monkeypatch.setattr(config, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(bridge, "detect_hcu", lambda: ns(architecture="gfx938"))
    monkeypatch.setattr(Native, "__init__", lambda self, *a, **kw: None)
    vendor = ns(flash_mla_sparse_fwd=vendor_sparse, flash_mla_with_kvcache=lambda **kw: None,
                get_mla_metadata=lambda: None)
    impl = kernel.build_backend(vendor).get_impl_cls()
    impl(head_size=512, kv_cache_dtype="fp8_ds_mla")
    with pytest.raises(ValueError, match="D512.*fp8_ds_mla.*layer") as error:
        impl(head_size=512, kv_cache_dtype="auto")
    assert "without MTP" not in str(error.value)
    pc.data_parallel_size = 4
    with pytest.raises(ValueError, match="D512.*P/D"):
        impl(head_size=512, kv_cache_dtype="fp8_ds_mla")


@pytest.mark.parametrize("hisparse", [None, object()])
@pytest.mark.parametrize("pcp,dcp,dtype", [(1, 1, "fp8_ds_mla"), (2, 1, "fp8_ds_mla"),
                                           (1, 2, "fp8_ds_mla"), (1, 1, "auto")])
def test_builder_draft_update_uses_attention_config(monkeypatch, hisparse, pcp, dcp, dtype):
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseMetadataBuilder

    def init(self, spec, names, config, device):
        self.pcp_world_size = pcp
        self.dcp_world_size = dcp

    monkeypatch.setattr(FlashMLASparseMetadataBuilder, "__init__", init)
    vendor = SimpleNamespace(flash_mla_sparse_fwd=vendor_sparse,
                             flash_mla_with_kvcache=lambda **kw: None,
                             get_mla_metadata=lambda *a, **kw: None)
    builder = kernel.build_backend(vendor).get_builder_cls()
    cfg = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=hisparse),
                          cache_config=SimpleNamespace(cache_dtype=dtype))
    metadata = builder(None, ["layer"], cfg, "cpu")
    assert metadata.use_hisparse is (hisparse is not None)
    expected = hisparse is None and pcp == dcp == 1 and dtype == "fp8_ds_mla"
    assert metadata.supports_draft_decode_metadata_update is expected
