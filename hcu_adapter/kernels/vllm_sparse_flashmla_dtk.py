# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Restore Core's sparse FlashMLA calls using the DTK vendor ABI.

The native metadata builder, cache reader/writer, PCP path, query padding and
sink handling remain Core-owned. Private function namespaces bind the vendor
callables and Core's existing decode-row capacity helper; no Core module global
or source is rewritten.
Remove these bindings when Core exposes an operator-provider seam.
"""
from __future__ import annotations

from contextvars import ContextVar
from copy import copy

from hcu_adapter.infra.native_namespace import bind_native


def _packed_nope_layout(cfg):
    """Core pads BF16 NoPE queries for the DTK D576 packed-cache reader.

    The sparse bridge validates the device and vendor ABI at registration.
    Projection weights never enter this attention kernel.
    """
    import torch

    from hcu_adapter.infra.hcu_env import vllm_custom_ops_allowed
    from hcu_adapter.infra.kill_switch import op_disabled

    model = getattr(cfg, 'model_config', None)
    text = getattr(model, 'hf_text_config', None)
    if not (
        getattr(cfg, 'kv_transfer_config', None) is None
        and getattr(text, 'kv_lora_rank', None) == 512
        and getattr(text, 'qk_rope_head_dim', None) == 0
        and getattr(text, 'index_n_heads', None) == 32
        and getattr(text, 'index_head_dim', None) == 128
        and getattr(text, 'index_topk', None) == 2048
        and getattr(text, 'index_kpool', None) == 4
        and getattr(text, 'index_kpool_compress', False)
        and model.dtype == torch.bfloat16
        and cfg.cache_config.cache_dtype == 'fp8_ds_mla'
        and cfg.attention_config.hisparse_config is None
        and vllm_custom_ops_allowed() and not op_disabled('vllm_sparse_flashmla')
    ):
        return False

    pc = cfg.parallel_config
    backend = cfg.attention_config.backend
    # TP shards the query heads. The compressed index has 32 replicated heads.
    heads = getattr(text, 'num_attention_heads', None)
    tp = pc.tensor_parallel_size
    return (
        getattr(backend, 'name', backend) == 'FLASHMLA_SPARSE'
        and isinstance(heads, int) and tp > 0 and heads % tp == 0
        and heads // tp in (8, 16)
        and getattr(pc, 'nnodes', 1) == 1
        and pc.pipeline_parallel_size == pc.data_parallel_size == 1
        and pc.prefill_context_parallel_size == pc.decode_context_parallel_size == 1
        and cfg.speculative_config is None
    )


_legacy_probe = ContextVar('packed_nope_legacy_probe', default=None)


def _registered_kpool_supports(cfg, topk):
    """Check the indexer Core will instantiate, without importing the Plugin."""
    import sys

    from vllm.model_executor.custom_op import maybe_get_oot_by_class, op_registry

    original = op_registry.get('sparse_attn_indexer_kpool')
    if original is None:
        return False
    owner = maybe_get_oot_by_class(original)
    if (owner is original or not isinstance(owner, type)
            or not issubclass(owner, original) or owner.name != original.name):
        return False
    supports = getattr(owner, 'supports_packed_kpool', None)
    if callable(supports):
        return supports(cfg)
    # Older automatic providers may ask us to check the reader layout again.
    legacy = getattr(sys.modules.get(owner.__module__), '_eligible', None)
    if topk != 'auto' or not callable(legacy):
        return False
    token = _legacy_probe.set(cfg)
    try:
        return legacy(cfg)
    finally:
        _legacy_probe.reset(token)


def _kpool_rejection(cfg):
    import torch
    from vllm._aiter_ops import rocm_aiter_ops

    topk = cfg.kernel_config.sparse_indexer_topk_backend
    native = rocm_aiter_ops.is_enabled()
    if topk not in ('auto', 'per_row', 'torch', 'persistent') and not (
        topk == 'aiter' and native and rocm_aiter_ops.is_indexer_top_k_enabled()
    ):
        return f'HCU NoPE D512 KPool cannot use sparse_indexer_topk_backend={topk!r}'
    # Prefill uses the native row kernel independently of the decode choice.
    decode = {'auto': 'top_k_per_row_decode', 'per_row': 'top_k_per_row_decode',
              'persistent': 'persistent_topk'}.get(topk)
    for op in ('top_k_per_row_prefill', decode):
        if op and not hasattr(torch.ops._C, op):
            return f'HCU NoPE D512 KPool requires vLLM _C.{op}'
    if native or _legacy_probe.get() is cfg or _registered_kpool_supports(cfg, topk):
        return None
    return (f'HCU NoPE D512 requires a registered KPool indexer for '
            f'sparse_indexer_topk_backend={topk!r} when Core AITER is disabled. '
            'Install a compatible Plugin.')


def supports_packed_nope(cfg):
    return _packed_nope_layout(cfg) and _kpool_rejection(cfg) is None


def supports_glm5next_packed_nope(cfg, architecture=None):
    """Keep the dedicated Mooncake/DeepEP path outside ordinary TP dispatch."""
    kv = getattr(cfg, 'kv_transfer_config', None)
    if kv is None:
        return supports_packed_nope(cfg)

    import torch

    from hcu_adapter.infra.hcu_env import vllm_custom_ops_allowed
    from hcu_adapter.infra.kill_switch import op_disabled

    model = cfg.model_config
    text = model.hf_text_config
    if (getattr(model, 'quantization', None) != 'hcu_glm5next_pd_channel_fp8'
            or getattr(text, 'model_type', None) != 'glm5_next_text'
            or getattr(kv, 'kv_connector', None) != 'MooncakeConnector'):
        return False
    if architecture is None:
        from hcu_adapter.bridges.vllm import detect_hcu
        architecture = detect_hcu().architecture
    pc = cfg.parallel_config
    dims = pc.prefill_context_parallel_size, pc.data_parallel_size
    role = getattr(kv, 'kv_role', None)
    spec = getattr(cfg, 'speculative_config', None)
    return (
        architecture == 'gfx938' and vllm_custom_ops_allowed()
        and not op_disabled('vllm_sparse_flashmla')
        and model.dtype == torch.bfloat16 and cfg.cache_config.cache_dtype == 'fp8_ds_mla'
        and cfg.attention_config.hisparse_config is None
        and (text.kv_lora_rank, text.qk_rope_head_dim, text.index_kpool) == (512, 0, 4)
        and getattr(text, 'n_routed_experts', None) == 288
        and pc.tensor_parallel_size == pc.pipeline_parallel_size == pc.decode_context_parallel_size == 1
        and pc.enable_expert_parallel and pc.all2all_backend == 'deepep_low_latency'
        and cfg.kernel_config.moe_backend == 'deep_gemm'
        and (spec is None or (spec.method == 'mtp' and spec.num_speculative_tokens == 3))
        and ((role == 'kv_producer' and model.enforce_eager and dims == (8, 1)
              and getattr(kv, 'kv_connector_module_path', None) == 'hcu_vllm_das.glm_pcp')
             or (role == 'kv_consumer' and dims == (1, 8)))
    )


def sparse_entry(provider):
    """Older DTK providers lack Core's optional destination-buffer argument."""
    def sparse(q, kv, indices, sm_scale, d_v=512, attn_sink=None,
               topk_length=None, out=None):
        result = provider(q, kv, indices, sm_scale, d_v, attn_sink, topk_length)
        if out is None:
            return result
        output, maximum, lse = result
        out.copy_(output)
        return out, maximum, lse
    return sparse


def make_index_group_builder(logical_topk_indices):
    """Use Core's decode-row bound for its persistent conversion tables."""
    from vllm.config import get_current_vllm_config
    from vllm.v1.attention.backends.mla.index_group import (
        SparseMLAIndexGroupBuilder, get_sparse_mla_index_group_max_rows,
    )
    rows = get_sparse_mla_index_group_max_rows(get_current_vllm_config())
    return SparseMLAIndexGroupBuilder(logical_topk_indices, max_decode_rows=rows)


class _QueryWorkspaceConfig:
    """Constructor-local query capacity; all other config reads stay native."""

    def __init__(self, original, rows):
        self.original = original
        self.scheduler_config = copy(original.scheduler_config)
        self.scheduler_config.max_num_batched_tokens = rows

    def __getattr__(self, name):
        return getattr(self.original, name)


def bind_query_workspace_constructor(constructor, query_rows):
    """Bound native Q/output reservations without shrinking global KV gathers."""
    anchors = ('get_current_vllm_config', 'get_prefill_workspace_size')
    if any(name not in constructor.__code__.co_names for name in anchors):
        raise RuntimeError('HY4 query workspace constructor anchor changed')
    get_config = constructor.__globals__[anchors[0]]
    get_kv_rows = constructor.__globals__[anchors[1]]

    def query_config():
        cfg = get_config()
        rows = query_rows(cfg)
        if rows is None:
            return cfg
        if type(rows) is not int or not 0 < rows <= cfg.scheduler_config.max_num_batched_tokens:
            raise ValueError('Invalid HY4 query workspace row capacity')
        return _QueryWorkspaceConfig(cfg, rows)

    def kv_workspace_size(cfg):
        original = cfg.original if isinstance(cfg, _QueryWorkspaceConfig) else cfg
        return get_kv_rows(original)

    return bind_native(constructor, {
        anchors[0]: query_config, anchors[1]: kv_workspace_size})


def _pcp_query_rows(cfg):
    from hcu_adapter.features.hy4.pcp_profile import matches, local_profile_tokens
    return local_profile_tokens(cfg) if matches(cfg) else None


def _current_stream_topk(logical_topk, metadata, *, block_stride_rows, return_valid_counts):
    from vllm.v1.attention.backends.mla.sparse_utils import (
        triton_convert_req_index_to_global_index,
    )
    return triton_convert_req_index_to_global_index(
        metadata.req_id_per_token[:logical_topk.shape[0]],
        metadata.block_table,
        logical_topk,
        BLOCK_SIZE=metadata.block_size,
        BLOCK_STRIDE_ROWS=block_stride_rows,
        NUM_TOPK_TOKENS=logical_topk.shape[1],
        return_valid_counts=return_valid_counts,
    )


def build_boltops_backend(vendor):
    """Keep Core's BF16 reader and metadata for both prefill and decode."""
    from vllm.models.hy_v4.nvidia.flashmla_sparse import (
        HYV4FlashMLASparseBackend as NativeBackend,
        HYV4FlashMLASparseImpl as NativeImpl,
    )

    class HcuSparseFlashMLAImpl(NativeImpl):
        supports_pcp = supports_dcp = False
        _bf16_prefill_kernel = bind_native(NativeImpl._bf16_prefill_kernel,
            {'flash_mla_sparse_fwd': sparse_entry(vendor.flash_mla_sparse_fwd)})

    class HcuSparseFlashMLABackend(NativeBackend):
        supported_kv_cache_dtypes = ['auto', 'bfloat16']

        @classmethod
        def supports_hisparse(cls):
            return False

        @classmethod
        def supports_sink(cls):
            return False

        @staticmethod
        def get_impl_cls():
            return HcuSparseFlashMLAImpl

    return _publish_classes(HcuSparseFlashMLAImpl, HcuSparseFlashMLABackend)


def build_backend(vendor):
    from vllm.model_executor.layers.attention.sparse_mla_attention import SparseMLACommonImpl
    from vllm.models.hy_v4.nvidia.flashmla_sparse import (
        HYV4FlashMLASparseBackend as NativeBackend,
        HYV4FlashMLASparseImpl as NativeImpl,
    )
    from vllm.v1.attention.backends.mla.flashmla_sparse import (
        FlashMLASparseImpl, FlashMLASparseMetadataBuilder as NativeBuilder,
    )
    from vllm.v1.attention.ops.metadata import compute_token_to_req_indices

    class HcuIndexCapacityImpl(SparseMLACommonImpl):
        __init__ = bind_native(SparseMLACommonImpl.__init__,
            {'SparseMLAIndexGroupBuilder': make_index_group_builder})

    class HcuQueryCapacityImpl(FlashMLASparseImpl):
        __init__ = bind_query_workspace_constructor(
            FlashMLASparseImpl.__init__, _pcp_query_rows)

    class HcuSparseFlashMLAImpl(NativeImpl, HcuQueryCapacityImpl, HcuIndexCapacityImpl):
        _sync_topk = False

        def __init__(self, *args, **kwargs):
            from vllm.config import get_current_vllm_config
            from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroup
            from hcu_adapter.infra.hcu_env import vllm_custom_ops_allowed
            from hcu_adapter.infra.kill_switch import op_disabled
            cfg = get_current_vllm_config()
            # Core's selector cache does not distinguish ordinary MTP from
            # no speculation. Recheck before allocating any native workspace.
            head_size = args[1] if len(args) > 1 else kwargs.get('head_size')
            if head_size == 512:
                dtype = args[6] if len(args) > 6 else kwargs.get('kv_cache_dtype')
                if dtype != 'fp8_ds_mla':
                    raise ValueError('HCU NoPE D512 requires fp8_ds_mla for this layer')
                if _packed_nope_layout(cfg):
                    reason = _kpool_rejection(cfg)
                    if reason:
                        raise ValueError(reason)
                    heads = args[0] if args else kwargs.get('num_heads')
                    total = cfg.model_config.hf_text_config.num_attention_heads
                    if heads != total // cfg.parallel_config.tensor_parallel_size:
                        raise ValueError('HCU NoPE D512 local query heads disagree with TP sharding')
                elif not supports_glm5next_packed_nope(cfg):
                    raise ValueError('HCU NoPE D512 requires BF16 queries, packed KV, compressed KPool '
                                     'and 8/16 local heads without MTP or a supported P/D configuration')
            super().__init__(*args, **kwargs)
            parallel = cfg.parallel_config
            # Dynamo cannot restore logical_topk_ready's external Event across
            # AOT graphs. Convert the same logical rows on the consumer stream.
            # Only plain groups can be detached: HiSparse owns host cache state.
            self._sync_topk = (
                head_size == 576
                and type(getattr(self, 'index_group', None)) is SparseMLAIndexGroup
                and cfg.attention_config.hisparse_config is None
                and parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
                and vllm_custom_ops_allowed() and not op_disabled('vllm_sparse_flashmla')
            )
            if self._sync_topk:
                self.group_conversion_decode_only = True
                self.index_group = None

        def forward_packed_bank(self, q, cache, logical, metadata):
            """Read an explicit logical KV bank and return output and natural LSE (T,H)."""
            import torch
            from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseMetadata
            from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

            rows, stride = flat_kv_row_view(cache, metadata.block_size)
            if (self.kv_cache_dtype != "fp8_ds_mla" or rows.shape[-1] != 656
                    or rows.element_size() != 1
                    or q.dtype != torch.bfloat16 or q.shape[-1] != 576
                    or logical.shape[0] != q.shape[0]):
                raise ValueError("Packed sparse banks require BF16 D576 queries and 656-byte KV")
            # The converted indices already include the physical stride. Pass
            # flat storage in 64-token kernel pages so gaps are counted once.
            pages = rows.view(-1, 64, rows.shape[-1])
            # A window and a prefix may share the query but never a page
            # table, top-k conversion workspace or width-dependent schedule.
            slots = _current_stream_topk(
                logical, metadata, block_stride_rows=stride, return_valid_counts=False)
            kernel = FlashMLASparseMetadata.FP8KernelMetadata(
                scheduler_metadata=vendor.get_mla_metadata()[0],
                dummy_block_table=None, cache_lens=None)
            out, lse = self._fp8_flash_mla_kernel(
                q.unsqueeze(0), pages, slots.unsqueeze(0), kernel)
            empty = ~(slots >= 0).any(dim=1)
            return (out[0].masked_fill(empty[:, None, None], 0),
                    lse[0].T.masked_fill(empty[:, None], -torch.inf))

        def _convert_logical_to_physical_topk(
            self, logical_topk_indices, attn_metadata, *, block_stride_rows, return_valid_counts
        ):
            if not self._sync_topk:
                return super()._convert_logical_to_physical_topk(
                    logical_topk_indices, attn_metadata,
                    block_stride_rows=block_stride_rows, return_valid_counts=return_valid_counts,
                )
            return _current_stream_topk(
                logical_topk_indices, attn_metadata,
                block_stride_rows=block_stride_rows, return_valid_counts=return_valid_counts,
            )

        # DTK reports the key-only LSE with sinks. Do not advertise the native
        # CUDA DCP merge until its single-sink normalization is restored.
        supports_dcp = False
        # In 0.36 Core splits BF16 prefill from its optional CUDA-only
        # FlashInfer decode fast path. Retain that dispatcher and its guards.
        if hasattr(NativeImpl, '_bf16_prefill_kernel'):
            _bf16_prefill_kernel = bind_native(NativeImpl._bf16_prefill_kernel,
                {'flash_mla_sparse_fwd': sparse_entry(vendor.flash_mla_sparse_fwd)})
            # With topk_length Core requests a new schedule inside the kernel.
            _fp8_flash_mla_kernel = bind_native(NativeImpl._fp8_flash_mla_kernel, {
                'flash_mla_with_kvcache': vendor.flash_mla_with_kvcache,
                'get_mla_metadata': vendor.get_mla_metadata,
            })
        else:
            _bf16_flash_mla_kernel = bind_native(NativeImpl._bf16_flash_mla_kernel,
                {'flash_mla_sparse_fwd': sparse_entry(vendor.flash_mla_sparse_fwd)})
            _fp8_flash_mla_kernel = bind_native(NativeImpl._fp8_flash_mla_kernel,
                {'flash_mla_with_kvcache': vendor.flash_mla_with_kvcache})

    class HcuSparseFlashMLAMetadataBuilder(NativeBuilder):
        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)
            # v0.36 determines HiSparse from the attention config. The HCU
            # PCP workspace also uses this flag to exclude host-backed layers.
            self.use_hisparse = vllm_config.attention_config.hisparse_config is not None
            self.supports_draft_decode_metadata_update = (
                self.pcp_world_size == self.dcp_world_size == 1
                and not self.use_hisparse
                and vllm_config.cache_config.cache_dtype == 'fp8_ds_mla')

        def update_draft_decode_metadata(self, metadata):
            if not self.supports_draft_decode_metadata_update:
                return super().update_draft_decode_metadata(metadata)
            rows = metadata.num_decode_tokens
            if (rows == metadata.num_actual_tokens == metadata.num_prefills == 0):
                return
            if (metadata.num_prefills != 0
                    or rows != metadata.num_actual_tokens
                    or rows != metadata.num_decodes
                    or metadata.max_query_len != 1
                    or metadata.decode_max_query_len != 1):
                raise ValueError('DTK draft update requires uniform one-token decode metadata')
            # Seq lengths, slots and block tables already view runner buffers.
            # FP8 sparse scheduling uses fixed max-model cache lengths and no
            # topk_length; causal validity comes from the changing indices.
            # Only the builder-owned token/request map needs regeneration.
            compute_token_to_req_indices(metadata.query_start_loc,
                metadata.req_id_per_token, rows, rows)

        _build_fp8_mixed_decode_prefill = bind_native(
            NativeBuilder._build_fp8_mixed_decode_prefill,
            {'get_mla_metadata': vendor.get_mla_metadata})
        _build_fp8_separate_prefill_decode = bind_native(
            NativeBuilder._build_fp8_separate_prefill_decode,
            {'get_mla_metadata': vendor.get_mla_metadata})

    class HcuSparseFlashMLABackend(NativeBackend):
        @classmethod
        def get_supported_head_sizes(cls):
            from vllm.config import get_current_vllm_config_or_none

            if (512 in super().get_supported_head_sizes()
                    and supports_glm5next_packed_nope(get_current_vllm_config_or_none())):
                return [576, 512]
            return [576]

        @classmethod
        def supports_combination(cls, head_size, dtype, kv_cache_dtype, *args, **kwargs):
            # Core resolves skipped layers to 'auto' even if the global cache
            # uses the packed D576 layout. Only that layout pads NoPE queries.
            if head_size == 512:
                import torch
                from vllm.config import get_current_vllm_config_or_none

                if kv_cache_dtype != 'fp8_ds_mla':
                    return 'HCU NoPE D512 requires fp8_ds_mla for this layer'
                if dtype != torch.bfloat16:
                    return 'HCU NoPE D512 requires BF16 queries for this layer'
                cfg = get_current_vllm_config_or_none()
                if _packed_nope_layout(cfg):
                    reason = _kpool_rejection(cfg)
                    if reason:
                        return reason
            return super().supports_combination(head_size, dtype, kv_cache_dtype, *args, **kwargs)

        @staticmethod
        def get_impl_cls():
            return HcuSparseFlashMLAImpl

        @staticmethod
        def get_builder_cls():
            return HcuSparseFlashMLAMetadataBuilder

    return _publish_classes(HcuSparseFlashMLAImpl, HcuSparseFlashMLAMetadataBuilder,
                            HcuSparseFlashMLABackend)


def _publish_classes(*classes):
    # The public backend registry resolves this stable import path. No other
    # Core model/implementation class is rebound or replaced.
    for cls in classes:
        cls.__qualname__ = cls.__name__
        globals()[cls.__name__] = cls
    return classes[-1]
