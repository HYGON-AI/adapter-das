# SPDX-License-Identifier: Apache-2.0
"""Restore the vLLM 0.33 GLM-5.3 ROCm indexer entry point on gfx938."""

from dis import get_instructions
import logging
import os
from threading import RLock
from types import FunctionType, SimpleNamespace

from packaging.version import Version

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec
from hcu_adapter.infra import registry as adapter_registry
from hcu_adapter.infra.hcu_env import resolve
from hcu_adapter.infra.kill_switch import op_disabled

LOG = logging.getLogger(__name__)
CAPABILITY = "glm53-gfx938-sparse-attention"
_OP = "vllm_glm53_sparse_attention"
_BINDING = "vllm.models.glm5next.amd.sparse_indexer.SparseAttnIndexerKpool"
_MLA_PATH = "hcu_adapter.bridges.vllm_glm53_mla.Glm53SparseMLABackend"
_lock = RLock()
_owner = None
_failed = False


def _reset_lock():
    global _lock
    _lock = RLock()


os.register_at_fork(after_in_child=_reset_lock)


def _copy_indexer(function, namespace):
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    result.__annotations__ = function.__annotations__
    return result


def _bind_indexer_logits(pool, plain, capture_wrapper, fused, pooled_paged=None):
    """Bind GLM prefill and pooled decode logits without replacing core globals."""
    native_module = "vllm.v1.attention.ops.rocm_aiter_mla_sparse"
    native_name = "rocm_fp8_mqa_logits"
    paged_name = "rocm_fp8_paged_mqa_logits"
    body = getattr(pool, "__wrapped__", None)
    plain_body = getattr(plain, "__wrapped__", None)
    if (body is None or plain_body is None
            or not any(op.opname == "IMPORT_FROM" and op.argval == native_name
                                for op in get_instructions(body))
            or not any(op.opname == "LOAD_GLOBAL" and op.argval == native_name
                       for op in get_instructions(plain_body))):
        raise RuntimeError("vLLM GLM prefill logits binding changed")
    if pooled_paged is not None and not any(
        op.opname == "IMPORT_FROM" and op.argval == paged_name for op in get_instructions(body)
    ):
        raise RuntimeError("vLLM GLM pooled decode logits binding changed")
    builtins = body.__builtins__.copy()
    original_import = builtins["__import__"]
    local_provider = SimpleNamespace(rocm_fp8_mqa_logits=fused)
    if pooled_paged is not None:
        local_provider.rocm_fp8_paged_mqa_logits = pooled_paged

    def import_for_glm(name, globals=None, locals=None, fromlist=(), level=0):
        if name == native_module and level == 0 and (
            fromlist == (native_name,) or (pooled_paged is not None and fromlist == (paged_name,))
        ):
            return local_provider
        return original_import(name, globals, locals, fromlist, level)

    builtins["__import__"] = import_for_glm
    pooled_namespace = dict(body.__globals__, __builtins__=builtins)
    plain_namespace = dict(plain_body.__globals__, rocm_fp8_mqa_logits=fused)
    return (capture_wrapper(_copy_indexer(body, pooled_namespace)),
            capture_wrapper(_copy_indexer(plain_body, plain_namespace)))


def _make_fused_prefill_logits(torch, fused_prefill_mqa_logits):
    def logits(q, kv, weights, starts, ends):
        k, scales = kv
        if (q.ndim != 3 or q.shape[1:] != (32, 128)
                or q.dtype != torch.float8_e4m3fn or k.ndim != 2 or k.shape[1] != 128
                or k.dtype != q.dtype or scales.dtype != torch.float32
                or scales.numel() != k.shape[0] or weights.dtype != torch.float32
                or weights.shape != q.shape[:2] or starts.dtype != torch.int32
                or ends.dtype != torch.int32 or starts.shape != (q.shape[0],)
                or ends.shape != starts.shape
                or any(t.device != q.device for t in (k, scales, weights, starts, ends))):
            raise ValueError("GLM-5.3 fused prefill MQA requires FP8 H32/D128 and per-key FP32 scales")
        if q.shape[0] == 0 or k.shape[0] == 0:
            return q.new_empty((q.shape[0], k.shape[0]), dtype=torch.float32)
        return fused_prefill_mqa_logits(q, (k, scales), weights, starts, ends)

    return logits


def _make_pooled_paged_logits(stock, ps16):
    def logits(q, cache, weights, lengths, table, schedule, max_model_len, *, compress_ratio=1):
        # Only the KPool helper reaches this binding. Its ROCm writer uses
        # PS16 for multiposition pages and an ordinary row for page size one.
        if cache.ndim == 4 and cache.shape[1] > 1 and cache.shape[1] % 16 == 0:
            return ps16(q, cache, weights, lengths, table, max_model_len)
        return stock(q, cache, weights, lengths, table, schedule, max_model_len,
                     compress_ratio=compress_ratio)

    return logits


def _adapt_indexer(original, pool_indexer, plain_indexer, encode_layer_name, tensor_type):
    class HcuGlm53Indexer(original):
        def forward_hip(
            self, hidden_states, q_quant, k, weights, *, gate_score=None,
            compress_ape=None, index_kpool=1, positions=None,
        ):
            if self.use_fp4_cache or not isinstance(q_quant, tensor_type):
                raise NotImplementedError("GLM-5.3 gfx938 indexer requires FP8 cache and query")
            if index_kpool <= 1:
                # gfx938 does not publish the AITER torch.ops wrapper. The
                # official implementation contains its own ROCm fallbacks.
                return plain_indexer(
                    hidden_states, encode_layer_name(self.k_cache.prefix),
                    self.k_cache.kv_cache, q_quant, k, weights,
                    self.quant_block_size, self.scale_fmt, self.topk_tokens,
                    self.head_dim, self.max_pool_len, self.max_total_seq_len,
                    self.topk_indices_buffer,
                    skip_k_cache_insert=self.skip_k_cache_insert,
                )
            tail = self.tail_cache
            return pool_indexer(
                hidden_states, self.k_cache.prefix, self.k_cache.kv_cache,
                q_quant, None, k, weights, self.quant_block_size,
                self.scale_fmt, self.topk_tokens, self.head_dim,
                self.max_pool_len, self.max_total_seq_len,
                self.topk_indices_buffer, self.skip_k_cache_insert,
                use_fp4_cache=False, gate_score=gate_score,
                compress_ape=compress_ape, index_kpool=index_kpool,
                positions=positions, tail_kv_cache=tail.kv_cache if tail else None,
                tail_prefix=tail.prefix if tail else None,
                topk_backend=self.topk_backend,
            )

    return HcuGlm53Indexer


class _LightOpMQAUnavailable(RuntimeError):
    pass


def _lightop_mqa():
    from lightop import op
    from lightop.attention import mqa_logits, paged_mqa_logits

    if not all(callable(getattr(op, name, None)) for name in (
        "fp8_mqa_logits_bf16_scores", "fp8_paged_mqa_logits_ps16",
    )) or not all(callable(fn) for fn in (mqa_logits, paged_mqa_logits)):
        raise _LightOpMQAUnavailable(
            "GLM-5.3 LightOp MQA requires the BF16-score and PS16 native APIs"
        )
    return mqa_logits, paged_mqa_logits


def _mqa_provider_for_policy(mode):
    if mode in ("triton", "lightop"):
        return mode
    if mode != "auto":
        raise ValueError("HCU_GLM53_MQA_IMPL must be auto, triton or lightop")
    try:
        _lightop_mqa()
    except (ImportError, OSError, _LightOpMQAUnavailable):
        return "triton"
    return "lightop"


def _select_mqa_provider(mode):
    if mode == "triton":
        from hcu_adapter.kernels.glm53_mqa_logits_triton import fused_prefill_mqa_logits
        from hcu_adapter.kernels.glm53_paged_mqa_logits_triton import paged_mqa_ps16

        return fused_prefill_mqa_logits, paged_mqa_ps16
    if mode != "lightop":
        raise ValueError("invalid GLM-5.3 MQA provider")

    mqa_logits, paged_mqa_logits = _lightop_mqa()

    def prefill(q, kv, weights, starts, ends):
        keys, scales = kv
        return mqa_logits(q, keys, weights, starts, ends, scales.reshape(-1),
                          clean_logit=True, round_scores_bf16=True)

    def paged(q, cache, weights, lengths, table, columns):
        return paged_mqa_logits(q, cache, weights, lengths, table, None, columns,
                                cache_layout="ps16")

    return prefill, paged


def check_health():
    with _lock:
        if _failed or _owner is None or _owner[0] != os.getpid():
            raise ExtensionCommitError("GLM-5.3 indexer has no healthy local owner")
        _, registry, original, replacement, mla_backend, policy, provider = _owner
        if op_disabled(_OP) or resolve("HCU_GLM53_MQA_IMPL")[0] != policy:
            raise ExtensionCommitError("GLM-5.3 MQA policy changed; restart the process")
        record = adapter_registry.get(_OP)
        if record is None or record.get("implementation") != provider:
            raise ExtensionCommitError("GLM-5.3 MQA dispatch record changed")
        if registry.get(original.__name__) is not replacement:
            raise ExtensionCommitError("GLM-5.3 indexer OOT registry owner changed")
        if mla_backend.get_path() != _MLA_PATH:
            raise ExtensionCommitError("GLM-5.3 sparse MLA registry owner changed")


def activate(context):
    global _owner, _failed
    if CAPABILITY not in context.requested_capabilities:
        raise RuntimeError("GLM-5.3 gfx938 indexer requires the GLM-5.3 sparse attention capability")
    if op_disabled(_OP):
        raise RuntimeError("GLM-5.3 sparse attention disabled via HCU_DISABLE_OPS")
    version = Version(context.vllm_version or "0")
    if version.epoch or version.release[:2] != (0, 33):
        raise RuntimeError("GLM-5.3 gfx938 indexer requires vLLM 0.33")

    from hcu_adapter.bridges.vllm import detect_hcu
    from vllm.platforms import current_platform

    device = detect_hcu()
    if not device.detected or device.architecture != "gfx938" or not current_platform.is_rocm():
        raise RuntimeError("GLM-5.3 indexer requires real ROCm gfx938")

    import torch
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.models.glm5next.amd.sparse_indexer import (
        SparseAttnIndexerKpool,
        sparse_attn_indexer_kpool,
    )
    from vllm.utils.torch_utils import _encode_layer_name
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        rocm_aiter_sparse_attn_indexer,
        rocm_fp8_paged_mqa_logits,
    )

    from hcu_adapter.bridges.vllm_glm53_mla import Glm53SparseMLABackend

    mla_backend = AttentionBackendEnum.ROCM_AITER_MLA_SPARSE
    if f"{Glm53SparseMLABackend.__module__}.{Glm53SparseMLABackend.__name__}" != _MLA_PATH:
        raise RuntimeError("GLM-5.3 sparse MLA backend path changed")

    with _lock:
        if _failed:
            raise ExtensionCommitError("GLM-5.3 indexer publication previously failed")
        if _owner is not None:
            check_health()
            return
        original = SparseAttnIndexerKpool
        key = original.__name__
        if key in op_registry_oot:
            raise RuntimeError("GLM-5.3 indexer registry already has a foreign owner")
        if mla_backend.is_overridden():
            raise RuntimeError("GLM-5.3 sparse MLA registry already has a foreign owner")
        policy = resolve("HCU_GLM53_MQA_IMPL")[0]
        provider = _mqa_provider_for_policy(policy)
        prefill, paged = _select_mqa_provider(provider)
        pool, plain = _bind_indexer_logits(
            sparse_attn_indexer_kpool, rocm_aiter_sparse_attn_indexer, eager_break_during_capture,
            _make_fused_prefill_logits(torch, prefill),
            _make_pooled_paged_logits(rocm_fp8_paged_mqa_logits, paged),
        )
        replacement = _adapt_indexer(original, pool, plain, _encode_layer_name, torch.Tensor)
        try:
            with adapter_registry.registration_transaction():
                adapter_registry.register(_OP, provider, _BINDING, adapter_registry.MECH_SEAM,
                                          source=__name__)
                original.register_oot()(replacement)
                replacement.name = original.name
                register_backend(mla_backend, _MLA_PATH)
                _owner = (os.getpid(), op_registry_oot, original, replacement,
                          mla_backend, policy, provider)
                check_health()
        except BaseException as error:
            _failed = True
            _owner = None
            # The Adapter transaction restores its own records. Also undo
            # any vLLM entries we published, including a write before a raise.
            try:
                try:
                    if mla_backend.is_overridden() and mla_backend.get_path() == _MLA_PATH:
                        mla_backend.clear_override()
                finally:
                    if op_registry_oot.get(key) is replacement:
                        del op_registry_oot[key]
            except BaseException as rollback_error:
                raise ExtensionCommitError(
                    "GLM-5.3 indexer registry rollback failed"
                ) from rollback_error
            raise ExtensionCommitError("GLM-5.3 indexer registry publication failed") from error
        LOG.info("GLM-5.3 MQA provider=%s (policy=%s)", provider, policy)


def extension_spec():
    return ExtensionSpec(
        name="glm53_kpool_indexer", api_version=1, priority=60,
        capabilities=frozenset({CAPABILITY}), activate=activate, check_health=check_health,
    )
