"""Vendor ABI for official vLLM unquantized AITER experts on validated HCU.

No operator is published by importing this module or querying config support.
Raw checkpoint weights remain raw across official loading/reload and vendor
per-shape selection. This bridge does not change the global AITER gates.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from importlib import import_module

import torch

from hcu_adapter.infra.runtime_lifecycle import ProcessLocalLifecycle

_PUBLICATION = ProcessLocalLifecycle(runtime_action="vllm-aiter-moe-publication")
_OP = None
_OP_STATE = "empty"
LOG = logging.getLogger("hcu.adapter.vllm.moe")


def _requested(architecture, backend):
    from vllm import envs
    from hcu_adapter.bridges.vllm_capabilities import use_local_aiter_moe

    return use_local_aiter_moe(
        architecture, backend,
        auto_enabled=(backend == "auto" and envs.VLLM_ROCM_USE_AITER
                      and envs.VLLM_ROCM_USE_AITER_MOE),
    )


def _vendor_mask_size(architecture, core_mask_size):
    """Core appends a sentinel that gfx936 excludes from the AITER mask."""
    return core_mask_size - 1 if architecture == "gfx936" else core_mask_size


def _default_clamp(activation, limit):
    # Core and the vendor swiglustep operator default to a post-SiLU
    # clamp of 7.0. The raw fused_moe ABI cannot override that limit.
    return limit in ((None, 7.0) if activation.value == "swiglustep" else (None, 0.0))


@lru_cache(maxsize=1024)
def _raw_layout_support(
    pid, architecture, dtype, experts, hidden, intermediate, topk, activation, global_experts=None
):
    """Query vendor layout feasibility once per process/config, never execute.

    Called after semantic admission in the model worker. Startup padding does
    not import AITER or initialize a device. Runtime routing remains vendor-owned.
    """
    try:
        router = import_module("aiter.fused_moe_router")
    except ImportError as error:
        return False, f"HCU AITER raw-layout capability API unavailable: {error}"
    if not callable(getattr(router, "FusedMoeProblem", None)) or not callable(
        getattr(router, "feasible_layouts", None)
    ):
        return False, "HCU AITER raw-layout capability API unavailable"
    vendor_experts = (
        experts if global_experts is None else _vendor_mask_size(architecture, global_experts)
    )
    problem = router.FusedMoeProblem(
        arch=architecture, M=1, topk=topk, E=vendor_experts,
        model_dim=hidden, inter_dim=intermediate, dtype=dtype,
        q_dtype_a="none", q_dtype_w="none", quant_kind="none",
        quant_type="no", g1u1=True, activation=activation,
        weight_layout="raw", local_E=experts, is_ep=global_experts is not None,
    )
    try:
        layouts = router.feasible_layouts(problem)
    except NotImplementedError as error:
        return False, f"HCU AITER raw-layout capability refused: {error}"
    if "raw" not in layouts:
        return False, (
            f"HCU AITER has no raw-weight route for {architecture}, {dtype}, "
            f"E={experts}, H={hidden}, N={intermediate}, topk={topk}, {activation}"
        )
    return True, None


def _uses_raw_experts():
    from packaging.version import Version
    from hcu_adapter.bridges.vllm import _installed_vllm_version

    return Version(_installed_vllm_version() or "0").release[:2] == (0, 36)


@lru_cache(maxsize=1)
def _compatibility_for_process(pid):
    from hcu_adapter.infra import hcu_env

    return HcuUnquantizedAiterCompatibility(hcu_env.arch_name(), raw_experts=_uses_raw_experts())


def get_compatibility():
    return _compatibility_for_process(os.getpid())


def configure_padding_policy(moe_backend):
    """Keep valid padded routes before workers spawn/cached env reads begin."""
    from vllm import envs

    from hcu_adapter.infra import hcu_env

    if not _requested(hcu_env.arch_name(), moe_backend):
        return
    value, _source = hcu_env.resolve("VLLM_MOE_SKIP_PADDING", host="vllm")
    os.environ["VLLM_MOE_SKIP_PADDING"] = "0"
    LOG.info(
        "HCU AITER padded routes: VLLM_MOE_SKIP_PADDING=0 (was %s, %s)", value, _source
    )
    if envs.VLLM_MOE_SKIP_PADDING:
        raise RuntimeError("HCU AITER padding policy must run before env caching")


def _publish_operator() -> None:
    global _OP, _OP_STATE
    if _OP_STATE == "ready":
        return
    if _OP_STATE != "empty":
        raise RuntimeError("incomplete HCU AITER publication; use a fresh process")
    # Refusal precedes all imports/registration and survives BaseException/fork.
    _OP_STATE = "incomplete"

    @torch.library.custom_op(
        "hcu_adapter::vllm_aiter_unquantized_moe",
        mutates_args=(),
        device_types="cuda",
    )
    def execute(
        hidden: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
        expert_mask: torch.Tensor | None,
        activation: str,
    ) -> torch.Tensor:
        from aiter import QuantType
        from aiter.fused_moe import fused_moe

        return fused_moe(
            hidden,
            w1,
            w2,
            weights,
            ids,
            expert_mask=expert_mask,
            # The public string ABI represents swiglustep. ActivationType
            # only has Silu and Gelu and cannot preserve the post-SiLU clamp.
            activation=activation,
            quant_type=QuantType(0),
            dtype=hidden.dtype,
            swiglu_limit=None,
        )

    @execute.register_fake
    def fake(hidden, w1, w2, weights, ids, expert_mask, activation):
        return torch.empty_like(hidden)

    _OP = execute
    _OP_STATE = "ready"


class HcuUnquantizedAiterCompatibility:
    """Public platform provider with vendor-owned unquantized capabilities."""

    supports_pre_processed_weights = False

    def __init__(self, architecture: str, *, raw_experts=True):
        self.architecture = architecture
        self.raw_experts = raw_experts

    def _legacy_ep4(self, experts, hidden, width, topk, parallel):
        """Retain the original EP4 IPC contract, including auto and FP16."""
        return (
            self.architecture == "gfx938" and parallel.ep_size == 4 and topk == 8
            and (experts, hidden, width) in ((128, 4096, 1536), (256, 3072, 1024))
        )

    def requires_expert_mask(self, num_experts, hidden_size, intermediate_size, topk, parallel):
        """Validate the static EP partition before querying the installed router."""
        if (not parallel.use_ep or parallel.enable_eplb
                or parallel.ep_size <= 1 or not 0 <= parallel.ep_rank < parallel.ep_size
                or num_experts % parallel.ep_size or not 0 < topk <= num_experts
                or min(hidden_size, intermediate_size) <= 0
                or (parallel.tp_size, parallel.dp_size, parallel.pcp_size, parallel.sp_size)
                != (1, 1, 1, 1)):
            return False
        if self._legacy_ep4(num_experts, hidden_size, intermediate_size, topk, parallel):
            return True
        if parallel.all2all_backend != "allgather_reducescatter":
            return False
        if self.raw_experts:
            # Both mask ABIs use equal shards. _vendor_mask_size handles
            # the sentinel, and the installed router decides layout support.
            return self.architecture in ("gfx936", "gfx938") and parallel.ep_size in (2, 4, 8)
        if self.architecture == "gfx936":
            # Earlier Core platform providers own their kernel and layout.
            # Preserve the qualified legacy IPC cases on that seam.
            return (parallel.ep_size, num_experts, hidden_size, intermediate_size, topk) in (
                (2, 128, 2048, 768, 8),
                (2, 256, 2048, 512, 8),
                (8, 256, 3072, 1536, 8),
                (8, 256, 3072, 1024, 8),
                (8, 128, 4096, 1536, 8),
                (8, 512, 2560, 640, 10),
            )
        return (
            self.architecture == "gfx938" and parallel.ep_size == 2
            and (num_experts, hidden_size, intermediate_size, topk) in (
                (128, 2048, 768, 8), (256, 2048, 512, 8),
            )
        )

    def supports_pre_processed_weights_for_config(self, moe):
        parallel = moe.moe_parallel_config
        if parallel.use_ep and not self._legacy_ep4(
            moe.num_logical_experts, moe.hidden_dim, moe.intermediate_size_per_partition,
            moe.experts_per_token, parallel,
        ):
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation

            if (moe.moe_backend != "aiter" or moe.in_dtype != torch.bfloat16
                    or not (moe.activation == MoEActivation.SILU
                            or self.raw_experts and moe.activation == MoEActivation.SWIGLUSTEP)
                    or moe.num_experts != moe.num_logical_experts):
                return False
        return self.requires_expert_mask(
            moe.num_logical_experts, moe.hidden_dim,
            moe.intermediate_size_per_partition, moe.experts_per_token, parallel,
        ) and moe.num_local_experts == moe.num_logical_experts // parallel.ep_size

    def supports_config(self, moe_config):
        from vllm import envs
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        m = moe_config
        if not _requested(self.architecture, m.moe_backend):
            return False, "HCU AITER MoE requires an enabled backend and supported HCU"
        if envs.VLLM_MOE_SKIP_PADDING:
            return False, "HCU AITER requires startup normalization of padded routes"
        if m.in_dtype not in (torch.bfloat16, torch.float16):
            return False, "HCU AITER requires BF16/FP16 activations and weights"
        step = self.raw_experts and m.activation == MoEActivation.SWIGLUSTEP
        if not step and m.activation not in (MoEActivation.SILU, MoEActivation.GELU):
            return False, "HCU AITER does not support this gated activation"
        if m.has_bias or m.is_lora_enabled:
            return False, "HCU AITER does not support expert bias or LoRA"
        if getattr(m, "apply_router_weight_on_input", False):
            return False, "HCU AITER router-weight-on-input is unsupported"
        p = m.moe_parallel_config
        ep_supported = self.supports_pre_processed_weights_for_config(m)
        if (p.use_ep and not ep_supported) or p.enable_eplb or p.dp_size != 1 or p.pcp_size != 1:
            return False, (
                f"HCU AITER unsupported MoE partition: arch={self.architecture}, "
                f"EP={p.ep_size}, DP={p.dp_size}, PCP={p.pcp_size}, EPLB={p.enable_eplb}, "
                f"experts={m.num_logical_experts}, local={m.num_local_experts}, "
                f"backend={m.moe_backend}, all2all={p.all2all_backend}"
            )
        if p.use_ep:
            # Core builds the mask for gated activations only when its global
            # AITER gate is active. Explicit backend selection bypasses that gate.
            from vllm._aiter_ops import rocm_aiter_ops

            if not rocm_aiter_ops.is_fused_moe_enabled() and not _has_ep4_method():
                return False, "HCU AITER EP requires expert_mask from Core or das_hcu_aiter_ep4"
        # 0.36 renamed the shared-expert request. Unknown layouts fail closed.
        shared = getattr(m, "is_fused_shared_expert_requested", None)
        if shared is None:
            shared = m.aiter_fmoe_shared_expert_enabled
        if shared:
            return False, "HCU AITER shared expert fusion is not validated"
        if (
            m.hidden_dim_unpadded != m.hidden_dim
            or m.intermediate_size_per_partition_unpadded
            != m.intermediate_size_per_partition
            or m.intermediate_pad not in (None, 0)
            or m.tp_shard_with_padding
        ):
            return False, "HCU AITER padded weights are not supported"
        n = m.intermediate_size_per_partition
        alignment = 64 if n <= 192 else 128
        if m.hidden_dim % 32 or n % alignment:
            return False, "HCU AITER dimensions would require weight padding"
        if not _default_clamp(m.activation, m.swiglu_limit) or any(
            value is not None
            for value in (
                m.swiglu_alpha,
                m.swiglu_beta,
                m.activation_situ_beta,
                m.activation_situ_linear_beta,
            )
        ):
            return False, "HCU AITER activation parameters are unsupported"
        return _raw_layout_support(
            os.getpid(), self.architecture,
            "bf16" if m.in_dtype == torch.bfloat16 else "fp16",
            m.num_local_experts, m.hidden_dim, n, m.experts_per_token,
            m.activation.value,
            m.num_logical_experts + 1 if ep_supported else None,
        )

    @staticmethod
    def _validate_raw_weights(w1, w2):
        for weight in (w1, w2):
            if getattr(weight, "is_shuffled", False) or getattr(
                weight, "weight_layout", "raw"
            ) not in (None, "raw"):
                raise ValueError("HCU AITER requires canonical raw weight layout")
            if weight.dtype not in (torch.bfloat16, torch.float16):
                raise ValueError("HCU AITER requires BF16/FP16 weights")

    def convert_weights(self, moe_config, w13_weight, w2_weight):
        supported, reason = self.supports_config(moe_config)
        if not supported:
            raise ValueError(reason)
        self._validate_raw_weights(w13_weight, w2_weight)
        return w13_weight, w2_weight

    @staticmethod
    def prepare():
        # Called only when the official selected expert is constructed, also
        # for preprocessed weights. Partial publication is latched, not retried.
        _PUBLICATION.run_once("vllm-aiter-moe-publication", _publish_operator)

    def apply(
        self,
        moe_config,
        quant_config,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        _PUBLICATION.require_runtime_healthy()
        if _OP_STATE != "ready":
            raise RuntimeError("HCU AITER operator must be prepared before apply")
        supported, reason = self.supports_config(moe_config)
        if not supported:
            raise ValueError(reason)
        self._validate_raw_weights(w1, w2)
        if (
            (moe_config.moe_parallel_config.use_ep != (expert_map is not None))
            or expert_tokens_meta is not None
            or apply_router_weight_on_input
            or a1q_scale is not None
            or a2_scale is not None
            or global_num_experts not in (-1, moe_config.num_logical_experts)
            or activation != moe_config.activation
            or quant_config.w1_scale is not None
            or quant_config.w2_scale is not None
            or quant_config.w1_bias is not None
            or quant_config.w2_bias is not None
            or quant_config.gemm1_alpha is not None
            or quant_config.gemm1_beta is not None
            or not _default_clamp(activation, quant_config.gemm1_clamp_limit)
        ):
            raise NotImplementedError("unsupported HCU unquantized AITER apply ABI")
        if expert_map is not None and (
            expert_map.shape != (moe_config.num_logical_experts + 1,)
            or expert_map.dtype != torch.int32
            or expert_map.device != hidden_states.device
            or not expert_map.is_contiguous()
        ):
            raise ValueError("Invalid HCU AITER expert mask")
        if hidden_states.dtype != w1.dtype or w2.dtype != w1.dtype:
            raise ValueError("HCU AITER input/weight dtype mismatch")
        if (
            hidden_states.ndim != 2
            or w1.ndim != 3
            or w2.ndim != 3
            or w1.shape
            != (
                moe_config.num_local_experts,
                2 * moe_config.intermediate_size_per_partition,
                moe_config.hidden_dim,
            )
            or w2.shape
            != (
                w1.shape[0],
                moe_config.hidden_dim,
                moe_config.intermediate_size_per_partition,
            )
            or hidden_states.shape[1] != moe_config.hidden_dim
            or topk_ids.shape != topk_weights.shape
            or topk_ids.shape != (hidden_states.shape[0], moe_config.experts_per_token)
            or output.shape != hidden_states.shape
            or output.dtype != hidden_states.dtype
            or not all(
                t.is_contiguous()
                for t in (hidden_states, w1, w2, topk_ids, topk_weights)
            )
            or not all(
                t.device == hidden_states.device
                for t in (w1, w2, topk_ids, topk_weights, output)
            )
        ):
            raise ValueError("unsupported HCU AITER tensor geometry/storage")
        if _OP is None:
            raise RuntimeError("HCU AITER operator must be prepared before apply")
        if expert_map is not None:
            size = _vendor_mask_size(self.architecture, expert_map.shape[0])
            if size != expert_map.shape[0]:
                expert_map = expert_map[:size]
        result = _OP(
            hidden_states,
            w1,
            w2,
            topk_weights.to(torch.float32),
            topk_ids.to(torch.int32),
            expert_map,
            activation.value,
        )
        output.copy_(result)


_IPC_METHOD = None


def _install_expert_mask(layer, moe):
    """Build the mask once from the actual Core placement, before IPC export."""
    mapping = layer._expert_map
    if layer.expert_mask is not None:
        mask = layer.expert_mask
        if (mapping is None or mask.shape != (moe.num_logical_experts + 1,)
                or mask.dtype != torch.int32 or not mask.is_contiguous()
                or mask.device != mapping.device):
            raise ValueError("Unexpected Core expert mask for HCU EP")
        return
    if (mapping is None or mapping.shape != (moe.num_logical_experts,)
            or mapping.dtype != torch.int32):
        raise ValueError("Unexpected Core expert placement for HCU EP")
    # AITER reserves one additional invalid routing slot. Meta construction
    # keeps the shape until the loader maps the producer's registered buffer.
    mask = mapping.new_zeros(moe.num_logical_experts + 1)
    mask[:-1].copy_(mapping >= 0)
    layer.expert_mask = mask


def _raw_experts(provider):
    """Retain Core's kernel, reduction and per-layer expert-mask protocol."""
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterUnquantizedExperts,
    )

    class HcuRawExperts(AiterUnquantizedExperts):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            provider.prepare()

        def apply(self, *args, **kwargs):
            return provider.apply(self.moe_config, self.quant_config, *args, **kwargs)

    return HcuRawExperts


def _ipc_method(core, *, use_raw_experts=False):
    class HcuUnquantizedFusedMoEMethod(core.UnquantizedFusedMoEMethod):
        def __init__(self, moe):
            self._hcu_ep_mask = False
            self._hcu_raw = None
            # Stock 0.36 selects AMD shuffled experts and no longer asks the
            # platform for an unquantized provider. Use the public OOT owner
            # only after admission by config and the installed layout router.
            if use_raw_experts and moe.moe_backend in ("auto", "aiter"):
                provider = get_compatibility()
                if _requested(provider.architecture, moe.moe_backend):
                    supported, reason = provider.supports_config(moe)
                    if supported:
                        core.FusedMoEMethodBase.__init__(self, moe)
                        self._hcu_raw = provider
                        self._hcu_ep_mask = moe.moe_parallel_config.use_ep
                        self.unquantized_backend = core.UnquantizedMoeBackend.AITER
                        self.experts_cls = _raw_experts(provider)
                        self.supports_pre_processed_weights = True
                        return
                    if moe.moe_backend == "aiter":
                        raise ValueError(reason)
            super().__init__(moe)
            if use_raw_experts:
                return
            if self.unquantized_backend != core.UnquantizedMoeBackend.AITER:
                return
            provider = core.current_platform.get_unquantized_aiter_moe_compatibility()
            if not isinstance(provider, HcuUnquantizedAiterCompatibility):
                return
            if provider.supports_pre_processed_weights_for_config(self.moe):
                supported, reason = provider.supports_config(self.moe)
                if not supported:
                    raise ValueError(reason)
                self.supports_pre_processed_weights = True
                self._hcu_ep_mask = True

        def _maybe_pad_weight(self, weight):
            if self._hcu_raw is not None:
                return weight
            return super()._maybe_pad_weight(weight)

        def _setup_kernel(self, layer, w13, w2):
            if self._hcu_raw is None:
                return super()._setup_kernel(layer, w13, w2)
            self._hcu_raw.convert_weights(self.moe, w13, w2)
            if self.moe_kernel is None:
                self._init_moe_kernel(layer)

        def create_weights(self, layer, *args, **kwargs):
            # Core 0.36 records this policy on RoutedExperts, not FusedMoEConfig.
            if self._hcu_raw is not None and getattr(layer, "apply_router_weight_on_input", False):
                if self.moe.moe_backend != "auto":
                    raise ValueError("HCU AITER router-weight-on-input is unsupported")
                # Auto would retry AITER under the same environment flags. Ask
                # Core for its Triton variant without changing sibling layers.
                from copy import copy

                fallback = copy(self.moe)
                fallback.moe_backend = "triton"
                self.unquantized_backend, self.experts_cls = core.select_unquantized_moe_backend(
                    moe_config=fallback,
                )
                self._hcu_raw = None
                self._hcu_ep_mask = False
            super().create_weights(layer, *args, **kwargs)
            if self._hcu_ep_mask:
                _install_expert_mask(layer, self.moe)

    return HcuUnquantizedFusedMoEMethod


def _has_ep4_method():
    if _IPC_METHOD is None:
        return False
    from vllm.model_executor.custom_op import maybe_get_oot_by_class
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod as original,
    )

    return maybe_get_oot_by_class(original) is _IPC_METHOD and _IPC_METHOD.name == original.name


def check_ipc_method():
    if not _has_ep4_method():
        raise RuntimeError("HCU unquantized MoE OOT owner changed")


def check_ipc_slot():
    """Refuse an existing OOT owner before the companion changes any binding."""
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod as original,
    )

    if _IPC_METHOD is not None:
        check_ipc_method()
    elif type(original.__new__(original)) is not original:
        raise RuntimeError("Unquantized MoE already has an OOT owner")


def install_ipc_method():
    """Use the official class registry, including already imported aliases."""
    global _IPC_METHOD
    from vllm.model_executor.layers.fused_moe import unquantized_fused_moe_method as core
    from hcu_adapter.infra import registry

    check_ipc_slot()
    if _IPC_METHOD is not None:
        return
    original = core.UnquantizedFusedMoEMethod
    replacement = _ipc_method(core, use_raw_experts=_uses_raw_experts())
    original.register_oot(replacement)
    # The OOT registry indexes by class name, but CustomOp.enabled() and
    # compilation statistics use the public operator name.
    replacement.name = original.name
    _IPC_METHOD = replacement
    check_ipc_method()
    registry.register(
        op="vllm_aiter_ep_ipc", impl="native", mechanism=registry.MECH_SEAM,
        target="vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method.UnquantizedFusedMoEMethod",
        source=__name__, detail="HCU EP4 expert masks and raw IPC admission",
    )
