# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Unified HCU host bridge for vLLM 0.36 Humming linear and MoE backends.

Enables upstream `--linear-backend humming`, `--linear-backend-per-quant`,
`--moe-backend humming`, and `--quantization humming` on validated HCU
architectures (`gfx936`, `gfx938`) without modifying vLLM source code or
altering `--linear-backend auto` / `--moe-backend auto` defaults.

All hardware eligibility, FP8 weight architecture guards (`gfx938` only),
master-switch (`VLLM_HCU_USE_CUSTOM_OPS`), and kill-switch (`HCU_DISABLE_OPS`)
checks flow through `hcu_adapter.kernels.humming_dtk`.
"""
from __future__ import annotations

from functools import wraps
import sys
from importlib import import_module
import inspect
import logging
from typing import Any

from hcu_adapter.bridges.vllm_capabilities import (
    supports_humming_fp8_weights,
)
from hcu_adapter.kernels import humming_dtk

_LOG = logging.getLogger("hcu.adapter")
_MARKER = "_hcu_vllm_humming_installed"


def _is_fp8_quant_key(key: Any) -> bool:
    if key is None:
        return False
    dtype = getattr(key, "dtype", key)
    return humming_dtk.is_fp8_weight_dtype(dtype)


class _HcuPermuteScratch:
    """Lightweight GPU scratch descriptor compatible with HummingGroupedExperts."""

    def __init__(self, num_experts: int, num_local_experts: int, device):
        self.num_experts = int(num_experts)
        self.num_local_experts = int(num_local_experts)
        self.device = device


def _hcu_get_moe_permute_scratch(*, num_experts: int, num_local_experts: int, device):
    return _HcuPermuteScratch(num_experts, num_local_experts, device)


def _hcu_moe_prepare_scatter(topk_ids, expert_map, scratch):
    """Graph-safe GPU scatter metadata matching Core's `moe_prepare_scatter`."""
    import torch

    n_token, topk = topk_ids.shape
    n_local = scratch.num_local_experts
    device = topk_ids.device
    expanded = n_token * topk
    if expanded == 0:
        offsets = torch.zeros((n_local + 1,), dtype=torch.int64, device=device)
        inverse = torch.empty((n_token, topk), dtype=torch.int32, device=device)
        return offsets, inverse

    flat_ids = topk_ids.reshape(-1).to(torch.int64)
    if expert_map is not None:
        if expert_map.numel() == 0:
            local_ids = torch.full_like(flat_ids, n_local)
        else:
            valid = (flat_ids >= 0) & (flat_ids < expert_map.numel())
            mapped = expert_map[flat_ids.clamp(0, expert_map.numel() - 1)].to(torch.int64)
            local_ids = torch.where(valid & (mapped >= 0), mapped, n_local)
    else:
        valid = (flat_ids >= 0) & (flat_ids < n_local)
        local_ids = torch.where(valid, flat_ids, n_local)

    perm = torch.argsort(local_ids, stable=True)
    inv = torch.empty_like(perm)
    inv.scatter_(0, perm, torch.arange(expanded, device=device, dtype=perm.dtype))

    counts = torch.zeros((n_local + 1,), dtype=torch.int64, device=device)
    counts.scatter_add_(0, local_ids, torch.ones_like(local_ids))
    offsets = torch.zeros((n_local + 1,), dtype=torch.int64, device=device)
    offsets[1:] = counts[:n_local].cumsum(0)
    return offsets, inv.to(torch.int32).reshape(n_token, topk)


def _hcu_moe_permute(
    hidden_states,
    a1q_scale,
    topk_ids,
    n_expert: int,
    n_local_expert: int = -1,
    expert_map=None,
    permuted_hidden_states=None,
    scratch=None,
):
    """Graph-safe GPU permute fallback when ROCm `_moe_C.moe_permute` is absent."""
    import torch

    n_token, n_hidden = hidden_states.shape
    topk = topk_ids.size(1)
    if n_local_expert == -1:
        n_local_expert = n_expert
    if scratch is None:
        scratch = _HcuPermuteScratch(n_expert, n_local_expert, hidden_states.device)
    offsets, scatter_idx = _hcu_moe_prepare_scatter(topk_ids, expert_map, scratch)
    expanded = n_token * topk
    if permuted_hidden_states is None:
        permuted_hidden_states = torch.empty(
            (expanded, n_hidden),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
    if expanded == 0:
        perm = torch.empty((0,), dtype=torch.int32, device=hidden_states.device)
        return permuted_hidden_states, a1q_scale, offsets, scatter_idx.flatten(), perm

    flat_inv = scatter_idx.reshape(-1).to(torch.int64)
    perm = torch.empty_like(flat_inv)
    perm.scatter_(0, flat_inv, torch.arange(expanded, device=hidden_states.device, dtype=torch.int64))
    src_tokens = perm // topk
    permuted_hidden_states.copy_(hidden_states.index_select(0, src_tokens))
    if a1q_scale is not None and a1q_scale.dim() > 1:
        a1q_scale = a1q_scale.index_select(0, src_tokens)
    return permuted_hidden_states, a1q_scale, offsets, scatter_idx.flatten(), perm.to(torch.int32)


def _hcu_moe_unpermute(
    out,
    permuted_hidden_states,
    topk_weights,
    inv_permuted_idx,
    expert_first_token_offset=None,
) -> None:
    """Graph-safe weighted unpermute matching Core's `moe_unpermute`."""
    import torch

    n_token, topk = topk_weights.shape
    if n_token == 0:
        return
    hidden = permuted_hidden_states.size(-1)
    flat_perm = permuted_hidden_states.reshape(-1, hidden)
    inv = inv_permuted_idx.reshape(n_token, topk).to(torch.int64)
    valid = inv >= 0
    if expert_first_token_offset is not None:
        valid = valid & (inv < expert_first_token_offset[-1])
    # Mask invalid/non-local rows via torch.where (not `* 0.0`) because
    # workspace rows past expert_first_token_offset[-1] are uninitialized and
    # may contain NaN/Inf, where IEEE 754 `NaN * 0.0 == NaN` would poison out.
    safe_inv = torch.where(valid, inv, torch.zeros_like(inv)).clamp(
        0, max(flat_perm.size(0) - 1, 0)
    )
    gathered = flat_perm.index_select(0, safe_inv.reshape(-1)).reshape(n_token, topk, hidden)
    weighted = gathered.to(torch.float32) * topk_weights.to(torch.float32).unsqueeze(-1)
    reduced = torch.where(
        valid.unsqueeze(-1), weighted, torch.zeros_like(weighted)
    ).sum(dim=1)
    out.copy_(reduced.to(out.dtype))


def _native_moe_permute_available() -> bool:
    try:
        import torch

        fn = getattr(torch.ops._moe_C, "moe_permute_unpermute_supported", None)
        return bool(fn()) if callable(fn) else False
    except Exception:
        return False


def _patch_linear_kernel_class(
    kernel_cls,
    *,
    arch: str,
    weight_kind: str | None = None,
    use_can_implement: bool = False,
) -> None:
    if getattr(kernel_cls, _MARKER, False):
        return

    if use_can_implement:
        orig_can = kernel_cls.can_implement.__func__

        @classmethod
        @wraps(orig_can)
        def _hcu_can_implement(cls, c):
            from vllm.platforms import current_platform

            if current_platform.is_rocm():
                act_kind = "fp8" if humming_dtk.is_fp8_weight_dtype(getattr(c, "act_type", None)) else weight_kind
                ok, reason = humming_dtk.check_available(arch, weight_kind=act_kind)
                if not ok:
                    return False, reason
                import torch

                if c.act_type not in (
                    torch.float16,
                    torch.bfloat16,
                    torch.int8,
                    torch.float8_e4m3fn,
                ):
                    return False, f"Activation type ({c.act_type}) not supported by HCU Humming"
                return True, None
            return orig_can(cls, c)

        kernel_cls.can_implement = _hcu_can_implement
    else:
        orig_supported = kernel_cls.is_supported.__func__

        @classmethod
        @wraps(orig_supported)
        def _hcu_is_supported(cls, compute_capability=None):
            from vllm.platforms import current_platform

            if current_platform.is_rocm():
                return humming_dtk.check_available(arch, weight_kind=weight_kind)
            return orig_supported(cls, compute_capability)

        kernel_cls.is_supported = _hcu_is_supported

    setattr(kernel_cls, _MARKER, True)


def _patch_int8_linear_w8a8(kernel_cls, *, arch: str) -> None:
    """Route dynamic symmetric INT8 linear layers to HCU's native W8A8 N32 kernel."""
    marker = "_hcu_int8_w8a8_patched"
    if getattr(kernel_cls, marker, False):
        return

    orig_process = kernel_cls.process_weights_after_loading

    @wraps(orig_process)
    def _hcu_process_weights(self, layer):
        from vllm import envs
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_linear_layer_to_humming_standard,
            get_humming_linear_compute_config,
            prepare_humming_linear_layer_config,
            quant_key_to_input_schema,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kInt8DynamicTokenSym,
        )
        from vllm.platforms import current_platform
        from vllm.utils.humming import create_humming_locks

        if (
            not current_platform.is_rocm()
            or envs.VLLM_HUMMING_INPUT_QUANT_CONFIG is not None
            or self.config.is_static_input_scheme
            or not self.config.input_symmetric
        ):
            return orig_process(self, layer)

        weight_name, weight_scale_name, *_ = self.layer_param_names
        name_map = {"weight": weight_name, "weight_scale": weight_scale_name}
        quant_config = {"quant_method": "humming", "dtype": "int8"}
        weight = getattr(layer, weight_name)
        weight.data = weight.data + 128

        convert_linear_layer_to_humming_standard(layer=layer, name_map=name_map)
        input_schema = quant_key_to_input_schema(kInt8DynamicTokenSym)
        self.layer_config = prepare_humming_linear_layer_config(
            layer, quant_config, input_schema=input_schema
        )
        self.compute_config = get_humming_linear_compute_config()
        self.locks = create_humming_locks(layer.weight.device)

    orig_exec_key = kernel_cls.executed_activation_key.__func__

    @classmethod
    @wraps(orig_exec_key)
    def _hcu_int8_executed_activation_key(cls, activation_quant_key):
        from vllm import envs
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kInt8DynamicTokenSym,
        )
        from vllm.platforms import current_platform

        if (
            current_platform.is_rocm()
            and envs.VLLM_HUMMING_INPUT_QUANT_CONFIG is None
            and activation_quant_key == kInt8DynamicTokenSym
        ):
            return activation_quant_key
        return orig_exec_key(cls, activation_quant_key)

    kernel_cls.process_weights_after_loading = _hcu_process_weights
    kernel_cls.executed_activation_key = _hcu_int8_executed_activation_key
    setattr(kernel_cls, marker, True)


def _patch_fp8_linear_w8a8(kernel_cls, *, arch: str) -> None:
    """Route dynamic FP8 linear layers on gfx938 to HCU's native FP8 MMAC kernel."""
    marker = "_hcu_fp8_w8a8_patched"
    if getattr(kernel_cls, marker, False):
        return

    orig_process = kernel_cls.process_weights_after_loading

    @wraps(orig_process)
    def _hcu_process_weights(self, layer):
        from vllm import envs
        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_linear_layer_to_humming_standard,
            get_humming_linear_compute_config,
            prepare_humming_linear_layer_config,
            quant_key_to_input_schema,
        )
        from vllm.platforms import current_platform
        from vllm.utils.humming import create_humming_locks, dtypes

        if (
            not current_platform.is_rocm()
            or not supports_humming_fp8_weights(arch)
            or envs.VLLM_HUMMING_INPUT_QUANT_CONFIG is not None
        ):
            return orig_process(self, layer)

        name_map = {"weight": "weight", "weight_scale": "weight_scale"}
        scale_torch_dtype = self.config.weight_quant_key.scale.dtype
        scale_dtype = dtypes.DataType.from_torch_dtype(scale_torch_dtype)
        quant_config: dict[str, Any] = {
            "quant_method": "humming",
            "dtype": "float8e4m3",
            "scale_dtype": scale_dtype,
        }
        scale_group_shape = self.config.weight_quant_key.scale.group_shape
        if scale_group_shape.is_per_tensor():
            quant_config["weight_scale_type"] = "tensor"
        elif scale_group_shape.is_per_channel():
            quant_config["weight_scale_type"] = "channel"
        elif scale_group_shape.is_per_group():
            quant_config["weight_scale_type"] = "group"
            quant_config["group_size"] = scale_group_shape.col
        else:
            quant_config["weight_scale_type"] = "block"
            quant_config["weight_scale_group_size_n"] = scale_group_shape.row
            quant_config["weight_scale_group_size"] = scale_group_shape.col
            if hasattr(layer, "weight_scale_inv"):
                name_map["weight_scale"] = "weight_scale_inv"

        convert_linear_layer_to_humming_standard(layer=layer, name_map=name_map)
        input_schema = None
        act_key = getattr(self.config, "activation_quant_key", None)
        if act_key is not None:
            try:
                input_schema = quant_key_to_input_schema(act_key)
            except ValueError:
                input_schema = None
        self.layer_config = prepare_humming_linear_layer_config(
            layer, quant_config, input_schema=input_schema
        )
        self.compute_config = get_humming_linear_compute_config()
        self.locks = create_humming_locks(layer.weight.device)

    orig_exec_key = kernel_cls.executed_activation_key.__func__

    @classmethod
    @wraps(orig_exec_key)
    def _hcu_fp8_executed_activation_key(cls, activation_quant_key):
        from vllm import envs
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8DynamicTokenSym,
        )
        from vllm.platforms import current_platform

        if (
            current_platform.is_rocm()
            and supports_humming_fp8_weights(arch)
            and envs.VLLM_HUMMING_INPUT_QUANT_CONFIG is None
            and activation_quant_key == kFp8DynamicTokenSym
        ):
            return activation_quant_key
        return orig_exec_key(cls, activation_quant_key)

    kernel_cls.process_weights_after_loading = _hcu_process_weights
    kernel_cls.executed_activation_key = _hcu_fp8_executed_activation_key
    setattr(kernel_cls, marker, True)


def _patch_humming_linear_apply(linear_utils_mod, *, arch: str) -> None:
    """Preallocate outputs in `apply_humming_linear` for gfx938 HIP Graph capture."""
    if getattr(linear_utils_mod, _MARKER, False):
        return
    orig_apply = linear_utils_mod.apply_humming_linear

    @wraps(orig_apply)
    def _hcu_apply_humming_linear(
        layer,
        x,
        *,
        skip_bias_add: bool = False,
        layer_config,
        compute_config: str,
        locks,
    ):
        from vllm.platforms import current_platform

        if not current_platform.is_rocm():
            return orig_apply(
                layer,
                x,
                skip_bias_add=skip_bias_add,
                layer_config=layer_config,
                compute_config=compute_config,
                locks=locks,
            )

        get_live_param = linear_utils_mod.get_live_param
        mode = layer_config.input_quant_mode
        input_scale = get_live_param(layer, "input_scale") if mode.should_quantize else None
        input_scale_2 = (
            get_live_param(layer, "input_scale_2") if mode.has_secondary_scale else None
        )
        flatten_inputs = x.reshape(-1, x.size(-1))
        output = humming_dtk.forward(
            layer_config,
            inputs=flatten_inputs,
            weight=layer.weight,
            weight_scale=get_live_param(layer, "weight_scale"),
            zero_point=get_live_param(layer, "zero_point"),
            bias=get_live_param(layer, "zero_bias" if skip_bias_add else "bias"),
            weight_scale_2=get_live_param(layer, "weight_scale_2"),
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            hadamard_block_size=layer.weight_schema.hadamard_block_size,
            locks=locks,
            compute_config=compute_config,
        )
        return output.view(*x.shape[:-1], output.size(-1))

    linear_utils_mod.apply_humming_linear = _hcu_apply_humming_linear
    pkg = import_module("vllm.model_executor.layers.quantization.utils.humming")
    if getattr(pkg, "apply_humming_linear", None) is orig_apply:
        pkg.apply_humming_linear = _hcu_apply_humming_linear
    # Rebind any linear kernel modules that imported apply_humming_linear by value.
    for mod_name in (
        "vllm.model_executor.kernels.linear.int8.humming",
        "vllm.model_executor.kernels.linear.fp8.humming",
        "vllm.model_executor.kernels.linear.mixed_precision.humming",
        "vllm.model_executor.kernels.linear.mxfp8.humming",
        "vllm.model_executor.kernels.linear.mxfp4.humming",
        "vllm.model_executor.kernels.linear.mxfp6.humming",
        "vllm.model_executor.kernels.linear.nvfp4.humming",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and getattr(mod, "apply_humming_linear", None) is orig_apply:
            mod.apply_humming_linear = _hcu_apply_humming_linear
    # Also route vllm.utils.humming.humming_forward lazily through humming_dtk.forward
    # so any direct caller (Linear or MoE) preallocates outputs during graph capture
    # without eagerly importing `humming` at bridge install time.
    try:
        vllm_humming_utils = import_module("vllm.utils.humming")
    except Exception:
        vllm_humming_utils = None
    if vllm_humming_utils is not None:
        exports = getattr(vllm_humming_utils, "_EXPORTS", None)
        if isinstance(exports, dict) and "humming_forward" in exports:
            exports["humming_forward"] = "hcu_adapter.kernels.humming_dtk:forward"
        if "humming_forward" in vars(vllm_humming_utils):
            vllm_humming_utils.humming_forward = humming_dtk.forward
    setattr(linear_utils_mod, _MARKER, True)


def _patch_humming_schema(schema_mod, *, arch: str) -> None:
    """Preserve HCU native MXFP8/W4A8/INT8 schemas and block gfx936 FP8 weights."""
    if getattr(schema_mod, _MARKER, False):
        return
    orig_check = schema_mod.check_and_fallback_input_schema

    @wraps(orig_check)
    def _hcu_check_and_fallback_input_schema(
        weight_schema,
        input_schema,
        param_dtype=None,
        allow_fallback: bool = True,
        allow_fp8_sm100: bool = True,
        warn: bool = True,
    ):
        from vllm.platforms import current_platform

        if not current_platform.is_rocm():
            return orig_check(
                weight_schema,
                input_schema,
                param_dtype=param_dtype,
                allow_fallback=allow_fallback,
                allow_fp8_sm100=allow_fp8_sm100,
                warn=warn,
            )

        import torch
        from vllm.utils.humming import HummingInputSchema

        if param_dtype is None:
            param_dtype = torch.get_default_dtype()
            if param_dtype not in (torch.float16, torch.bfloat16):
                param_dtype = torch.bfloat16
        w_h = weight_schema.to_humming_schema(param_dtype)
        i_h = input_schema.to_humming_schema(param_dtype)

        w_b_dtype = getattr(w_h, "b_dtype", None)
        w_bs_dtype = getattr(w_h, "bs_dtype", None)
        i_a_dtype = getattr(i_h, "a_dtype", None)
        is_mxfp = w_bs_dtype is not None and "e8m0" in str(w_bs_dtype).lower()
        if (
            not supports_humming_fp8_weights(arch)
            and not is_mxfp
            and (
                humming_dtk.is_fp8_weight_dtype(w_b_dtype)
                or humming_dtk.is_fp8_weight_dtype(i_a_dtype)
            )
        ):
            raise ValueError(
                f"HCU Humming FP8 checkpoints require gfx938, got {arch}"
            )

        if i_h.is_compatible_with(w_h, param_dtype):
            return i_h
        if allow_fallback:
            fallback = HummingInputSchema()
            if fallback.is_compatible_with(w_h, param_dtype):
                return fallback
        return orig_check(
            weight_schema,
            input_schema,
            param_dtype=param_dtype,
            allow_fallback=allow_fallback,
            allow_fp8_sm100=allow_fp8_sm100,
            warn=warn,
        )

    schema_mod.check_and_fallback_input_schema = _hcu_check_and_fallback_input_schema
    pkg = import_module("vllm.model_executor.layers.quantization.utils.humming")
    if getattr(pkg, "check_and_fallback_input_schema", None) is orig_check:
        pkg.check_and_fallback_input_schema = _hcu_check_and_fallback_input_schema
    linear_mod = import_module("vllm.model_executor.layers.quantization.utils.humming.linear")
    if getattr(linear_mod, "check_and_fallback_input_schema", None) is orig_check:
        linear_mod.check_and_fallback_input_schema = _hcu_check_and_fallback_input_schema
    setattr(schema_mod, _MARKER, True)


def _patch_humming_moe(moe_mod, *, arch: str) -> None:
    """Enable official Humming MoE experts (`--moe-backend humming`) on HCU."""
    if getattr(moe_mod, _MARKER, False):
        return

    base_cls = moe_mod.HummingExpertsBase
    orig_device = base_cls._supports_current_device
    orig_quant = base_cls._supports_quant_scheme
    orig_gemm_type = moe_mod.get_humming_moe_gemm_type

    @staticmethod
    @wraps(orig_device)
    def _hcu_supports_current_device() -> bool:
        from vllm.platforms import current_platform

        if current_platform.is_rocm():
            ok, _ = humming_dtk.check_available(arch)
            return ok
        return orig_device()

    @staticmethod
    @wraps(orig_quant)
    def _hcu_supports_quant_scheme(weight_key, activation_key) -> bool:
        from vllm.platforms import current_platform

        if current_platform.is_rocm() and not supports_humming_fp8_weights(arch):
            is_mxfp8 = (
                weight_key is not None
                and getattr(getattr(weight_key, "scale", None), "group_shape", None) is not None
                and getattr(weight_key.scale.group_shape, "col", None) == 32
                and "uint8" in str(getattr(weight_key.scale, "dtype", "")).lower()
            )
            if _is_fp8_quant_key(weight_key) and not is_mxfp8:
                return False
        if current_platform.is_rocm() and activation_key is not None:
            qutils = import_module(
                "vllm.model_executor.layers.quantization.utils.quant_utils"
            )
            kInt4Static = qutils.kInt4Static
            kInt8DynamicTokenSym = qutils.kInt8DynamicTokenSym
            kInt8Static = qutils.kInt8Static

            if (weight_key, activation_key) in (
                (kInt4Static, kInt8DynamicTokenSym),
                (kInt8Static, kInt8DynamicTokenSym),
            ):
                ok, _ = humming_dtk.check_available(arch)
                return ok
        return orig_quant(weight_key, activation_key)

    @wraps(orig_gemm_type)
    def _hcu_get_gemm_type(moe_config=None) -> str:
        from vllm import envs
        from vllm.platforms import current_platform

        if not current_platform.is_rocm():
            return orig_gemm_type(moe_config)

        env_gemm_type = envs.VLLM_HUMMING_MOE_GEMM_TYPE
        if env_gemm_type is not None and env_gemm_type.lower() != "auto":
            val = env_gemm_type.lower()
            return "grouped_contiguous" if val == "grouped" else val
        if moe_config is not None:
            act_fmt = getattr(moe_config, "activation_format", None)
            if act_fmt is not None and getattr(act_fmt, "is_batched", False):
                return "grouped_masked"
            if getattr(moe_config.moe_parallel_config, "use_ep", False):
                return "grouped_contiguous"
        return "indexed"

    base_cls._supports_current_device = _hcu_supports_current_device
    base_cls._supports_quant_scheme = _hcu_supports_quant_scheme
    moe_mod.get_humming_moe_gemm_type = _hcu_get_gemm_type

    if not _native_moe_permute_available():
        moe_mod.moe_permute_unpermute_supported = lambda: True
        moe_mod.get_moe_permute_scratch = _hcu_get_moe_permute_scratch
        moe_mod.moe_prepare_scatter = _hcu_moe_prepare_scatter
        moe_mod.moe_permute = _hcu_moe_permute
        moe_mod.moe_unpermute = _hcu_moe_unpermute

    setattr(moe_mod, _MARKER, True)



def _patch_humming_activation(act_mod) -> None:
    """Replace NVIDIA PTX ex2.approx inline asm in Humming MoE activations with HIP __expf."""
    if getattr(act_mod, _MARKER, False):
        return
    orig_get = act_mod.get_humming_activation
    ptx_expr = getattr(act_mod, "_EXP_FTZ", None)

    @wraps(orig_get)
    def _hcu_get_humming_activation(activation, config=None):
        result = orig_get(activation, config)
        from vllm.platforms import current_platform

        if current_platform.is_rocm() and ptx_expr and isinstance(result, dict):
            impl = result.get("activation_impl")
            if isinstance(impl, str) and ptx_expr in impl:
                result = dict(result)
                result["activation_impl"] = impl.replace(ptx_expr, "__expf")
        return result

    act_mod.get_humming_activation = _hcu_get_humming_activation
    setattr(act_mod, _MARKER, True)


def install() -> bool:
    """Install the unified HCU Humming bridge for vLLM 0.36."""
    from hcu_adapter.bridges.vllm import VllmCompatibilityError, detect_hcu
    from hcu_adapter.infra import registry

    detection = detect_hcu()
    if not detection.detected or not detection.architecture:
        return False
    arch = detection.architecture

    ok, reason = humming_dtk.check_available(arch)
    if not ok:
        _LOG.debug("vllm_humming skipped: %s", reason)
        return False

    def incompatible(detail: str) -> None:
        raise VllmCompatibilityError("HCU vLLM Humming bridge ABI changed: " + detail)

    try:
        linear_pkg = import_module("vllm.model_executor.kernels.linear")
        platforms = import_module("vllm.platforms")
        int8_mod = import_module("vllm.model_executor.kernels.linear.int8.humming")
        fp8_mod = import_module("vllm.model_executor.kernels.linear.fp8.humming")
        mp_mod = import_module("vllm.model_executor.kernels.linear.mixed_precision.humming")
        mxfp8_mod = import_module("vllm.model_executor.kernels.linear.mxfp8.humming")
        mxfp4_mod = import_module("vllm.model_executor.kernels.linear.mxfp4.humming")
        linear_utils_mod = import_module("vllm.model_executor.layers.quantization.utils.humming.linear")
        schema_mod = import_module("vllm.model_executor.layers.quantization.utils.humming.schema")
        moe_mod = import_module("vllm.model_executor.layers.fused_moe.experts.fused_humming_moe")
        act_mod = import_module("vllm.model_executor.layers.quantization.utils.humming.activation")
        register = linear_pkg.register_linear_kernel
        rocm_platform = platforms.PlatformEnum.ROCM
    except (ImportError, AttributeError) as exc:
        incompatible(str(exc))

    if tuple(inspect.signature(register).parameters) != (
        "kernel_class", "platform", "kernel_type",
    ):
        incompatible("register_linear_kernel(kernel_class, platform, kernel_type) required")

    if getattr(linear_pkg, _MARKER, False):
        return False

    registrations = [
        (int8_mod.HummingInt8LinearKernel, "int8", "w8a8_int8", False),
        (mp_mod.HummingLinearKernel, "mp", None, True),
        (mxfp8_mod.HummingMxfp8LinearKernel, "mxfp8", "mxfp8", False),
        (mxfp4_mod.HummingMxFp4LinearKernel, "mxfp4", "mxfp4", False),
    ]
    if supports_humming_fp8_weights(arch):
        registrations.append((fp8_mod.HummingFp8LinearKernel, "fp8", "w8a8_fp8", False))
        registrations.append((fp8_mod.HummingFp8LinearKernel, "fp8_block", "w8a8_fp8", False))

    for kernel_cls, kernel_type, weight_kind, use_can in registrations:
        _patch_linear_kernel_class(
            kernel_cls, arch=arch, weight_kind=weight_kind, use_can_implement=use_can
        )
        register(kernel_cls, rocm_platform, kernel_type=kernel_type)

    _patch_int8_linear_w8a8(int8_mod.HummingInt8LinearKernel, arch=arch)
    if supports_humming_fp8_weights(arch):
        _patch_fp8_linear_w8a8(fp8_mod.HummingFp8LinearKernel, arch=arch)

    _patch_humming_linear_apply(linear_utils_mod, arch=arch)
    _patch_humming_schema(schema_mod, arch=arch)
    _patch_humming_moe(moe_mod, arch=arch)
    _patch_humming_activation(act_mod)

    setattr(linear_pkg, _MARKER, True)
    registry.register(
        op="vllm_humming",
        impl="humming",
        target="vllm.model_executor.kernels.linear+fused_humming_moe",
        mechanism=registry.MECH_SEAM,
        source=__name__,
        detail=f"{arch}; official --linear-backend/--moe-backend humming on ROCm; auto defaults unchanged",
    )
    return True
