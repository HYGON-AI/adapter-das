# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Unified, model-agnostic HCU Humming provider.

Centralizes lazy package discovery, architecture capability checks, master and
per-op kill-switch gates, weight packing, GEMM dispatch, graph-safe forward
helpers, and generalized EP MegaMoE workspace management so vLLM bridges,
plugins, and future models share one entrypoint without per-model imports.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib import import_module
import importlib.util
import math
from pathlib import Path
from threading import Lock
from typing import Any

from hcu_adapter.bridges.vllm_capabilities import (
    is_fp8_weight_dtype,
    supports_humming_fp8_weights,
)
from hcu_adapter.infra import hcu_env, kill_switch, registry

_MEGAMOE_RUNNERS: dict[tuple[Any, ...], "_MegaMoERunner"] = {}
_MEGAMOE_LOCK = Lock()

_GEMM_KINDS = frozenset({
    "w4a8", "w8a8", "w8a8_int8", "w8a8_fp8", "w4a16", "w16a16",
})


@dataclass(frozen=True)
class HummingCapabilities:
    """Side-effect-free snapshot of the installed Humming package on HCU."""

    installed: bool
    arch: str | None
    has_forward: bool
    has_hip_w4a8: bool
    has_hip_w8a8: bool
    has_hip_w4a16: bool
    has_hip_w16a16: bool
    has_hip_megamoe: bool
    supports_fp8_weights: bool


def is_installed() -> bool:
    """Check whether the optional `humming` package is importable without importing it."""
    try:
        return importlib.util.find_spec("humming") is not None
    except (ImportError, ValueError):
        return False


def _has_package_file(search_locations, *parts: str) -> bool:
    for root in search_locations or ():
        candidate = Path(root).joinpath(*parts)
        if candidate.is_file() or candidate.is_dir():
            return True
    return False


def _detect_arch(arch: str | None = None) -> str | None:
    if arch is not None:
        return arch
    from hcu_adapter.bridges.vllm import detect_hcu

    detection = detect_hcu()
    return detection.architecture if detection.detected else None


def probe_capabilities(arch: str | None = None) -> HummingCapabilities:
    """Inspect installed Humming modules from package metadata without importing them."""
    resolved_arch = _detect_arch(arch)
    try:
        spec = importlib.util.find_spec("humming")
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return HummingCapabilities(
            installed=False,
            arch=resolved_arch,
            has_forward=False,
            has_hip_w4a8=False,
            has_hip_w8a8=False,
            has_hip_w4a16=False,
            has_hip_w16a16=False,
            has_hip_megamoe=False,
            supports_fp8_weights=False,
        )
    locs = spec.submodule_search_locations
    return HummingCapabilities(
        installed=True,
        arch=resolved_arch,
        has_forward=(
            _has_package_file(locs, "forward.py")
            and _has_package_file(locs, "transform.py")
        ),
        has_hip_w4a8=_has_package_file(locs, "ops", "hip_w4a8.py"),
        has_hip_w8a8=_has_package_file(locs, "ops", "hip_w8a8.py"),
        has_hip_w4a16=_has_package_file(locs, "ops", "hip_w4a16.py"),
        has_hip_w16a16=_has_package_file(locs, "ops", "hip_w16a16.py"),
        has_hip_megamoe=_has_package_file(locs, "ops", "hip_megamoe.py"),
        supports_fp8_weights=supports_humming_fp8_weights(resolved_arch),
    )


def check_available(
    arch: str | None = None,
    *,
    weight_kind: str | None = None,
    require_megamoe: bool = False,
    require_hip_op: bool = False,
) -> tuple[bool, str | None]:
    """Single source of truth for HCU Humming admission across Linear, MoE, and MegaMoE."""
    if not hcu_env.vllm_custom_ops_allowed():
        return False, "VLLM_HCU_USE_CUSTOM_OPS=0 disables HCU Humming"
    if kill_switch.op_disabled("vllm_humming"):
        return False, "HCU_DISABLE_OPS disables vllm_humming"
    if require_megamoe and kill_switch.op_disabled("humming_megamoe"):
        return False, "HCU_DISABLE_OPS disables humming_megamoe"
    if weight_kind in ("w8a8", "w8a8_int8", "w8a8_fp8") and kill_switch.op_disabled("humming_gemm"):
        return False, "HCU_DISABLE_OPS disables humming_gemm"

    resolved_arch = _detect_arch(arch)
    if not isinstance(resolved_arch, str) or not resolved_arch.startswith("gfx"):
        return False, f"HCU Humming requires a detected HCU gfx architecture, got {resolved_arch!r}"
    if is_fp8_weight_dtype(weight_kind) and not supports_humming_fp8_weights(resolved_arch):
        return False, f"HCU Humming FP8 weights are not supported on {resolved_arch!r}"

    caps = probe_capabilities(resolved_arch)
    if not caps.installed:
        return False, "humming package is not installed"
    if require_megamoe:
        if not caps.has_hip_megamoe:
            return False, "installed humming package does not provide humming.ops.hip_megamoe"
        return True, None
    if require_hip_op:
        norm = (weight_kind or "").lower()
        hip_op_checks = {
            "w4a8": (caps.has_hip_w4a8, "humming.ops.hip_w4a8"),
            "w8a8": (caps.has_hip_w8a8, "humming.ops.hip_w8a8"),
            "w8a8_int8": (caps.has_hip_w8a8, "humming.ops.hip_w8a8"),
            "w8a8_fp8": (caps.has_hip_w8a8, "humming.ops.hip_w8a8"),
            "w4a16": (caps.has_hip_w4a16, "humming.ops.hip_w4a16"),
            "w16a16": (caps.has_hip_w16a16, "humming.ops.hip_w16a16"),
        }
        if norm in hip_op_checks:
            ok_op, mod_name = hip_op_checks[norm]
            if not ok_op:
                return False, f"installed humming package does not provide {mod_name}"
        return True, None
    if not caps.has_forward:
        return False, "installed humming package does not provide humming.forward/transform"
    return True, None


def _require_available(
    arch: str | None = None,
    *,
    weight_kind: str | None = None,
    require_megamoe: bool = False,
    require_hip_op: bool = False,
) -> None:
    ok, reason = check_available(
        arch,
        weight_kind=weight_kind,
        require_megamoe=require_megamoe,
        require_hip_op=require_hip_op,
    )
    if not ok:
        raise RuntimeError(reason or "HCU Humming is unavailable")


@cache
def _load_submodule(name: str):
    mod = import_module(name)
    registry.register(
        op="vllm_humming",
        impl="humming",
        target=name,
        mechanism=registry.MECH_SEAM,
        source=__name__,
    )
    return mod


def pack_weight(
    kind: str,
    weight,
    scale=None,
    *,
    group_size: int | None = None,
    act_dtype=None,
    experts: int = 0,
    arch: str | None = None,
):
    """Unified offline weight packing for W4A8, W8A8 (INT8/FP8), W4A16, and MegaMoE."""
    norm = kind.lower()
    if norm == "megamoe_w4a8":
        return pack_megamoe_w4a8(weight, scale, arch=arch)
    _require_available(arch, weight_kind=norm, require_hip_op=True)
    if norm == "w4a8":
        mod = _load_submodule("humming.ops.hip_w4a8")
        packed = mod.pack_mmac_w4a8(weight.contiguous())
        try:
            packed._hcu_humming_weight_format = "mmac"
        except (AttributeError, TypeError):
            pass
        return (packed, scale.contiguous()) if scale is not None else packed
    if norm in ("w8a8", "w8a8_int8", "w8a8_fp8"):
        mod = _load_submodule("humming.ops.hip_w8a8")
        packed = mod.pack_w8a8_n32(weight.contiguous())
        return (packed, scale.contiguous()) if scale is not None else packed
    if norm == "w4a16":
        if scale is None or group_size is None or act_dtype is None:
            raise ValueError("W4A16 packing requires scale, group_size, and act_dtype")
        import torch

        if weight.ndim not in (2, 3):
            raise ValueError(
                f"W4A16 weight must be 2D [N, K_packed] or 3D [E, N, K_packed], got {tuple(weight.shape)}"
            )
        if weight.dtype == torch.int32:
            pack_factor = 8
        elif weight.dtype == torch.uint8:
            pack_factor = 2
        elif weight.dtype == torch.int8:
            pack_factor = 1
        else:
            raise ValueError(
                f"Unsupported W4A16 weight dtype {weight.dtype}; expected int32, uint8, or int8"
            )
        n = int(weight.shape[-2])
        k = int(weight.shape[-1]) * pack_factor
        gs = int(group_size)
        if gs < 0:
            raise ValueError(f"W4A16 group_size must be >= 0, got {gs}")
        if gs == 0:
            expected_groups = 1
        else:
            if k % gs != 0:
                raise ValueError(f"W4A16 logical K={k} is not divisible by group_size={gs}")
            expected_groups = k // gs
        if (
            scale.ndim != weight.ndim
            or int(scale.shape[-2]) != n
            or int(scale.shape[-1]) != expected_groups
        ):
            raise ValueError(
                f"W4A16 scale shape {tuple(scale.shape)} does not match "
                f"weight ndim={weight.ndim}, N={n}, K={k}, group_size={gs} "
                f"(expected {weight.ndim}D [..., {n}, {expected_groups}])"
            )
        if weight.ndim == 3 and int(scale.shape[0]) != int(weight.shape[0]):
            raise ValueError(
                f"W4A16 expert count mismatch: weight has {weight.shape[0]}, scale has {scale.shape[0]}"
            )
        eff_experts = int(experts)
        if weight.ndim == 3 and eff_experts <= 0:
            eff_experts = int(weight.shape[0])
        mod = _load_submodule("humming.ops.hip_w4a16")
        packed_w = mod.pack_w4a16_n32(weight.contiguous())
        packed_s = mod.pack_w4a16_scale(
            scale.contiguous(),
            n=n,
            k=k,
            group_size=gs,
            act_dtype=act_dtype,
            experts=eff_experts,
        )
        return packed_w, packed_s
    raise ValueError(f"Unsupported Humming packing kind: {kind!r}")


def gemm(
    kind: str,
    x,
    packed_weight,
    x_scale,
    w_scale,
    *,
    gemm_type: str = "dense",
    output_dtype=None,
    outputs=None,
    arch: str | None = None,
    **kwargs,
):
    """Unified HCU Humming low-level GEMM dispatcher across precisions and routing modes."""
    norm = kind.lower()
    if norm not in _GEMM_KINDS:
        raise ValueError(f"Unsupported Humming GEMM kind: {kind!r}")
    _require_available(arch, weight_kind=norm, require_hip_op=True)
    call_kwargs = dict(kwargs)
    call_kwargs["gemm_type"] = gemm_type
    if output_dtype is not None:
        call_kwargs["output_dtype"] = output_dtype
    if outputs is not None:
        call_kwargs["outputs"] = outputs
    if norm == "w4a8":
        if (
            "weight_format" not in call_kwargs
            and getattr(packed_weight, "_hcu_humming_weight_format", None) == "mmac"
        ):
            call_kwargs["weight_format"] = "mmac"
        mod = _load_submodule("humming.ops.hip_w4a8")
        return mod.hip_w4a8_gemm(x, packed_weight, x_scale, w_scale, **call_kwargs)
    if norm in ("w8a8", "w8a8_int8", "w8a8_fp8"):
        mod = _load_submodule("humming.ops.hip_w8a8")
        return mod.hip_w8a8_gemm(x, packed_weight, x_scale, w_scale, **call_kwargs)
    if norm == "w4a16":
        mod = _load_submodule("humming.ops.hip_w4a16")
        return mod.hip_w4a16_gemm(x, packed_weight, w_scale, **call_kwargs)
    mod = _load_submodule("humming.ops.hip_w16a16")
    return mod.hip_w16a16_gemm(x, packed_weight, **call_kwargs)


def _forward_output_meta(layer_config, compute_config, dtype_map):
    shape_n = int(layer_config.shape_n) - int(getattr(layer_config, "pad_shape_n", 0))
    out_dtype = dtype_map[layer_config.c_dtype]
    is_indexed = False
    if isinstance(compute_config, dict):
        is_indexed = compute_config.get("gemm_type") == "indexed"
    elif isinstance(compute_config, str) and '"indexed"' in compute_config:
        is_indexed = True
    return shape_n, out_dtype, is_indexed


def forward(
    layer_config,
    inputs,
    weight,
    weight_scale=None,
    zero_point=None,
    bias=None,
    weight_scale_2=None,
    outputs=None,
    input_scale=None,
    input_scale_2=None,
    sorted_ids=None,
    expert_ids=None,
    num_tokens_padded=None,
    expert_layout=None,
    locks=None,
    top_k: int = 1,
    valid_shape_m: int = 0,
    compute_config=None,
    tuning_config=None,
    hadamard_block_size=None,
    use_pdl=None,
    workspace=None,
):
    """Graph-safe wrapper over `humming.forward.humming_forward`.

    Preallocates `outputs` when omitted so dense W8A8 capture on HCU never
    hits Humming's lazy-output capture guard, and matches `humming_forward`'s
    full positional/keyword signature so it can back `vllm.utils.humming`.
    """
    import torch

    humming_fwd = _load_submodule("humming.forward").humming_forward
    dtype_map = _load_submodule("humming.dtypes").torch_dtype_map

    if outputs is None:
        shape_n, out_dtype, is_indexed = _forward_output_meta(
            layer_config, compute_config, dtype_map
        )
        if is_indexed:
            out_shape = (
                (*inputs.shape[:-1], top_k, shape_n)
                if inputs.ndim > 2
                else (inputs.size(0) * top_k, shape_n)
            )
        else:
            out_shape = (*inputs.shape[:-1], shape_n)
        outputs = inputs.new_empty(out_shape, dtype=out_dtype)
        if not torch.compiler.is_compiling() and outputs.numel() == 0:
            return outputs
    elif not torch.compiler.is_compiling() and inputs.numel() == 0:
        return outputs

    fwd_kwargs = {
        "inputs": inputs,
        "weight": weight,
        "outputs": outputs,
        "top_k": top_k,
        "compute_config": compute_config,
    }
    optional = {
        "weight_scale": weight_scale,
        "zero_point": zero_point,
        "bias": bias,
        "weight_scale_2": weight_scale_2,
        "input_scale": input_scale,
        "input_scale_2": input_scale_2,
        "sorted_ids": sorted_ids,
        "expert_ids": expert_ids,
        "num_tokens_padded": num_tokens_padded,
        "expert_layout": expert_layout,
        "locks": locks,
        "valid_shape_m": valid_shape_m,
        "tuning_config": tuning_config,
        "hadamard_block_size": hadamard_block_size,
        "use_pdl": use_pdl,
        "workspace": workspace,
    }
    for key, val in optional.items():
        if val is not None and not (key == "valid_shape_m" and val == 0):
            fwd_kwargs[key] = val
    return humming_fwd(layer_config, **fwd_kwargs)


def megamoe_available(arch: str | None = None) -> bool:
    """Return True when the installed Humming package exposes `hip_megamoe`."""
    ok, _ = check_available(arch, require_megamoe=True)
    return ok


def pack_megamoe_w4a8(raw, scale, *, arch: str | None = None):
    """Pack raw SlimQuant W4A8 bytes for Humming MegaMoE without hardcoded model shapes."""
    import torch

    _require_available(arch, weight_kind="w4a8", require_megamoe=True)
    if raw.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Pack Humming MegaMoE weights before graph capture")
    if raw.dtype not in (torch.int8, torch.uint8) or raw.ndim != 3:
        raise ValueError("Expected unmodified SlimQuant expert bytes [E, N, K/2]")
    if scale.device != raw.device or scale.shape not in (raw.shape[:2], (*raw.shape[:2], 1)):
        raise ValueError("Expected one raw scale per expert and output channel on the weight device")
    native = _load_submodule("humming.ops.hip_megamoe")
    return native.prepare_slimquant_w4a8_n32(raw.contiguous(), scale.contiguous())


def build_megamoe_runner(
    *,
    group,
    role: str,
    num_experts: int,
    topk: int,
    hidden: int,
    inter: int,
    capacity: int,
    activation_clamp_mode: str = "silu",
    activation_alpha: float | None = None,
    activation_beta: float | None = None,
    activation_limit: float | None = None,
    control_group=None,
    arch: str | None = None,
):
    """Create or reuse a model-agnostic Humming MegaMoE workspace across layers."""
    import torch

    _require_available(arch, weight_kind="w4a8", require_megamoe=True)
    if role not in ("prefill", "decode"):
        raise ValueError(f"Expected role in ('prefill', 'decode'), got {role!r}")
    if type(capacity) is not int or capacity < 1:
        raise ValueError("Expected positive integer MegaMoE capacity")
    for label, val in (
        ("num_experts", num_experts),
        ("topk", topk),
        ("hidden", hidden),
        ("inter", inter),
    ):
        if type(val) is not int or val < 1:
            raise ValueError(f"Expected positive integer {label}, got {val!r}")
    if activation_limit is not None and not math.isfinite(activation_limit):
        raise ValueError("Expected finite activation_limit or None")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Bind Humming MegaMoE workspace before graph capture")

    device = torch.device("cuda", torch.cuda.current_device())
    key = (
        group, control_group, device, role, num_experts, topk, hidden, inter,
        capacity, activation_clamp_mode, activation_alpha, activation_beta,
        activation_limit,
    )
    with _MEGAMOE_LOCK:
        if key not in _MEGAMOE_RUNNERS:
            native = _load_submodule("humming.ops.hip_megamoe")
            ws_cls = (
                native.HummingMegaMoEPrefillWorkspace
                if role == "prefill"
                else native.HummingMegaMoEDecodeWorkspace
            )
            ws_kwargs: dict[str, Any] = {
                "control_group": control_group,
                "num_experts": num_experts,
                "topk": topk,
                "hidden": hidden,
                "inter": inter,
                "capacity": capacity,
                "activation_clamp_mode": activation_clamp_mode,
            }
            if activation_alpha is not None:
                ws_kwargs["activation_alpha"] = activation_alpha
            if activation_beta is not None:
                ws_kwargs["activation_beta"] = activation_beta
            plan = ws_cls(group, device, **ws_kwargs)
            _MEGAMOE_RUNNERS[key] = _MegaMoERunner(
                plan, role, capacity, topk, activation_limit
            )
        return _MEGAMOE_RUNNERS[key]


def close_megamoe_runners(
    *, group=None, role: str | None = None, collective: bool = True
) -> None:
    """Release cached Humming MegaMoE IPC workspaces (all, or filtered by group/role)."""
    from contextlib import ExitStack

    if role is not None and role not in ("prefill", "decode"):
        raise ValueError(f"Expected role in ('prefill', 'decode', None), got {role!r}")
    with _MEGAMOE_LOCK:
        to_close = [
            (key, runner)
            for key, runner in list(_MEGAMOE_RUNNERS.items())
            if (group is None or key[0] is group)
            and (role is None or key[3] == role)
        ]
        for key, _ in to_close:
            del _MEGAMOE_RUNNERS[key]
        with ExitStack() as cleanup:
            for _, runner in to_close:
                plan = runner.plan
                runner.plan = None
                if plan is not None:
                    cleanup.callback(plan.close, collective=bool(collective))


class _MegaMoERunner:
    def __init__(self, plan, role: str, capacity: int, topk: int, activation_limit):
        self.plan = plan
        self.role = role
        self.capacity = capacity
        self.topk = topk
        self.activation_limit = activation_limit

    def __call__(
        self,
        hidden_states,
        topk_ids,
        topk_weights,
        w13,
        w2,
        *,
        shared_out=None,
        rounds: int = 1,
        routed_scale: float = 1.0,
        global_max_tokens: int | None = None,
    ):
        import torch

        if self.plan is None:
            raise RuntimeError("Humming MegaMoE workspace has been closed")
        rows = int(hidden_states.shape[0])
        if rows == 0:
            if topk_ids is None:
                topk_ids = torch.empty(
                    (0, self.topk), dtype=torch.int32, device=hidden_states.device
                )
            if topk_weights is None:
                topk_weights = torch.empty(
                    (0, self.topk), dtype=torch.float32, device=hidden_states.device
                )
        elif topk_ids is None or topk_weights is None:
            raise ValueError("Non-empty hidden_states require topk_ids and topk_weights")

        if self.role == "prefill":
            if global_max_tokens is not None and type(global_max_tokens) is not int:
                raise ValueError("global_max_tokens must be a host int or None")
            return self.plan.forward(
                None, None, topk_ids, topk_weights, w13, w2,
                x_bf16=hidden_states,
                shared_out=shared_out,
                routed_scale=routed_scale,
                activation_limit=self.activation_limit,
                global_max_tokens=global_max_tokens,
            )

        if type(rounds) is not int or rounds < 1 or rows > rounds * self.capacity:
            raise ValueError("Decode requires enough synchronized EP rounds for all rows")
        if rounds == 1:
            return self.plan.forward(
                hidden_states, topk_ids, topk_weights, w13, w2,
                shared_out=shared_out,
                routed_scale=routed_scale,
                activation_limit=self.activation_limit,
            )

        output = hidden_states.new_empty(hidden_states.shape)
        for start in range(0, rounds * self.capacity, self.capacity):
            part = slice(start, start + self.capacity)
            self.plan.forward(
                hidden_states[part],
                topk_ids[part],
                topk_weights[part],
                w13,
                w2,
                shared_out=shared_out[part] if shared_out is not None else None,
                out=output[part],
                routed_scale=routed_scale,
                activation_limit=self.activation_limit,
            )
        return output
