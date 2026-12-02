# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from functools import wraps
from weakref import WeakSet

from hcu_adapter import registry
from hcu_adapter.kill_switch import op_disabled


_NORM = "rmsnorm_cast_before_weight_bitexact"
_SCALE = "rmsnorm_cast_before_weight_scale_bitexact"


def install(ming):
    import torch
    from sglang.multimodal_gen.runtime.models.dits import zimage
    from sgl_kernel.rmsnorm_cast_before_weight_bitexact import (
        can_use_rmsnorm_cast_before_weight,
        can_use_rmsnorm_cast_before_weight_scale,
        rmsnorm_cast_before_weight_bitexact,
        rmsnorm_cast_before_weight_scale_bitexact,
    )

    norm_cls = ming.MingRMSNorm
    if (
        getattr(ming, "_hcu_rmsnorm_installed", False)
        or "forward_native" in vars(norm_cls)
        or hasattr(ming, "_ming_norm_scale")
    ):
        return
    norm_enabled = not op_disabled(_NORM)
    scale_enabled = not op_disabled(_SCALE)
    if not (norm_enabled or scale_enabled):
        return
    norm_gate = ming.BitExactFusionGate("Ming-Image RMSNorm", per_signature=True)
    scale_gate = ming.BitExactFusionGate("Ming-Image RMSNorm epilogue", per_signature=True)

    def run(gate, signature, fused, args, reference):
        verified = gate.is_verified(signature)
        if not verified and torch.cuda.is_current_stream_capturing():
            return reference()
        try:
            out = fused(*args)
        except Exception as exc:
            gate.on_exception(exc, logger=ming.logger)
            return reference()
        if verified:
            return out
        result = gate.accept_or_fallback(
            out, reference(), sig=signature, logger=ming.logger,
        )
        if gate.is_verified(signature):
            ming.logger.info("HCU adapter: verified %s for %s", fused.__name__, signature)
        return result

    native = norm_cls.forward_native

    @wraps(native)
    def forward_native(self, x, residual=None, post_residual_addition=None, quant_linear=None):
        if (
            norm_gate.disabled
            or torch.compiler.is_compiling()
            or residual is not None
            or post_residual_addition is not None
            or quant_linear is not None
            or not can_use_rmsnorm_cast_before_weight(x, self.weight, self.variance_epsilon)
        ):
            return native(self, x, residual, post_residual_addition, quant_linear)
        return run(
            norm_gate,
            (x.device, x.shape, self.variance_epsilon),
            rmsnorm_cast_before_weight_bitexact,
            (x, self.weight, self.variance_epsilon),
            lambda: native(self, x),
        )

    model_cls = ming.MingImageTransformer2DModel
    model_init = model_cls.__init__
    eligible = WeakSet()

    @wraps(model_init)
    def initialize(self, config, hf_config, quant_config=None):
        model_init(self, config, hf_config, quant_config)
        if quant_config is None:
            eligible.update(module for module in self.modules() if type(module) is norm_cls)

    original_scale = zimage.zimage_rmsnorm_scale
    original_residual = zimage.zimage_rmsnorm_tanh_mul_add

    def run_epilogue(x, scale, norm, residual, reference):
        eps = norm.variance_epsilon
        if not can_use_rmsnorm_cast_before_weight_scale(x, norm.weight, scale, residual, eps):
            return reference()
        return run(
            scale_gate,
            (x.device, x.shape, scale.stride(), eps, residual is not None),
            rmsnorm_cast_before_weight_scale_bitexact,
            (x, norm.weight, scale, residual, eps),
            reference,
        )

    @wraps(original_scale)
    def scale(x, scale, norm, enable_fused=True):
        if (
            type(norm) is not norm_cls
            or scale_gate.disabled
            or torch.compiler.is_compiling()
            or norm not in eligible
        ):
            return original_scale(x, scale, norm, enable_fused)
        return run_epilogue(x, scale, norm, None, lambda: native(norm, x) * scale)

    @wraps(original_residual)
    def residual(x, gate, residual, norm, enable_fused=True):
        if (
            type(norm) is not norm_cls
            or scale_gate.disabled
            or torch.compiler.is_compiling()
            or norm not in eligible
        ):
            return original_residual(x, gate, residual, norm, enable_fused)
        scale = torch.tanh(gate)
        return run_epilogue(x, scale, norm, residual, lambda: residual + scale * native(norm, x))

    if norm_enabled:
        registry.register(
            _NORM, rmsnorm_cast_before_weight_bitexact,
            target=f"{ming.__name__}:MingRMSNorm.forward_native", mechanism=registry.MECH_REBIND,
        )
        norm_cls.forward_native = forward_native
    if scale_enabled:
        for name in ("zimage_rmsnorm_scale", "zimage_rmsnorm_tanh_mul_add"):
            registry.register(
                _SCALE, rmsnorm_cast_before_weight_scale_bitexact,
                target=f"{zimage.__name__}:{name}", mechanism=registry.MECH_REBIND,
            )
        model_cls.__init__ = initialize
        zimage.zimage_rmsnorm_scale = scale
        zimage.zimage_rmsnorm_tanh_mul_add = residual
    ming._hcu_rmsnorm_installed = True
