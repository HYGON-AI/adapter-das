# SPDX-License-Identifier: Apache-2.0
"""Expose Core's AR-only operations for hosts without global AITER admission.

Core 0.36 registers these in register_ops_once() when the whole AITER
provider is enabled. Keep the original kernels, schemas and fake functions.
"""

_NAMES = (
    "rocm_aiter_fused_allreduce_rmsnorm",
    "rocm_aiter_fused_allreduce_rmsnorm_quant_per_group",
    "rocm_aiter_fused_allreduce_rmsnorm_quant_per_group_with_bf16_norm",
)


class CustomAllreduceRegistrationError(RuntimeError):
    def __init__(self, message, *, registration_started):
        super().__init__(message)
        self.registration_started = registration_started


def register_custom_allreduce_ops():
    """Called under the host installation lock after validating the provider."""
    import torch
    from vllm import _aiter_ops as core

    started = False
    try:
        published = [hasattr(torch.ops.vllm, name) for name in _NAMES]
        if all(published):
            return False
        if any(published):
            raise RuntimeError("incomplete Core allreduce registration")
        pairs = [(name, getattr(core, f"_{name}_impl"), getattr(core, f"_{name}_fake"))
                 for name in _NAMES]
        if not all(callable(f) for _, impl, fake in pairs for f in (impl, fake)):
            raise TypeError("invalid Core allreduce operation")
        for name, impl, fake in pairs:
            started = True
            core.direct_register_custom_op(op_name=name, op_func=impl, fake_impl=fake)
        return True
    except Exception as exc:
        raise CustomAllreduceRegistrationError(
            "failed to register official allreduce operations",
            registration_started=started,
        ) from exc
