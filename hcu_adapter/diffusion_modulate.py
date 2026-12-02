from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _supports_modulation_arch(device):
    if torch.version.hip is None or device.type != "cuda":
        return False
    arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    return arch.split(":", 1)[0] in ("gfx936", "gfx938")


def _supported(x, scale, shift):
    if (
        torch.compiler.is_compiling()
        or x.dtype not in (torch.bfloat16, torch.float16)
        or scale.dtype != x.dtype
        or shift.dtype != x.dtype
        or not (x.is_cuda and scale.is_cuda and shift.is_cuda)
        or not (x.device == scale.device == shift.device)
        or x.ndim != 3
        or scale.ndim != 2
        or scale.shape != (x.shape[0], x.shape[-1])
        or shift.shape != scale.shape
        or not (x.is_contiguous() and scale.is_contiguous() and shift.is_contiguous())
        or not (0 < x.numel() <= 2**31)
        or x.shape[-1] % 8 != 0
        or any(t.data_ptr() % 16 for t in (x, scale, shift))
    ):
        return False
    return _supports_modulation_arch(x.device)


def around_can_use(original, x, scale, shift):
    return _supported(x, scale, shift) or original(x, scale, shift)


def around_modulate(original, x, scale, shift):
    if not _supported(x, scale, shift):
        return original(x, scale, shift)
    from sgl_kernel.modulate_scale_shift_triton import (
        modulate_scale_shift,
    )

    return modulate_scale_shift(x, scale, shift)


_INSTALLED = False


def install():
    global _INSTALLED
    if torch.version.hip is None or _INSTALLED:
        return
    import functools
    import inspect
    from importlib import import_module
    from sglang.srt.plugins.hook_registry import _propagate_patch
    from hcu_adapter import registry

    upstream = import_module(
        "sglang.kernels.ops.diffusion.modulate.modulate_scale_shift_jit"
    )
    original = upstream.can_use_modulate_scale_shift_cuda
    factory = upstream._jit_modulate_scale_shift_kernel
    if tuple(inspect.signature(original).parameters) != ("x", "scale", "shift"):
        raise RuntimeError("HCU modulation: upstream capability signature changed")
    if tuple(inspect.signature(factory).parameters) != ("dtype",):
        raise RuntimeError("HCU modulation: upstream launcher signature changed")

    @functools.wraps(factory)
    def kernel_factory(dtype):
        def launch(out, x, scale, shift):
            if _supported(x, scale, shift):
                from sgl_kernel.modulate_scale_shift_triton import modulate_scale_shift
                modulate_scale_shift(x, scale, shift, out=out)
            else:
                factory(dtype)(out, x, scale, shift)
        return launch

    @functools.wraps(original)
    def supported(x, scale, shift):
        return around_can_use(original, x, scale, shift)

    upstream._jit_modulate_scale_shift_kernel = kernel_factory
    _propagate_patch(factory, kernel_factory, upstream)
    upstream.can_use_modulate_scale_shift_cuda = supported
    _propagate_patch(original, supported, upstream)
    registry.register(
        "diffusion_modulate_scale_shift", kernel_factory,
        target=upstream.__name__ + "._jit_modulate_scale_shift_kernel",
        mechanism=registry.MECH_REBIND,
        detail="gfx936/gfx938 Triton launcher and capability; upstream custom op/schema/fake/gate preserved",
    )
    _INSTALLED = True
