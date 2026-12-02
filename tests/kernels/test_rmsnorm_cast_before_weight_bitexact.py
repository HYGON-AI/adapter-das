# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from sgl_kernel.rmsnorm_cast_before_weight_bitexact import (
    _is_hcu,
    can_use_rmsnorm_cast_before_weight,
    can_use_rmsnorm_cast_before_weight_scale,
    rmsnorm_cast_before_weight_bitexact,
    rmsnorm_cast_before_weight_scale_bitexact,
)


requires_hcu = pytest.mark.skipif(
    torch.version.hip is None
    or not torch.cuda.is_available()
    or not _is_hcu(torch.device("cuda", 0)),
    reason="requires an HCU device",
)


@pytest.mark.parametrize(
    "arch,expected",
    [("gfx936:sramecc+:xnack-", True), ("gfx938", True), ("gfx942", False)],
)
def test_hcu_arch_selection(monkeypatch, arch, expected):
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(gcnArchName=arch)
    )
    _is_hcu.cache_clear()
    try:
        assert _is_hcu(torch.device("cuda", 0)) == expected
    finally:
        _is_hcu.cache_clear()


def _reference(x, weight, eps):
    fp32 = x.float()
    return (fp32 * (fp32.pow(2).mean(-1, keepdim=True) + eps).rsqrt()).to(x.dtype) * weight


def _assert_bits(actual, expected):
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("tokens", [320, 4096, 4416])
@pytest.mark.parametrize("width", [128, 3840])
@requires_hcu
def test_rmsnorm_cast_before_weight_bitexact(tokens, width):
    generator = torch.Generator(device="cuda").manual_seed(42)
    shape = (tokens * 30, 128) if width == 128 else (1, tokens, width)
    x = torch.randn(shape, device="cuda", generator=generator).bfloat16()
    weight = torch.randn(width, device=x.device, generator=generator).bfloat16()
    actual = rmsnorm_cast_before_weight_bitexact(x, weight, 1e-5)
    _assert_bits(actual, _reference(x, weight, 1e-5))


@pytest.mark.parametrize(
    "width,tokens,use_fusion",
    [
        (32, 17, False),
        (64, 17, True),
        (80, 320, True),
        (96, 4096, True),
        (127, 17, True),
        (128, 8, True),
        (129, 17, False),
        (160, 257, True),
        (192, 320, True),
        (252, 17, True),
        (256, 8, True),
        (512, 257, True),
        (768, 320, True),
        (1024, 4096, True),
        (1152, 320, True),
        (1536, 257, True),
        (2048, 320, True),
        (2560, 17, True),
        (3072, 4096, True),
        (3840, 320, True),
        (4096, 320, True),
        (5120, 320, True),
        (6144, 257, True),
        (7168, 320, True),
        (8128, 8, True),
        (8132, 17, False),
        (8192, 320, False),
        (3072, 7, False),
    ],
)
@requires_hcu
def test_common_widths(width, tokens, use_fusion):
    generator = torch.Generator(device="cuda").manual_seed(42)
    shape = (2, tokens, width)
    x = torch.randn(shape, device="cuda", generator=generator)
    x[:, ::3] *= 1e-3
    x[:, 1::3] *= 1e3
    x = x.bfloat16()
    weight = torch.randn(width, device=x.device, generator=generator).bfloat16()
    scale = torch.randn((2, 1, width + 16), device=x.device, generator=generator).bfloat16()
    scale = scale[..., :width]
    residual = torch.randn(shape, device=x.device, generator=generator).bfloat16()

    for eps in (1e-6, 1e-5):
        assert can_use_rmsnorm_cast_before_weight(x, weight, eps)
        expected = _reference(x, weight, eps)
        _assert_bits(rmsnorm_cast_before_weight_bitexact(x, weight, eps), expected)
        for skip in (None, residual):
            assert can_use_rmsnorm_cast_before_weight_scale(x, weight, scale, skip, eps) == use_fusion
            scaled = expected * scale
            _assert_bits(
                rmsnorm_cast_before_weight_scale_bitexact(x, weight, scale, skip, eps),
                scaled if skip is None else skip + scaled,
            )


@requires_hcu
@pytest.mark.parametrize("rows,width", [(7, 3072), (257, 129), (4096, 8192)])
def test_split_rmsnorm_graph(rows, width):
    generator = torch.Generator(device="cuda").manual_seed(71)
    x = torch.randn((rows, width), device="cuda", generator=generator)
    amplitude = torch.logspace(-3, 3, rows, device=x.device)[:, None]
    x = (x * amplitude).bfloat16()
    weight = torch.randn(width, device=x.device, generator=generator).bfloat16()
    eps = 1e-6

    assert can_use_rmsnorm_cast_before_weight(x, weight, eps)
    _assert_bits(rmsnorm_cast_before_weight_bitexact(x, weight, eps), _reference(x, weight, eps))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = rmsnorm_cast_before_weight_bitexact(x, weight, eps)
    for _ in range(3):
        x.normal_(generator=generator)
        x.mul_(amplitude)
        graph.replay()
        _assert_bits(actual, _reference(x, weight, eps))


@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("width", [80, 192, 3072, 3840, 8192])
@requires_hcu
def test_rmsnorm_cast_before_weight_scale_graph(with_residual, width):
    x = torch.randn((2, 320, width), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn_like(x[0, 0])
    scale = torch.randn((2, 1, width + 256), device=x.device, dtype=x.dtype)[..., :width]
    residual = torch.randn_like(x) if with_residual else None
    eps = 1e-6

    def fused():
        return rmsnorm_cast_before_weight_scale_bitexact(x, weight, scale, residual, eps)

    def reference():
        value = _reference(x, weight, eps) * scale
        return value if residual is None else residual + value

    _assert_bits(fused(), reference())
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = fused()
    for _ in range(3):
        x.normal_()
        scale.normal_()
        if residual is not None:
            residual.normal_()
        graph.replay()
        _assert_bits(actual, reference())
