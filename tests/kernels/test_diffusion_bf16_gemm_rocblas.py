# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch

from hcu_adapter.kernels import diffusion_bf16_gemm_dtk as gemm


def test_cpu_call_preserves_native_dispatch():
    x = torch.zeros((2, 8), dtype=torch.bfloat16)
    weight = torch.zeros((4, 8), dtype=torch.bfloat16)
    with patch.object(gemm, "_library") as library, torch.inference_mode():
        assert gemm.try_linear(x, weight, solution=21363) is None
    library.assert_not_called()


@pytest.mark.parametrize(("rows", "cols", "solution"), [
    (4128, 28672, 21363),
    (9280, 21504, 21379),
])
def test_gfx936_bf16_linear(rows, cols, solution):
    if not torch.cuda.is_available() or gemm.hcu_env.arch_name() != "gfx936":
        pytest.skip("requires one visible DTK gfx936 device")
    if torch.cuda.device_count() != 1 or gemm._library() is None:
        pytest.skip("requires the supported DTK rocBLAS build")
    generator = torch.Generator(device="cuda").manual_seed(42)
    with torch.inference_mode():
        x = torch.randn((rows, 5376), device="cuda", dtype=torch.bfloat16,
                        generator=generator) / 16
        weight = torch.randn((cols, 5376), device="cuda", dtype=torch.bfloat16,
                             generator=generator) / 16
        expected = torch.nn.functional.linear(x, weight)
        result = gemm.try_linear(x, weight, solution=solution)
        assert result is not None
        assert result.shape == expected.shape and result.dtype == expected.dtype
        actual, reference = result.float(), expected.float()
        nrmse = (actual - reference).norm() / reference.norm()
        assert nrmse.item() < 0.004

        with patch.object(gemm.kill_switch, "op_disabled", return_value=True):
            assert gemm.try_linear(x, weight, solution=solution) is None
