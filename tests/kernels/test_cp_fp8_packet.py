# SPDX-License-Identifier: Apache-2.0
import os
from unittest.mock import patch

import pytest
import torch

from hcu_adapter.kernels import cp_fp8_packet_triton as packet


@pytest.mark.parametrize("k_scale,v_scale", [(0.5, 1.0), (None, 2.0)])
def test_non_unit_scales_rejected_before_launch(k_scale, v_scale):
    with patch.object(packet, "_pack") as kernel, pytest.raises(ValueError, match="unit"):
        packet.pack_unit_scale_fp8_kv(None, None, None, k_scale, v_scale)
    kernel.__getitem__.assert_not_called()


def test_empty_rank_has_no_kernel_launch():
    x = torch.empty((0, 512), dtype=torch.bfloat16)
    with patch.object(packet, "_pack") as kernel:
        out = packet.pack_unit_scale_fp8_kv(x, x, x[:, :128], 1.0, None)
    assert out.shape == (0, 1152)
    assert out.dtype == torch.uint8 and out.device == x.device
    kernel.__getitem__.assert_not_called()


def test_nonempty_rank_requires_triton():
    x = torch.empty((1, 512), dtype=torch.bfloat16)
    with patch.object(packet, "triton", None), pytest.raises(ModuleNotFoundError, match="triton"):
        packet.pack_unit_scale_fp8_kv(x, x, x[:, :128], None, 1.0)


@pytest.mark.parametrize("rows", [1, 4, 7])
def test_packet_matches_minimax_cp_layout(rows):
    if os.getenv("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.version.hip and torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("Requires a HIP device or TRITON_INTERPRET=1")
    values = torch.arange(rows * 1168).reshape(rows, 1168)
    source = ((values % 31) - 15).to(torch.bfloat16)
    source[:, :4] = torch.tensor([-512, -448, 448, 512])
    source[:, 512:516] = torch.tensor([512, 448, -448, -512])
    src = source.to(device)
    k, v, index = src[:, :512], src[:, 512:1024], src[:, 1024:1152]
    out = packet.pack_unit_scale_fp8_kv(k, v, index, None, 1.0)
    ref = source[:, :1152].clone()
    ref[:, :1024].clamp_(-448, 448)
    assert out.device == src.device and out.dtype == torch.uint8
    assert out.shape == (rows, 1152) and out.is_contiguous()
    assert torch.equal(out.cpu(), ref.to(torch.float8_e4m3fn).view(torch.uint8))


@pytest.mark.skipif(not (torch.version.hip and torch.cuda.is_available()), reason="Requires HIP FP8 rounding")
def test_device_halfway_rounding_matches_e4m3fn():
    values = torch.arange(7 * 1152).reshape(7, 1152)
    ref = ((values % 127) - 63).to(torch.bfloat16)
    x = ref.cuda()
    out = packet.pack_unit_scale_fp8_kv(x[:, :512], x[:, 512:1024], x[:, 1024:], 1.0, 1.0)
    assert torch.equal(out.cpu(), ref.to(torch.float8_e4m3fn).view(torch.uint8))
