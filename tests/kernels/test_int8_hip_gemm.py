# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""GPU verification for native gfx938 INT8 HIP GEMM alignment and launch guards."""

import ctypes

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx938",
    reason="requires gfx938 HCU device",
)


def _ref_int8_gemm(a, w_nk, sa, sw, bias=None):
    out = (a.cpu().int() @ w_nk.cpu().int().t()).float()
    out = out * sa.cpu().view(-1, 1) * sw.cpu().view(1, -1)
    if bias is not None:
        out = out + bias.cpu().float().view(1, -1)
    return out.bfloat16()


@pytest.mark.parametrize("m,n,k,expected_kid", [
    (2, 513, 512, 0),
    (2, 10241, 512, 3),
    (2, 516, 512, 0),
    (17, 2049, 2048, 6),
])
@torch.inference_mode()
def test_int8_hip_gemm_odd_n_alignment_parity(m, n, k, expected_kid):
    from hcu_adapter.kernels.int8_hip_gemm_cpp import select_kernel_id, try_hip_scaled_mm

    assert select_kernel_id(m, n, k) == expected_kid
    torch.manual_seed(m * 100 + n + k)
    a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
    w_nk = torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8)
    sa = (2.0 ** torch.randint(-10, -4, (m, 1), device="cuda", dtype=torch.float32))
    sw = (2.0 ** torch.randint(-10, -4, (n, 1), device="cuda", dtype=torch.float32))
    bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16)

    out_no_bias = try_hip_scaled_mm(a, w_nk, sa, sw)
    assert out_no_bias is not None
    torch.testing.assert_close(out_no_bias.cpu(), _ref_int8_gemm(a, w_nk, sa, sw), rtol=0, atol=0)

    out_bias = try_hip_scaled_mm(a, w_nk, sa, sw, bias=bias)
    assert out_bias is not None
    torch.testing.assert_close(out_bias.cpu(), _ref_int8_gemm(a, w_nk, sa, sw, bias=bias), rtol=1e-2, atol=1e-2)
    torch.cuda.synchronize()


@torch.inference_mode()
def test_int8_hip_gemm_launch_error_raises_and_bounds_return_none(monkeypatch):
    from hcu_adapter.kernels import int8_hip_gemm_cpp as hip_gemm

    assert hip_gemm.select_kernel_id(32, 512, 1 << 27) is None
    assert hip_gemm.warmup()

    lib = hip_gemm._compile_or_load_library()
    assert lib is not None

    a = torch.randint(-8, 9, (2, 512), device="cuda", dtype=torch.int8)
    w_nk = torch.randint(-8, 9, (512, 512), device="cuda", dtype=torch.int8)
    sa = torch.ones((2, 1), device="cuda", dtype=torch.float32)
    sw = torch.ones((512, 1), device="cuda", dtype=torch.float32)
    out = torch.empty((2, 512), device="cuda", dtype=torch.bfloat16)

    # Admission miss returns negative code (< 0) without launching.
    rc_bounds = lib.hcu_int8_hip_run(
        ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream)),
        ctypes.c_int(5),
        ctypes.c_void_p(int(a.data_ptr())),
        ctypes.c_void_p(int(w_nk.data_ptr())),
        ctypes.c_void_p(int(sa.data_ptr())),
        ctypes.c_void_p(int(sw.data_ptr())),
        ctypes.c_void_p(0),
        ctypes.c_int(0),
        ctypes.c_void_p(int(out.data_ptr())),
        ctypes.c_int(32),
        ctypes.c_int(512),
        ctypes.c_int(1 << 27),
    )
    assert rc_bounds < 0

    # Force a real HIP launch error (hipErrorStreamCaptureInvalidated = 901) cleanly.
    cap = torch.cuda.Stream()
    hip = ctypes.CDLL("libamdhip64.so")
    hip.hipStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
    hip.hipStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    hip.hipStreamSynchronize.argtypes = [ctypes.c_void_p]
    assert hip.hipStreamBeginCapture(ctypes.c_void_p(cap.cuda_stream), 0) == 0
    _ = hip.hipStreamSynchronize(ctypes.c_void_p(cap.cuda_stream))
    _ = hip.hipGetLastError()
    try:
        with torch.cuda.stream(cap):
            with pytest.raises(RuntimeError, match=r"hcu_int8_hip_run launch failed.*kernel_id=0.*shape=\(2, 512, 512\).*hipError="):
                hip_gemm.try_hip_scaled_mm(a, w_nk, sa, sw)
    finally:
        g = ctypes.c_void_p()
        hip.hipStreamEndCapture(ctypes.c_void_p(cap.cuda_stream), ctypes.byref(g))
        if g.value:
            hip.hipGraphDestroy(g)
        hip.hipGetLastError()


@pytest.mark.parametrize("m,n,k", [(4, 512, 256), (40, 8192, 5120)])
def test_hip_shape_miss_does_not_load_library(monkeypatch, m, n, k):
    from hcu_adapter.kernels import int8_hip_gemm_cpp as hip

    monkeypatch.delenv("HCU_INT8_HIP_GEMM", raising=False)
    monkeypatch.setattr(hip, "_compile_or_load_library", lambda: pytest.fail("loaded on miss"))
    a = torch.empty((m, k), device="cuda", dtype=torch.int8)
    w = torch.empty((n, k), device="cuda", dtype=torch.int8)
    assert hip.select_kernel_id(m, n, k) is None
    assert hip.try_hip_scaled_mm(a, w, torch.ones(m, device="cuda"),
                                 torch.ones(n, device="cuda")) is None


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two devices")
def test_hip_cross_device_cold_capture_and_warm_launch(monkeypatch):
    from hcu_adapter.kernels import int8_hip_gemm_cpp as hip

    monkeypatch.delenv("HCU_INT8_HIP_GEMM", raising=False)
    monkeypatch.setattr(hip, "_LIB_CACHE", None)
    monkeypatch.setattr(hip, "_BUILD_FAILED", False)
    with torch.cuda.device(1):
        a = torch.ones((4, 512), device="cuda", dtype=torch.int8)
        w = torch.ones((512, 512), device="cuda", dtype=torch.int8)
        args = (a, w, torch.ones(4, device="cuda"), torch.ones(512, device="cuda"))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with monkeypatch.context() as mp:
            mp.setattr(hip, "_cache_dir", lambda: pytest.fail("cold load during capture"))
            with torch.cuda.graph(graph, stream=stream):
                sentinel = a + 1
                with torch.cuda.device(0):
                    result = hip.try_hip_scaled_mm(*args)
                    assert torch.cuda.current_device() == 0
        assert result is None and hip._LIB_CACHE is None
        graph.replay()
        assert sentinel.eq(2).all()
        assert hip.warmup()
        with torch.cuda.device(0):
            out = hip.try_hip_scaled_mm(*args)
            assert torch.cuda.current_device() == 0
        assert out is not None and out.device == a.device and out.eq(512).all()


@torch.inference_mode()
def test_hip_gemm_reads_logical_negative_views():
    from hcu_adapter.kernels.int8_hip_gemm_cpp import try_hip_scaled_mm

    a = torch.ones((4, 512), device="cuda", dtype=torch.int8)
    w = torch.ones((512, 512), device="cuda", dtype=torch.int8)
    sa = torch.ones(4, device="cuda")
    sw = torch.ones(512, device="cuda")
    bias = torch.full((512,), 128., device="cuda")
    for i in range(5):
        args = [a, w, sa, sw, bias]
        args[i] = torch._neg_view(args[i])
        expected = 512 - 128 if i == 4 else -512 + 128
        assert try_hip_scaled_mm(*args).eq(expected).all()
