# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise FP4 dispatch on a non-current device without a HIP card."""
from contextlib import contextmanager
from pathlib import Path
from runpy import run_path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("live_only", [False, True])
def test_stage_decode_pages_uses_cache_device(monkeypatch, live_only):
    triton = ModuleType("triton")
    triton.jit = lambda fn: fn
    triton.cdiv = lambda a, b: (a + b - 1) // b
    triton.language = ModuleType("triton.language")
    triton.language.constexpr = object
    path = Path(__file__).resolve().parents[2] / "hcu_adapter/kernels/fp4_staging_triton.py"
    with monkeypatch.context() as isolated:
        isolated.setitem(sys.modules, "triton", triton)
        isolated.setitem(sys.modules, "triton.language", triton.language)
        stage = run_path(str(path))["stage_decode_pages"]

    current = [0]
    launched = []

    def properties(device):
        index = getattr(device, "index", device)
        return SimpleNamespace(
            gcnArchName="gfx938:xnack-", multi_processor_count=72 if index == 1 else 80
        )

    @contextmanager
    def switch_device(device):
        current.append(getattr(device, "index", device))
        try:
            yield
        finally:
            current.pop()

    class Kernel:
        def __getitem__(self, grid):
            def launch(cache, *args, **kwargs):
                launched.append((torch.cuda.current_device(), cache.device.index))
            return launch

    def tensor(shape, dtype):
        meta = torch.empty(shape, dtype=dtype, device="meta")
        return SimpleNamespace(
            device=torch.device("cuda:1"), is_cuda=True, dtype=dtype, shape=meta.shape,
            ndim=meta.ndim, stride=meta.stride, is_contiguous=meta.is_contiguous,
        )

    args = (
        tensor((4, 32, 68), torch.uint8),
        tensor((1, 2), torch.int32),
        tensor((1,), torch.int32),
        tensor((1, 1, 4352), torch.uint8),
        tensor((1, 1), torch.int32),
    )
    monkeypatch.setattr(torch.version, "hip", "mock")
    monkeypatch.setattr(torch.cuda, "device", switch_device)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[-1])
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    kernel = "_stage_fp4_live_pages" if live_only else "_stage_fp4_pages"
    monkeypatch.setitem(stage.__globals__, kernel, Kernel())

    assert stage(*args, live_only=live_only)
    assert torch.cuda.current_device() == 0
    assert launched == [(1, 1)]
