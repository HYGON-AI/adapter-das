# SPDX-License-Identifier: Apache-2.0
"""Exercise device admission independently of the GPU launch test's skip condition."""
from pathlib import Path
from runpy import run_path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("arch,cus,expected", [
    ("gfx938", 64, True), ("gfx938", 72, True), ("gfx938", 80, False),
    ("gfx942", 72, False),
])
def test_staging_device_policy(monkeypatch, arch, cus, expected):
    # The CPU job has no Triton. Only stub the kernel decorator and annotations.
    triton = ModuleType("triton")
    triton.jit = lambda fn: fn
    triton.language = ModuleType("triton.language")
    triton.language.constexpr = object
    source = Path(__file__).resolve().parents[2] / "hcu_adapter/kernels/fp4_staging_triton.py"
    with monkeypatch.context() as isolated:
        isolated.setitem(sys.modules, "triton", triton)
        isolated.setitem(sys.modules, "triton.language", triton.language)
        supports = run_path(str(source))["supports_staging_device"]

    props = SimpleNamespace(gcnArchName=arch + ":xnack-", multi_processor_count=cus)
    monkeypatch.setattr(torch.version, "hip", "mock")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    assert supports("cuda:1") is expected
