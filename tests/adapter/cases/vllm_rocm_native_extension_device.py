# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Catch deferred HIP bundle failures even when native imports succeed."""

import os
import subprocess
import sys

import pytest


_PROBE = """
import sys

import torch

order = sys.argv[1]
if torch.cuda.is_initialized():
    raise RuntimeError("Expected a fresh worker before loading ROCm kernels")
if order == "device-first":
    torch.cuda.init()

# Check the dispatcher too: a shared library may register LLMM1 without
# creating a Python module, including the stable library on v0.36.
if (
    "vllm._rocm_C" in sys.modules
    or "vllm._C_stable_libtorch" in sys.modules
    or hasattr(torch.ops._rocm_C, "LLMM1")
):
    raise RuntimeError("ROCm extension or LLMM1 already loaded before explicit import")

import vllm._rocm_C

print(vllm._rocm_C.__file__)
# v0.36 moved the skinny GEMMs into the stable library, keeping the namespace.
if not hasattr(torch.ops._rocm_C, "LLMM1"):
    import vllm._C_stable_libtorch
    print(vllm._C_stable_libtorch.__file__)
if order == "extension-first" and torch.cuda.is_initialized():
    raise RuntimeError("Device initialized during extension import")
torch.cuda.init()

# Small signed integers keep even partial sums exact in BF16 (<= 256).
gen = torch.Generator().manual_seed(123)
# Exercise every input column. Each pair of rows uses complementary masks,
# selecting exactly one weight from each adjacent pair per row.
x = torch.randint(0, 2, (1, 512), generator=gen) * 2 - 1
weight = torch.randint(0, 2, (128, 512), generator=gen) * 2 - 1
mask = torch.randint(0, 2, (64, 256), generator=gen)
weight[0::2, 0::2] *= mask
weight[0::2, 1::2] *= 1 - mask
weight[1::2, 0::2] *= 1 - mask
weight[1::2, 1::2] *= mask
reference = x.float() @ weight.float().T
for dtype in (torch.float16, torch.bfloat16):
    out = torch.ops._rocm_C.LLMM1(
        weight.to(device="cuda", dtype=dtype), x.to(device="cuda", dtype=dtype), 4
    )
    torch.testing.assert_close(out.cpu(), reference.to(dtype), rtol=0, atol=0)
    print("LLMM1 passed", dtype)
print("ROCM_PROBE_COMPLETE")
"""


@pytest.mark.parametrize("order", ["device-first", "extension-first"])
def test_rocm_native_llmm1(order):
    # Preserve the lane's assigned device and wheel paths, but keep automatic
    # platform discovery from initializing HIP before the requested sequence.
    result = subprocess.run(
        [sys.executable, "-u", "-c", _PROBE, order],
        env=dict(os.environ, HCU_ADAPTER_HOST="none", VLLM_PLUGINS="none"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=120,
    )
    output = result.stdout
    assert result.returncode == 0, output
    assert "ROCM_PROBE_COMPLETE" in output, output
    for marker in ("Unbundle Objects Error", "Failed to decompress input", "Z_DATA_ERROR"):
        assert marker not in output, output
