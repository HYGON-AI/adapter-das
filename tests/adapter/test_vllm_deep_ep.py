# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""vLLM DeepEP bridge: opt-out gate and dispatch signature translation.

CPU plumbing only — a clean interpreter with a mocked DTK ``deep_ep`` Buffer.
The translation is the host-agnostic dispatch patch shared with sglang; this
pins that vllm's call shape (routing weights only at combine, ``topk_weights``
present in the caller frame) is translated to the DTK fork shape. Multi-card EP
numerics need a multi-HCU MoE environment and are out of scope here.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def _run(script, extra_env=None):
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, HCU_ADAPTER_HOST="none", HIP_VISIBLE_DEVICES="",
               CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(root))
    env.pop("HCU_DEEPEP_BRIDGE", None)
    env.pop("VLLM_HCU_USE_CUSTOM_OPS", None)
    if extra_env:
        env.update(extra_env)
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env, cwd=root, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_optional_package_failures_and_upstream_abi_are_noops():
    _run(r"""
import importlib.machinery
import sys
import types
from hcu_adapter.bridges import vllm_deep_ep
class Broken:
    def find_spec(self, name, *args):
        if name == 'deep_ep':
            return importlib.machinery.ModuleSpec(name, self)
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        raise ImportError('missing native dependency')
sys.meta_path.insert(0, Broken())
assert vllm_deep_ep.install() is False
m = sys.modules['deep_ep'] = types.ModuleType('deep_ep')
assert vllm_deep_ep.install() is False
class Buffer:
    low_latency_dispatch = iter  # no inspectable signature
m.Buffer = Buffer
assert vllm_deep_ep.install() is False
def upstream(self, x, topk_idx, capacity, experts, use_fp8=False):
    pass
Buffer.low_latency_dispatch = upstream
assert vllm_deep_ep.install() is False
assert Buffer.low_latency_dispatch is upstream
""")


_DTK_WHEEL = r"""
import sys, types, inspect
class Buffer:
    def low_latency_dispatch(self, x, topk_idx, topk_weight, num_max, num_experts, quant_type=1, **kw):
        return (None, None), None, None, None, None
m = types.ModuleType("deep_ep"); m.Buffer = Buffer
sys.modules["deep_ep"] = m
"""


def test_optout_disabled():
    _run(r"""
import sys
from hcu_adapter.bridges import vllm_deep_ep
assert vllm_deep_ep.install() is False
assert "deep_ep" not in sys.modules
""" + _DTK_WHEEL + r"""
original = Buffer.low_latency_dispatch
assert vllm_deep_ep.install() is False
assert sys.modules["deep_ep"] is m
assert Buffer.low_latency_dispatch is original
assert not hasattr(original, "_hcu_accepts_quant_type")
""", extra_env={"HCU_DEEPEP_BRIDGE": "0"})


def test_default_enabled_applies_patch():
    _run(_DTK_WHEEL + r"""
import torch
native_signature = inspect.signature(Buffer.low_latency_dispatch)
from hcu_adapter.bridges import vllm_deep_ep
assert vllm_deep_ep.install() is True
assert Buffer.low_latency_dispatch.__name__ == "_ll_dispatch_v0521"
assert inspect.signature(Buffer.low_latency_dispatch) == native_signature
first = Buffer.low_latency_dispatch
assert vllm_deep_ep.install() and Buffer.low_latency_dispatch is first
assert 'topk_weight' in inspect.signature(Buffer().low_latency_dispatch).parameters
""")


def test_noop_without_wheel():
    _run(r"""
import importlib.util
import sys
orig = importlib.util.find_spec
importlib.util.find_spec = lambda k, *a, **kw: (
    None if k == "deep_ep" else orig(k, *a, **kw)
)
from hcu_adapter.bridges import vllm_deep_ep
assert vllm_deep_ep.install() is False
assert "deep_ep" not in sys.modules
""", extra_env={"HCU_DEEPEP_BRIDGE": "1"})


def test_xdp_capacity_uses_current_device_and_native_size():
    _run(r"""
import ctypes
from types import SimpleNamespace
from hcu_adapter.infra import hip_metadata as hip

runtime = SimpleNamespace()
hip._runtime = lambda: runtime
hip.current_device = lambda: 3
assert hip.xdp_capacity() is None

def query(enabled, size, device):
    assert device == 3
    ctypes.cast(enabled, ctypes.POINTER(ctypes.c_int))[0] = active
    ctypes.cast(size, ctypes.POINTER(ctypes.c_size_t))[0] = 1 << 32
    return 0

runtime.duGetXdpSize = query
active = 1
assert hip.xdp_capacity() == (1 << 32)
active = 0
assert hip.xdp_capacity() == 0
""")


def test_dtk_xdp_heap_admission_and_constructor_scope():
    _run(_DTK_WHEEL + r"""
import os
from hcu_adapter.bridges import vllm_deep_ep
from hcu_adapter.infra import hip_metadata

flag = "ROCSHMEM_GDR_DISABLE_XDP"
os.environ.pop(flag, None)
seen = []

def construct(self, group, num_nvl_bytes=0, num_rdma_bytes=0, low_latency_mode=False):
    seen.append((num_rdma_bytes, os.environ.get(flag)))
    if group == "fail":
        raise RuntimeError("native failure")

Buffer.__init__ = construct
utils = types.ModuleType("deep_ep.utils")
utils._get_rocshmem_heap_size = lambda size: size + 64
sys.modules["deep_ep.utils"] = utils
hip_metadata.xdp_capacity = lambda: 4096
assert vllm_deep_ep.install()
wrapped = Buffer.__init__
assert vllm_deep_ep.install() and Buffer.__init__ is wrapped
assert inspect.signature(wrapped) == inspect.signature(construct)
Buffer("ht", num_rdma_bytes=5000)
Buffer("ll", 0, 4032, True)
Buffer("ll", low_latency_mode=True, num_rdma_bytes=4033)
assert seen == [(5000, None), (4032, None), (4033, "1")], seen
assert flag not in os.environ
try:
    Buffer("fail", 0, 4050, True)
except RuntimeError as exc:
    assert str(exc) == "native failure"
else:
    raise AssertionError("constructor failure suppressed")
assert seen[-1] == (4050, "1") and flag not in os.environ
for explicit in ("0", "1", ""):
    os.environ[flag] = explicit
    Buffer("ll", 0, 4051, True)
    assert seen[-1] == (4051, explicit) and os.environ[flag] == explicit
del os.environ[flag]
for capacity in (0, None):
    hip_metadata.xdp_capacity = lambda: capacity
    Buffer("ll", 0, 4052, True)
    assert seen[-1] == (4052, None)
hip_metadata.xdp_capacity = lambda: 4096
os.environ["VLLM_HCU_USE_CUSTOM_OPS"] = "0"
Buffer("ll", 0, 4053, True)
assert seen[-1] == (4053, None)
""")


@pytest.mark.parametrize("master", ["0", "1"])
def test_dispatch_translation_for_vllm_callshape(master):
    _run(r"""
import sys
import types
import torch

calls = {}
class Buffer:
    def low_latency_dispatch(self, x, topk_idx, topk_weight, num_max, num_experts,
                             quant_type=1, quant_group_size=0, fp8_round_scale=False,
                             async_finish=False, return_recv_hook=False, x_scales=None,
                             ll_route_hint=None):
        calls.update(topk_weight=topk_weight, quant_type=quant_type,
                     num_max=num_max, num_experts=num_experts)
        return (None, None), None, None, None, None

m = types.ModuleType("deep_ep")
m.Buffer = Buffer
sys.modules["deep_ep"] = m

from hcu_adapter.bridges import vllm_deep_ep
assert vllm_deep_ep.install() is True
assert Buffer.low_latency_dispatch.__name__ == "_ll_dispatch_v0521"

# vllm deepep_ll.prepare_async carries topk_weights as a local; dispatch omits them.
def prepare_async(a1, topk_weights, topk_ids, num_experts):
    return Buffer().low_latency_dispatch(
        a1, topk_ids, 128, num_experts,
        use_fp8=True, use_ue8m0=False, round_scale=False,
        async_finish=False, return_recv_hook=True,
    )

tw = torch.zeros(1, 2)
prepare_async(torch.zeros(1, 8), tw, torch.zeros(1, 2, dtype=torch.long), 8)
assert calls["topk_weight"] is tw          # taken from the caller frame
assert calls["quant_type"] == 2            # fp8, non-ue8m0
assert calls["num_max"] == 128 and calls["num_experts"] == 8
Buffer().low_latency_dispatch(None, None, tw, 64, 4, quant_type=1)
assert calls['quant_type'] == 1 and calls['num_max'] == 64
""", extra_env={"HCU_DEEPEP_BRIDGE": "1", "VLLM_HCU_USE_CUSTOM_OPS": master})
