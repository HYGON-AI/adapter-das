# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""vLLM DeepGEMM bridge: opt-in gate, alias install, and find_spec plumbing.

CPU plumbing only — a clean interpreter with a fake DTK ``deepgemm`` provider
checks route selection. vllm probes availability with
``importlib.util.find_spec`` (vllm.utils.deep_gemm.has_deep_gemm), unlike
sglang's bare ``import deep_gemm``; the shim must therefore expose a real
``__spec__`` or find_spec raises ValueError. That vllm-specific contract is what
this file pins down. Kernel numerics live in tests/kernels.
"""
import os
from pathlib import Path
import subprocess
import sys


def _run(script, extra_env=None):
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, HCU_ADAPTER_HOST="none", HIP_VISIBLE_DEVICES="",
               CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(root))
    for key in ("HCU_DEEPGEMM_BRIDGE", "VLLM_HCU_USE_CUSTOM_OPS", "HCU_CONFIG",
                "HCU_TRITON_CONTIG", "HCU_TRITON_MASKED_FP8"):
        env.pop(key, None)
    if extra_env:
        env.update(extra_env)
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env, cwd=root, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_default_is_optin_disabled():
    # The registry default for HCU_DEEPGEMM_BRIDGE is "0": DeepGEMM stays off
    # until explicitly enabled, on both the gate and the installer.
    _run(r"""
import sys
from hcu_adapter.infra import hcu_env
from hcu_adapter.bridges import vllm_deep_gemm
assert hcu_env.enabled("HCU_DEEPGEMM_BRIDGE") is False
assert vllm_deep_gemm.support_deep_gemm() is False
assert vllm_deep_gemm.install() is False
assert "deep_gemm" not in sys.modules
""")


def test_custom_ops_master_switch_disables():
    _run(r"""
from hcu_adapter.bridges import vllm_deep_gemm
assert vllm_deep_gemm.support_deep_gemm() is False
assert vllm_deep_gemm.install() is False
""", extra_env={"HCU_DEEPGEMM_BRIDGE": "1", "VLLM_HCU_USE_CUSTOM_OPS": "0"})


def test_explicit_optout_disabled():
    _run(r"""
import sys
from hcu_adapter.bridges import vllm_deep_gemm
assert vllm_deep_gemm.support_deep_gemm() is False
assert vllm_deep_gemm.install() is False
assert "deep_gemm" not in sys.modules
""", extra_env={"HCU_DEEPGEMM_BRIDGE": "0"})


def test_optin_without_wheel_is_noop():
    # Enabled but no usable DTK deepgemm wheel: probe() is None, so vllm keeps
    # its vendored/fallback path instead of a partial alias.
    _run(r"""
import importlib.util
import sys
orig = importlib.util.find_spec
importlib.util.find_spec = lambda k, *a, **kw: (
    None if k == "deepgemm" else orig(k, *a, **kw)
)
from hcu_adapter.bridges import vllm_deep_gemm
assert vllm_deep_gemm.support_deep_gemm() is False
assert vllm_deep_gemm.install() is False
assert "deep_gemm" not in sys.modules
""", extra_env={"HCU_DEEPGEMM_BRIDGE": "1"})


def test_invalid_master_and_disabled_block_kernels():
    _run(r"""
import os, sys
from hcu_adapter.bridges import vllm_deep_gemm as bridge
try:
    bridge.install()
except ValueError as exc:
    assert 'VLLM_HCU_USE_CUSTOM_OPS' in str(exc)
else:
    raise AssertionError('invalid master switch accepted')
os.environ.pop('VLLM_HCU_USE_CUSTOM_OPS')
for key in ('HCU_TRITON_MASKED_FP8', 'HCU_TRITON_CONTIG'):
    os.environ[key] = '0'
    assert not bridge.install() and not bridge.support_deep_gemm()
    del os.environ[key]
assert 'deepgemm' not in sys.modules
""", extra_env={"HCU_DEEPGEMM_BRIDGE": "1", "VLLM_HCU_USE_CUSTOM_OPS": "invalid"})


def test_optin_install_registers_findable_deep_gemm():
    # Core vllm contract: after install the shim is importable AND find_spec
    # resolves it (a None __spec__ would make vllm's has_deep_gemm raise).
    _run(r"""
import sys
import types
import importlib.util

raw = types.ModuleType("deepgemm")
raw.__file__ = "<fake-deepgemm>"
for key in ("m_grouped_bf16_gemm_nt_masked", "fp8_m_grouped_gemm_nt_masked",
            "m_grouped_fp8_gemm_nt_contiguous", "fp8_paged_mqa_logits",
            "get_paged_mqa_logits_metadata", "get_num_sms", "fp8_mqa_logits"):
    setattr(raw, key, lambda *a, **k: None)
sys.modules["deepgemm"] = raw
for k in list(sys.modules):
    if k == "deep_gemm" or k.startswith("deep_gemm."):
        del sys.modules[k]
import torch
raw.fp8_gemm = lambda *a, **kw: None
raw._get_current_gfx_arch = lambda: 'gfx936'
raw.m_grouped_fp8_gemm_nt_masked = lambda *a, **kw: 'wrong provider'
for suffix, symbols in {
    'deep_gemm_fp8_triton': ('m_grouped_fp8_gemm_nt_contiguous', 'fp8_m_grouped_gemm_nt_masked'),
    'deep_gemm_contig_triton': ('m_grouped_bf16_gemm_nt_contiguous',
        'get_mk_alignment_for_contiguous_layout', 'set_mk_alignment_for_contiguous_layout'),
    'deep_gemm_masked_triton': ('m_grouped_bf16_gemm_nt_masked',),
}.items():
    module = types.ModuleType('hcu_adapter.features.deep_gemm.' + suffix)
    for name in symbols:
        setattr(module, name, lambda *a, _name=name: _name)
    sys.modules[module.__name__] = module

from hcu_adapter.bridges import vllm_deep_gemm
assert vllm_deep_gemm.support_deep_gemm() is False
impl = sys.modules['hcu_adapter.features.deep_gemm.deep_gemm_fp8_triton']
masked_impl = impl.fp8_m_grouped_gemm_nt_masked
impl.fp8_m_grouped_gemm_nt_masked = None
assert not vllm_deep_gemm.install() and 'deep_gemm' not in sys.modules
impl.fp8_m_grouped_gemm_nt_masked = masked_impl
assert vllm_deep_gemm.install() is True
assert vllm_deep_gemm.support_deep_gemm() is True
shim = sys.modules["deep_gemm"]
assert not hasattr(shim, 'fp8_gemm_nt') and hasattr(raw, 'fp8_gemm')
first = shim.m_grouped_fp8_gemm_nt_contiguous
assert vllm_deep_gemm.install() and shim.m_grouped_fp8_gemm_nt_contiguous is first
scale = torch.ones(2, 2, 2)
kwargs = dict(sf=scale, mn=256, k=256, recipe=(1,128,128), num_groups=2,
              is_sfa=False, disable_ue8m0_cast=True)
assert shim.transform_sf_into_required_layout(**kwargs) is scale
for bad in (dict(sf=scale.int()), dict(k=512), dict(disable_ue8m0_cast=False)):
    try:
        shim.transform_sf_into_required_layout(**(kwargs | bad))
    except (ValueError, NotImplementedError):
        pass
    else:
        raise AssertionError('invalid scale contract accepted')
b = (torch.empty(2,256,256), scale)
assert first(None, b, None, None, disable_ue8m0_cast=True) == 'm_grouped_fp8_gemm_nt_contiguous'
masked = shim.m_grouped_fp8_gemm_nt_masked
assert masked is shim.fp8_m_grouped_gemm_nt_masked
assert masked(None, b, None, None, 16, disable_ue8m0_cast=True) == 'fp8_m_grouped_gemm_nt_masked'
del shim.transform_sf_into_required_layout
assert not vllm_deep_gemm.support_deep_gemm()
for name in ("deep_gemm", "deep_gemm.utils", "deep_gemm.utils.layout"):
    assert sys.modules[name].__spec__ is not None, name
    assert importlib.util.find_spec(name) is not None, name
""", extra_env={"HCU_DEEPGEMM_BRIDGE": "1"})


def test_preloaded_third_party_deep_gemm_is_not_modified():
    _run(r"""
import sys
import types

third_party = types.ModuleType("deep_gemm")
third_party.__spec__ = None
sentinel = lambda *a, **k: "third-party"
third_party.m_grouped_fp8_gemm_nt_contiguous = sentinel
raw = types.ModuleType("deepgemm")
sys.modules["deep_gemm"] = third_party
sys.modules["deepgemm"] = raw
from hcu_adapter.bridges import vllm_deep_gemm
assert vllm_deep_gemm.install() is False
assert not vllm_deep_gemm.support_deep_gemm()
assert sys.modules["deep_gemm"] is third_party
assert third_party.__spec__ is None
assert third_party.m_grouped_fp8_gemm_nt_contiguous is sentinel
assert "deep_gemm.utils" not in sys.modules
""", extra_env={"HCU_DEEPGEMM_BRIDGE": "1"})


def test_channel_pack_follows_reloads_and_accepts_prepacked_weights():
    _run(r"""
import torch
from hcu_adapter.bridges.vllm_deep_gemm import _grouped

def pack(weight):
    return weight.clone().view(2, 2, 8, 2, 4, 16, 16)

def native(a, b, output):
    return b[0]

dispatch = _grouped(None, native, pack)
def run(w):
    return dispatch((torch.empty(4,128), torch.ones(4)),
                    (w, torch.ones(2,256)), None, disable_ue8m0_cast=True)

weight = torch.nn.Parameter(torch.ones(2,256,128).to(torch.float8_e4m3fn),
                            requires_grad=False)
first = run(weight)
assert first.dim() == 7 and first.float().min() == 1
assert run(first) is first
weight.data.copy_(torch.zeros_like(weight))
assert run(weight).float().max() == 0
with torch.inference_mode():
    fresh = weight.clone()
    assert fresh.is_inference() and run(fresh).float().max() == 0
""")
