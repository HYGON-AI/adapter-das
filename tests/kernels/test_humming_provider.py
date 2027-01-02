# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Offline contracts for the unified HCU Humming provider."""
from __future__ import annotations

import importlib.machinery
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from hcu_adapter.bridges import vllm_capabilities as caps
from hcu_adapter.infra import kill_switch, registry
from hcu_adapter.kernels import humming_dtk as provider


def _fake_spec(tmp_path: Path, *, with_megamoe: bool = False):
    pkg = tmp_path / "humming"
    ops = pkg / "ops"
    ops.mkdir(parents=True, exist_ok=True)
    for name in ("forward.py", "transform.py"):
        (pkg / name).write_text("", encoding="utf-8")
    for name in ("hip_w4a8.py", "hip_w8a8.py", "hip_w4a16.py", "hip_w16a16.py"):
        (ops / name).write_text("", encoding="utf-8")
    if with_megamoe:
        (ops / "hip_megamoe.py").write_text("", encoding="utf-8")
    spec = importlib.machinery.ModuleSpec("humming", loader=None, is_package=True)
    spec.submodule_search_locations = [str(pkg)]
    return spec


def test_capability_gate_master_switch_and_fp8_arch_guard(monkeypatch, tmp_path):
    spec = _fake_spec(tmp_path, with_megamoe=False)
    monkeypatch.setattr(provider.importlib.util, "find_spec", lambda name: spec if name == "humming" else None)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)

    assert caps.use_local_humming("gfx938", "humming") is True
    assert caps.use_local_humming("gfx936", "humming") is True
    assert caps.use_local_humming("gfx938", "humming", weight_dtype=torch.float8_e4m3fn) is True
    assert caps.use_local_humming("gfx936", "humming", weight_dtype=torch.float8_e4m3fn) is False
    assert caps.use_local_humming("gfx938", "auto") is False
    assert caps.use_local_humming("cpu", "humming") is False
    assert caps.use_local_humming("gfx946", "humming") is True

    ok, reason = provider.check_available("gfx938", weight_kind="w8a8_fp8")
    assert ok is True and reason is None
    ok, reason = provider.check_available("gfx936", weight_kind="w8a8_fp8")
    assert ok is False and "gfx936" in reason
    ok, reason = provider.check_available("gfx936", weight_kind="w4a8")
    assert ok is True and reason is None
    ok, reason = provider.check_available("gfx938", require_megamoe=True)
    assert ok is False and "hip_megamoe" in reason

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert caps.use_local_humming("gfx938", "humming") is False
    ok, reason = provider.check_available("gfx938")
    assert ok is False and "VLLM_HCU_USE_CUSTOM_OPS" in reason

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_humming")
    assert kill_switch.op_disabled("vllm_humming") is True
    ok, reason = provider.check_available("gfx938")
    assert ok is False and "vllm_humming" in reason


def test_pack_and_gemm_dispatch_preserves_w4a8_scales(monkeypatch, tmp_path):
    spec = _fake_spec(tmp_path)
    monkeypatch.setattr(provider.importlib.util, "find_spec", lambda name: spec if name == "humming" else None)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    provider._load_submodule.cache_clear()
    monkeypatch.setattr(registry, "register", lambda **kw: None)

    w4a8_mod = SimpleNamespace(
        pack_mmac_w4a8=MagicMock(side_effect=lambda t: t + 1),
        hip_w4a8_gemm=MagicMock(return_value="w4a8-out"),
    )
    w8a8_mod = SimpleNamespace(
        pack_w8a8_n32=MagicMock(side_effect=lambda t: t + 2),
        hip_w8a8_gemm=MagicMock(return_value="w8a8-out"),
    )
    w4a16_mod = SimpleNamespace(
        pack_w4a16_n32=MagicMock(return_value="p-w4a16"),
        pack_w4a16_scale=MagicMock(return_value="p-s4a16"),
        hip_w4a16_gemm=MagicMock(return_value="w4a16-out"),
    )
    fake_mods = {
        "humming.ops.hip_w4a8": w4a8_mod,
        "humming.ops.hip_w8a8": w8a8_mod,
        "humming.ops.hip_w4a16": w4a16_mod,
    }
    monkeypatch.setattr(provider, "import_module", fake_mods.__getitem__)

    raw = torch.zeros((4, 64, 8), dtype=torch.int32)
    scale = torch.ones((4, 64), dtype=torch.float32) * 0.25
    packed, out_scale = provider.pack_weight("w4a8", raw, scale, arch="gfx936")
    assert torch.equal(out_scale, scale)
    assert provider.gemm("w4a8", raw, packed, scale, out_scale, gemm_type="indexed", arch="gfx936") == "w4a8-out"

    raw_i8 = torch.zeros((64, 64), dtype=torch.int8)
    packed_i8 = provider.pack_weight("w8a8_int8", raw_i8, arch="gfx938")
    assert provider.gemm("w8a8_int8", raw_i8, packed_i8, scale, scale, arch="gfx938") == "w8a8-out"

    raw_w4a16 = torch.zeros((2, 64, 16), dtype=torch.int32)
    scale_g = torch.ones((2, 64, 4), dtype=torch.bfloat16)
    pw, ps = provider.pack_weight(
        "w4a16", raw_w4a16, scale_g, group_size=32, act_dtype=torch.bfloat16, experts=2, arch="gfx938"
    )
    assert (pw, ps) == ("p-w4a16", "p-s4a16")
    assert provider.gemm("w4a16", raw, pw, None, ps, arch="gfx938") == "w4a16-out"
    provider._load_submodule.cache_clear()


def test_forward_preallocates_output_for_graph_safety(monkeypatch, tmp_path):
    spec = _fake_spec(tmp_path)
    monkeypatch.setattr(provider.importlib.util, "find_spec", lambda name: spec if name == "humming" else None)
    provider._load_submodule.cache_clear()
    monkeypatch.setattr(registry, "register", lambda **kw: None)

    captured = {}

    def fake_humming_forward(layer_config, **kwargs):
        captured.update(kwargs)
        return kwargs["outputs"]

    fake_mods = {
        "humming.forward": SimpleNamespace(humming_forward=fake_humming_forward),
        "humming.dtypes": SimpleNamespace(torch_dtype_map={"bf16": torch.bfloat16}),
    }
    monkeypatch.setattr(provider, "import_module", fake_mods.__getitem__)
    cfg = SimpleNamespace(shape_n=256, pad_shape_n=64, c_dtype="bf16")
    x = torch.randn((8, 128), dtype=torch.bfloat16)
    out = provider.forward(cfg, x, torch.empty(1), compute_config='{"gemm_type":"dense"}')
    assert captured["outputs"] is out
    assert out.shape == (8, 192)
    assert out.dtype == torch.bfloat16

    # N-D (3D) inputs preserve leading dimensions when outputs=None
    x3d = torch.randn((2, 4, 128), dtype=torch.bfloat16)
    out3d = provider.forward(cfg, x3d, torch.empty(1), compute_config='{"gemm_type":"dense"}')
    assert out3d.shape == (2, 4, 192)
    assert out3d.dtype == torch.bfloat16
    provider._load_submodule.cache_clear()


def test_generalized_megamoe_runner_lifecycle(monkeypatch, tmp_path):
    spec = _fake_spec(tmp_path, with_megamoe=True)
    monkeypatch.setattr(provider.importlib.util, "find_spec", lambda name: spec if name == "humming" else None)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    provider._load_submodule.cache_clear()
    monkeypatch.setattr(registry, "register", lambda **kw: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    decode_ws = MagicMock()
    prefill_ws = MagicMock()
    native = SimpleNamespace(
        prepare_slimquant_w4a8_n32=MagicMock(return_value=("pw", "ps")),
        HummingMegaMoEDecodeWorkspace=MagicMock(return_value=decode_ws),
        HummingMegaMoEPrefillWorkspace=MagicMock(return_value=prefill_ws),
    )
    monkeypatch.setattr(provider, "import_module", lambda name: native if name == "humming.ops.hip_megamoe" else None)

    assert provider.megamoe_available("gfx938") is True
    raw = torch.zeros((32, 4096, 1024), dtype=torch.int8)
    scale = torch.ones((32, 4096, 1), dtype=torch.float32)
    assert provider.pack_weight("megamoe_w4a8", raw, scale, arch="gfx938") == ("pw", "ps")

    runner = provider.build_megamoe_runner(
        group="ep", role="decode", num_experts=256, topk=8, hidden=4096, inter=2048,
        capacity=64, activation_clamp_mode="silu", arch="gfx938",
    )
    assert provider.build_megamoe_runner(
        group="ep", role="decode", num_experts=256, topk=8, hidden=4096, inter=2048,
        capacity=64, activation_clamp_mode="silu", arch="gfx938",
    ) is runner
    native.HummingMegaMoEDecodeWorkspace.assert_called_once()

    x = torch.randn((4, 4096), dtype=torch.bfloat16)
    ids = torch.zeros((4, 8), dtype=torch.int32)
    wts = torch.ones((4, 8), dtype=torch.float32)
    runner(x, ids, wts, "w13", "w2")
    decode_ws.forward.assert_called_once()

    provider.close_megamoe_runners()
    decode_ws.close.assert_called_once_with(collective=True)
    with pytest.raises(RuntimeError, match="closed"):
        runner(x, ids, wts, "w13", "w2")
    provider._load_submodule.cache_clear()


def test_check_available_rejects_stub_package_and_missing_hip_modules(monkeypatch, tmp_path):
    # Top-level humming/__init__.py only -> missing forward/transform and all hip_* ops
    pkg = tmp_path / "humming_stub"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    stub_spec = SimpleNamespace(submodule_search_locations=[str(pkg)])
    monkeypatch.setattr(provider.importlib.util, "find_spec", lambda name: stub_spec if name == "humming" else None)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)

    ok, reason = provider.check_available("gfx938")
    assert ok is False and "forward" in reason
    ok_w4, reason_w4 = provider.check_available("gfx938", weight_kind="w4a8", require_hip_op=True)
    assert ok_w4 is False and "hip_w4a8" in reason_w4
    ok_w8, reason_w8 = provider.check_available("gfx938", weight_kind="w8a8_fp8", require_hip_op=True)
    assert ok_w8 is False and "hip_w8a8" in reason_w8

    # Package with forward/transform + hip_w4a8 only -> allows forward & w4a8, rejects w8a8 hip op
    (pkg / "forward.py").write_text("")
    (pkg / "transform.py").write_text("")
    (pkg / "ops").mkdir()
    (pkg / "ops" / "hip_w4a8.py").write_text("")
    assert provider.check_available("gfx938") == (True, None)
    assert provider.check_available("gfx938", weight_kind="w4a8", require_hip_op=True) == (True, None)
    ok_w8_miss, reason_w8_miss = provider.check_available("gfx938", weight_kind="w8a8", require_hip_op=True)
    assert ok_w8_miss is False and "hip_w8a8" in reason_w8_miss


def test_gemm_preserves_default_dtype_and_tags_mmac_w4a8_format(monkeypatch, tmp_path):
    spec = _fake_spec(tmp_path)
    monkeypatch.setattr(provider.importlib.util, "find_spec", lambda name: spec if name == "humming" else None)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    provider._load_submodule.cache_clear()
    monkeypatch.setattr(registry, "register", lambda **kw: None)

    recorded = []

    def fake_w4a8_gemm(x, w, xs, ws, **kw):
        recorded.append(kw)
        assert "output_dtype" not in kw or kw["output_dtype"] in (torch.bfloat16, torch.float16)
        return "ok"

    fake_mod = SimpleNamespace(
        pack_mmac_w4a8=lambda w: w.clone(),
        hip_w4a8_gemm=fake_w4a8_gemm,
    )
    monkeypatch.setattr(provider, "import_module", lambda name: fake_mod if name == "humming.ops.hip_w4a8" else None)

    raw_w = torch.zeros((64, 16), dtype=torch.int32)
    raw_s = torch.ones((64, 1), dtype=torch.float32)
    pw, ps = provider.pack_weight("w4a8", raw_w, raw_s, arch="gfx938")
    x = torch.zeros((2, 128), dtype=torch.int8)
    xs = torch.ones((2, 1), dtype=torch.float32)

    # Packed via pack_weight -> omits output_dtype=None AND passes weight_format="mmac"
    assert provider.gemm("w4a8", x, pw, xs, ps, gemm_type="grouped_contiguous", arch="gfx938") == "ok"
    assert "output_dtype" not in recorded[-1]
    assert "outputs" not in recorded[-1]
    assert recorded[-1]["weight_format"] == "mmac"

    # External raw weight -> does NOT inject weight_format="mmac"
    assert provider.gemm("w4a8", x, raw_w, xs, ps, gemm_type="dense", arch="gfx938") == "ok"
    assert "weight_format" not in recorded[-1]
    provider._load_submodule.cache_clear()


def test_pack_weight_w4a16_per_channel_group_size_zero_and_validation(monkeypatch, tmp_path):
    spec = _fake_spec(tmp_path)
    monkeypatch.setattr(provider.importlib.util, "find_spec", lambda name: spec if name == "humming" else None)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    provider._load_submodule.cache_clear()

    scale_calls = []

    def fake_pack_scale(scale, *, n, k, group_size, act_dtype, experts):
        eff_gs = k if group_size == 0 else group_size
        assert k > 0 and eff_gs > 0 and k % eff_gs == 0
        scale_calls.append((tuple(scale.shape), n, k, group_size, act_dtype, experts))
        return scale.clone()

    fake_mod = SimpleNamespace(
        pack_w4a16_n32=lambda w: w.clone(),
        pack_w4a16_scale=fake_pack_scale,
    )
    monkeypatch.setattr(provider, "import_module", lambda name: fake_mod if name == "humming.ops.hip_w4a16" else None)

    # 1. Dense 2D INT32 [32, 16] => logical K=128: group_size=0 and group_size=128 both pass k=128
    w_dense = torch.zeros((32, 16), dtype=torch.int32)
    s_per_ch = torch.ones((32, 1), dtype=torch.bfloat16)
    _, ps0 = provider.pack_weight("w4a16", w_dense, s_per_ch, group_size=0, act_dtype=torch.bfloat16, arch="gfx938")
    _, ps128 = provider.pack_weight("w4a16", w_dense, s_per_ch, group_size=128, act_dtype=torch.bfloat16, arch="gfx938")
    assert scale_calls[0] == ((32, 1), 32, 128, 0, torch.bfloat16, 0)
    assert scale_calls[1] == ((32, 1), 32, 128, 128, torch.bfloat16, 0)
    assert torch.equal(ps0, ps128)

    # 2. 3D MoE weights (INT32 [4, 32, 16] and UINT8 [4, 32, 64] => logical K=128)
    w_moe_i32 = torch.zeros((4, 32, 16), dtype=torch.int32)
    s_moe_ch = torch.ones((4, 32, 1), dtype=torch.bfloat16)
    provider.pack_weight("w4a16", w_moe_i32, s_moe_ch, group_size=0, act_dtype=torch.bfloat16, experts=4, arch="gfx938")
    assert scale_calls[-1] == ((4, 32, 1), 32, 128, 0, torch.bfloat16, 4)

    # Implicit experts derivation when 3D weight omits experts (default 0)
    provider.pack_weight("w4a16", w_moe_i32, s_moe_ch, group_size=0, act_dtype=torch.bfloat16, arch="gfx938")
    assert scale_calls[-1] == ((4, 32, 1), 32, 128, 0, torch.bfloat16, 4)

    w_moe_u8 = torch.zeros((4, 32, 64), dtype=torch.uint8)
    s_moe_g64 = torch.ones((4, 32, 2), dtype=torch.bfloat16)
    provider.pack_weight("w4a16", w_moe_u8, s_moe_g64, group_size=64, act_dtype=torch.bfloat16, experts=4, arch="gfx938")
    assert scale_calls[-1] == ((4, 32, 2), 32, 128, 64, torch.bfloat16, 4)

    # 3. Mismatched scale ndim or group count raises clear ValueError
    with pytest.raises(ValueError, match="scale shape"):
        provider.pack_weight("w4a16", w_moe_i32, s_per_ch, group_size=0, act_dtype=torch.bfloat16, arch="gfx938")
    with pytest.raises(ValueError, match="scale shape"):
        provider.pack_weight("w4a16", w_dense, s_moe_ch, group_size=0, act_dtype=torch.bfloat16, arch="gfx938")
    with pytest.raises(ValueError, match="scale shape"):
        provider.pack_weight("w4a16", w_dense, torch.ones((32, 2), dtype=torch.bfloat16), group_size=0, act_dtype=torch.bfloat16, arch="gfx938")
    with pytest.raises(ValueError, match="scale shape"):
        provider.pack_weight("w4a16", w_dense, torch.ones((32, 3), dtype=torch.bfloat16), group_size=64, act_dtype=torch.bfloat16, arch="gfx938")
    provider._load_submodule.cache_clear()


def test_close_megamoe_runners_role_and_collective_filtering(monkeypatch, tmp_path):
    spec = _fake_spec(tmp_path, with_megamoe=True)
    monkeypatch.setattr(provider.importlib.util, "find_spec", lambda name: spec if name == "humming" else None)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    provider._load_submodule.cache_clear()
    provider._MEGAMOE_RUNNERS.clear()
    monkeypatch.setattr(registry, "register", lambda **kw: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    ws_by_role = {"decode": MagicMock(), "prefill": MagicMock(), "decode_b": MagicMock()}
    decode_iter = iter([ws_by_role["decode"], ws_by_role["decode_b"]])
    native = SimpleNamespace(
        HummingMegaMoEDecodeWorkspace=MagicMock(side_effect=lambda *a, **k: next(decode_iter)),
        HummingMegaMoEPrefillWorkspace=MagicMock(return_value=ws_by_role["prefill"]),
    )
    monkeypatch.setattr(provider, "import_module", lambda name: native if name == "humming.ops.hip_megamoe" else None)

    grp_a, grp_b = object(), object()
    r_dec_a = provider.build_megamoe_runner(
        group=grp_a, role="decode", num_experts=64, topk=4, hidden=128, inter=64, capacity=16, arch="gfx938"
    )
    r_pre_a = provider.build_megamoe_runner(
        group=grp_a, role="prefill", num_experts=64, topk=4, hidden=128, inter=64, capacity=64, arch="gfx938"
    )
    r_dec_b = provider.build_megamoe_runner(
        group=grp_b, role="decode", num_experts=64, topk=4, hidden=128, inter=64, capacity=16, arch="gfx938"
    )

    # Local-only role-scoped close for grp_a prefill leaves grp_a decode and grp_b untouched.
    provider.close_megamoe_runners(group=grp_a, role="prefill", collective=False)
    ws_by_role["prefill"].close.assert_called_once_with(collective=False)
    ws_by_role["decode"].close.assert_not_called()
    ws_by_role["decode_b"].close.assert_not_called()
    assert r_pre_a.plan is None and r_dec_a.plan is not None and r_dec_b.plan is not None

    # Collective close for grp_a decode leaves grp_b untouched.
    provider.close_megamoe_runners(group=grp_a, role="decode", collective=True)
    ws_by_role["decode"].close.assert_called_once_with(collective=True)
    ws_by_role["decode_b"].close.assert_not_called()

    # Invalid role raises ValueError.
    with pytest.raises(ValueError, match="role"):
        provider.close_megamoe_runners(role="invalid")

    provider.close_megamoe_runners()
    ws_by_role["decode_b"].close.assert_called_once_with(collective=True)
    provider._load_submodule.cache_clear()
