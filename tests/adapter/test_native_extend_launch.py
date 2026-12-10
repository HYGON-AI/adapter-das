# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hcu_adapter import native_extend_launch as module
from hcu_adapter import hcu_config, hcu_env, registry


def _tile_helper(q, v):
    return (q, v, _is_hip, _is_cuda)


_is_hip = False
_is_cuda = True
_fwd_kernel = object()
_get_block_sizes_for_extend_attention = _tile_helper


def _launcher(value):
    return (_get_block_sizes_for_extend_attention(128, 128), _is_hip, _is_cuda, _fwd_kernel, value)


def tensor(dtype, shape, *, cuda=True):
    return SimpleNamespace(is_cuda=cuda, dtype=dtype, shape=shape, ndim=len(shape),
                           stride=lambda dim: 1, device=SimpleNamespace(index=0))


def original(q_extend, k_extend, v_extend, o_extend, k_buffer, v_buffer,
             is_causal=True, page_size=64, custom_mask=None, sinks=None,
             score_mod=None, aux_tensors=None, sliding_window_size=-1,
             logit_cap=0.0, xai_temperature_len=-1):
    return "original"


def args(*, q_dtype=torch.bfloat16, q_shape=(17, 64, 128), cache_dtype=torch.float8_e4m3fn,
         cuda=True):
    q = tensor(q_dtype, q_shape, cuda=cuda)
    k = tensor(torch.bfloat16, (q_shape[0], 4, 128), cuda=cuda)
    return (q, k, k, q, tensor(cache_dtype, (1024, 4, 128), cuda=cuda),
            tensor(cache_dtype, (1024, 4, 128), cuda=cuda))


def test_private_launcher_changes_only_private_platform_globals():
    private = module.hip_launcher(_launcher)
    result = private("input")
    assert result[:3] == ((128, 128, True, False), True, False)
    assert _launcher("input")[:3] == ((128, 128, False, True), False, True)


def test_cpu_and_unsupported_inputs_preserve_current_original():
    cases = [
        args(cuda=False),
        args(q_dtype=torch.float16),
        args(q_shape=(17, 32, 128)),
        args(cache_dtype=torch.bfloat16),
    ]
    for values in cases:
        assert module.around_extend(original, *values) == "original"


def test_selected_contract_uses_private_hip_launcher():
    private = Mock(return_value="native")
    with patch.object(module, "_gfx938", return_value=True), patch.object(
        module, "hip_launcher", return_value=private
    ):
        assert module.around_extend(original, *args()) == "native"
    private.assert_called_once()


def test_optional_features_and_noncausal_keep_original():
    for kwargs in ({"is_causal": False}, {"sinks": object()}, {"sliding_window_size": 128},
                   {"logit_cap": 1.0}, {"page_size": 1}):
        assert module.around_extend(original, *args(), **kwargs) == "original"


def test_catalog_selection_maps_to_the_registered_switch():
    official, official_env = hcu_config._validate(
        {"version": 1, "ops": {"native_extend_launch": "official"}},
        "test.yaml",
    )
    native, native_env = hcu_config._validate(
        {"version": 1, "ops": {"native_extend_launch": "native"}},
        "test.yaml",
    )
    assert official == {"native_extend_launch": "official"}
    assert official_env["HCU_NATIVE_EXTEND_LAUNCH"] == "0"
    assert native == {"native_extend_launch": "native"}
    assert native_env["HCU_NATIVE_EXTEND_LAUNCH"] == "1"


@pytest.mark.parametrize("explicit,configured,expected,source", [
    (None, None, "0", "default"),
    (None, "1", "1", "config"),
    ("0", "1", "0", "explicit"),
    ("1", "0", "1", "explicit"),
])
def test_switch_resolution_reaches_real_installer(monkeypatch, explicit, configured,
                                                expected, source):
    hooks = pytest.importorskip("sglang.srt.plugins.hook_registry")
    monkeypatch.delenv("HCU_NATIVE_EXTEND_LAUNCH", raising=False)
    if explicit is not None:
        monkeypatch.setenv("HCU_NATIVE_EXTEND_LAUNCH", explicit)
    monkeypatch.setattr(hcu_config, "lookup", lambda key: configured)
    monkeypatch.setattr(module, "_installed", False)
    monkeypatch.setattr(hooks.HookRegistry, "_hooks", defaultdict(list))
    assert hcu_env.resolve("HCU_NATIVE_EXTEND_LAUNCH") == (expected, source)
    with patch.object(registry, "register") as record:
        module.install()
        module.install()
    if expected == "0":
        assert not hooks.HookRegistry._hooks
        assert not module._installed
        record.assert_not_called()
    else:
        assert hooks.HookRegistry._hooks[module.TARGET] == [
            (hooks.HookType.AROUND, module.around_extend, None)
        ]
        assert module._installed
        record.assert_called_once()


def test_other_architecture_preserves_forwarded_arguments():
    current = Mock(spec=original, return_value="current")
    current.__signature__ = module._signature(original)
    values = args()
    with patch.object(module, "_gfx938", return_value=False), patch.object(
        module, "hip_launcher"
    ) as private:
        assert module.around_extend(current, *values, page_size=64) == "current"
    current.assert_called_once_with(*values, page_size=64)
    private.assert_not_called()


def test_launcher_structure_drift_is_rejected():
    with pytest.raises(RuntimeError, match="structure changed"):
        module.hip_launcher(original)
