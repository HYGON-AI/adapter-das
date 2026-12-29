# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for the SGLang 1.0 fused MoE config import chain."""

import importlib
import sys
from contextlib import contextmanager
from types import ModuleType
from unittest.mock import Mock, patch

import pytest

from hcu_adapter.infra import moe_config_guard

_ARGS = ((161, 768, 5120), (161, 5120, 384), 8, "fp8_w8a8", 512)
_DEFAULT = {
    "BLOCK_SIZE_M": 128,
    "BLOCK_SIZE_N": 256,
    "BLOCK_SIZE_K": 128,
    "num_stages": 4,
}
_NAME = "sglang.srt.layers.moe.moe_runner.triton_utils"
_BINDING = "from .fused_moe_triton_config import try_get_optimal_moe_config\n"


@contextmanager
def chain(root, original):
    # Installing imports triton_utils, which loads fused_moe before re-exporting
    # the same function. Both imports capture the original function by value.
    package = root.joinpath(*_NAME.split("."))
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from . import fused_moe\n" + _BINDING)
    (package / "fused_moe.py").write_text(_BINDING)
    config = ModuleType(_NAME + ".fused_moe_triton_config")
    legacy = ModuleType("sglang.srt.layers.moe.fused_moe_triton")
    config.try_get_optimal_moe_config = legacy.try_get_optimal_moe_config = original
    # A package already in sys.modules is asked by its own __path__; sys.path is
    # not consulted. Where sglang is installed the tree under root lost to it, so
    # every package above triton_utils is stood in for, each searching under root.
    parts = _NAME.split(".")
    stand_ins = {}
    for depth in range(1, len(parts)):
        name = ".".join(parts[:depth])
        stand_ins[name] = ModuleType(name)
        stand_ins[name].__path__ = [str(root.joinpath(*parts[:depth]))]
    with patch.dict(
        sys.modules, {**stand_ins, config.__name__: config, legacy.__name__: legacy}
    ):
        yield config, legacy


@pytest.fixture
def lookup(tmp_path):
    original = Mock(_hcu_smem_guard=False)
    with chain(tmp_path, original) as (config, legacy):
        moe_config_guard.install()
        utils = sys.modules[_NAME]
        guarded = utils.fused_moe.try_get_optimal_moe_config
        assert guarded is utils.try_get_optimal_moe_config
        assert guarded is legacy.try_get_optimal_moe_config
        moe_config_guard.install()
        assert guarded is config.try_get_optimal_moe_config
        yield guarded, original


def test_an_sglang_in_sys_modules_is_not_taken_for_the_tree(tmp_path, monkeypatch):
    # The regression of 2026-12-18 (release image 1.0.0): the tree was put first on
    # sys.path alone, and the installed sglang, already imported, was asked for
    # triton_utils instead -- its fused_moe wants names the stand-in does not carry.
    site = tmp_path / "site"
    installed = site.joinpath(*_NAME.split("."))
    installed.mkdir(parents=True)
    (site / "sglang" / "__init__.py").write_text("")
    (installed / "__init__.py").write_text(
        "raise ImportError('the sglang ahead of the tree was imported')\n"
    )
    monkeypatch.syspath_prepend(str(site))
    original = Mock(_hcu_smem_guard=False)
    with patch.dict(sys.modules):
        importlib.import_module("sglang")
        with chain(tmp_path / "tree", original) as (config, legacy):
            moe_config_guard.install()
            guarded = sys.modules[_NAME].try_get_optimal_moe_config
            assert guarded is config.try_get_optimal_moe_config
            assert guarded is legacy.try_get_optimal_moe_config
            assert guarded is not original


def _tile_bytes(config, element_bytes=1):
    return (
        (config["BLOCK_SIZE_M"] + config["BLOCK_SIZE_N"])
        * config["BLOCK_SIZE_K"]
        * config["num_stages"]
        * element_bytes
    )


def test_glm47_untuned_fp8(lookup):
    fused_lookup, original = lookup
    original.return_value = _DEFAULT, (None, None)
    config, rest = fused_lookup(*_ARGS, block_shape=None, return_down_config=True)
    original.assert_called_once_with(*_ARGS, block_shape=None, return_down_config=True)
    assert rest == (None, None)
    assert _tile_bytes(config) <= 65536
    assert _DEFAULT["BLOCK_SIZE_M"] == 128


@pytest.mark.parametrize(
    "dtype, element_bytes", [("fp8_w8a8", 1), ("int8_w8a8", 1), (None, 2)]
)
@pytest.mark.parametrize("block_shape", [[128, 128], [320, 128], [96, 80]])
def test_block_scale_alignment(lookup, dtype, element_bytes, block_shape):
    fused_lookup, original = lookup
    original.return_value = {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "num_stages": 3,
    }
    config = fused_lookup(*_ARGS[:3], dtype, 512, False, block_shape)
    for block, size in zip(
        block_shape, (config["BLOCK_SIZE_N"], config["BLOCK_SIZE_K"])
    ):
        assert size in (16, 32, 64)
        assert block % size == 0
    assert _tile_bytes(config, element_bytes) <= 24 * 1024


@pytest.mark.parametrize("block_shape", [[24, 128], [128, 40]])
def test_no_legal_block_tile(lookup, block_shape):
    fused_lookup, original = lookup
    original.return_value = _DEFAULT
    with pytest.raises(ValueError, match="divisible by 16"):
        fused_lookup(*_ARGS, block_shape=block_shape)


@pytest.mark.parametrize("bk, stages", [(128, 2), (64, 4)])
def test_tuned_fp8_tile_fits_without_clamping(lookup, bk, stages):
    fused_lookup, original = lookup
    tuned = {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": bk,
        "num_stages": stages,
    }
    assert _tile_bytes(tuned) == 48 * 1024
    before = tuned.copy()
    original.return_value = tuned
    assert (
        fused_lookup(*_ARGS[:3], dtype="fp8_w8a8", M=512, block_shape=[128, 128])
        is tuned
    )
    assert tuned == before


def test_both_projections_preserved_at_budget(lookup):
    fused_lookup, original = lookup
    up = dict(_DEFAULT, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64)
    down = dict(up, BLOCK_SIZE_M=64)
    assert _tile_bytes(up) == 64 * 1024
    original.return_value = up, (down, 128)
    assert (
        fused_lookup(*_ARGS, block_shape=[128, 128], return_down_config=True)
        is original.return_value
    )


@pytest.mark.parametrize("clamp_up", [True, False])
def test_shared_sort_when_only_one_projection_exceeds_budget(lookup, clamp_up):
    fused_lookup, original = lookup
    small = {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 32,
        "BLOCK_SIZE_K": 64,
        "num_stages": 2,
    }
    up, down = (_DEFAULT, small) if clamp_up else (small, _DEFAULT)
    original.return_value = up, (down, 128)
    config, (down_config, max_m) = fused_lookup(*_ARGS, return_down_config=True)
    assert config["BLOCK_SIZE_M"] == down_config["BLOCK_SIZE_M"]
    assert max_m == 128
    assert _tile_bytes(config) <= 65536
    assert _tile_bytes(down_config) <= 65536
    assert small["BLOCK_SIZE_M"] == 128
