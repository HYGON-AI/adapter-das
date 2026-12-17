# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for the SGLang 1.0 Wave64 TileLang mHC seam."""

import os
import sys
import types
import unittest
from unittest import mock

import torch

import sgl_kernel
from hcu_adapter.features.glm53_determinism import sglang_tilelang_mhc
from hcu_adapter.infra import glm53_launch, registry


class _FakeEntry:
    def __init__(self, name):
        self.name = name


class _FakeTensor:
    def __init__(self, shape):
        self.shape = shape

    def squeeze(self, _dim):
        return self


def _make_stub_modules(hip_version="7.2"):
    fake_torch = types.ModuleType("torch")
    fake_torch.version = types.SimpleNamespace(hip=hip_version)
    fake_torch.empty = torch.empty
    fake_torch.bfloat16 = torch.bfloat16
    fake_torch.float32 = torch.float32
    fake_torch.empty_like = lambda t: _FakeTensor(t.shape)

    fake_mhc = types.ModuleType("sglang.kernels.ops.layernorm.mhc")
    for name in (
        "mhc_pre_big_fuse_tilelang", "mhc_pre_big_fuse_with_norm_tilelang",
        "mhc_pre_gemm_sqrsum_splitk_kernel", "mhc_pre_gemm_sqrsum_tilelang", "mhc_post_tilelang",
    ):
        setattr(fake_mhc, name, f"orig_{name}")
    fake_mhc.mhc_pre = mock.Mock(name="original_pre")
    fake_mhc.mhc_post = "orig_mhc_post"
    fake_mhc.hc_split_sinkhorn = "orig_hc_split_sinkhorn"
    fake_mhc.is_dsa_prefill_cp_interleave = lambda: False
    fake_mhc.strict_contiguous = lambda t: t
    fake_mhc.is_gfx1250_supported = lambda: False
    fake_mhc._use_deep_gemm_hc_prenorm = lambda: True
    fake_mhc._use_tilelang_mhc_pre = lambda: False
    fake_mhc._use_tilelang_mhc_post = lambda: False

    calls = []

    def cache_clear():
        calls.append("cache_clear")

    fake_mhc._mhc_pre_gemm_sqrsum_dispatch = mock.Mock(side_effect=AssertionError("single split"))
    fake_mhc._mhc_pre_gemm_sqrsum_dispatch.cache_clear = cache_clear
    return fake_torch, fake_mhc, calls


def _pre_inputs(outer_shape, hidden=4096, mult=4):
    # Meta tensors exercise the real view/stride rules without allocating a long prompt.
    width = mult * (mult + 2)
    return (
        torch.empty(*outer_shape, mult, hidden, device="meta", dtype=torch.bfloat16),
        torch.empty(width, mult * hidden, device="meta", dtype=torch.float32),
        torch.empty(3, device="meta", dtype=torch.float32),
        torch.empty(width, device="meta", dtype=torch.float32),
        1e-6, 2e-6, 3e-6, 2.0, 20,
    )


class TestSglangTilelangMhc(unittest.TestCase):
    def setUp(self):
        self.kernels = mock.Mock()
        for patch in (
            mock.patch.object(sgl_kernel, "mhc_tilelang", self.kernels, create=True),
            mock.patch.dict(registry._RECORDS, clear=True),
            mock.patch.dict(registry._BOUND, clear=True),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _run_install(self, env, entries=(), hip_version="7.2"):
        fake_torch, fake_mhc, calls = _make_stub_modules(hip_version=hip_version)
        self.original_pre = fake_mhc.mhc_pre
        self.fake_torch = fake_torch
        modules = {
            "torch": fake_torch,
            "sglang": types.ModuleType("sglang"),
            "sglang.kernels": types.ModuleType("sglang.kernels"),
            "sglang.kernels.ops": types.ModuleType("sglang.kernels.ops"),
            "sglang.kernels.ops.layernorm": types.ModuleType(
                "sglang.kernels.ops.layernorm"
            ),
            "sglang.kernels.ops.layernorm.mhc": fake_mhc,
        }
        glm53_launch._hcu_entry_point.cache_clear()
        self.addCleanup(glm53_launch._hcu_entry_point.cache_clear)
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.dict(
            sys.modules, modules
        ), mock.patch.object(
            glm53_launch.metadata,
            "entry_points",
            return_value=[_FakeEntry(n) for n in entries],
        ), mock.patch.object(glm53_launch.importlib.util, "find_spec", return_value=object()):
            sglang_tilelang_mhc.install()
        return fake_mhc, calls

    def test_disabled_when_env_zero(self):
        mhc, _ = self._run_install({"HCU_TILELANG_MHC": "0", "SGLANG_PLUGINS": "none"})
        self.assertFalse(getattr(mhc, "_hcu_wave64_installed", False))
        self.assertIs(mhc.mhc_pre, self.original_pre)
        self.assertEqual(mhc.mhc_post, "orig_mhc_post")

    def test_yields_when_sglang_plugins_selects_hcu(self):
        mhc, _ = self._run_install(
            {"SGLANG_PLUGINS": "other, hcu", "HCU_TILELANG_MHC": "1"}, entries=("hcu",)
        )
        self.assertFalse(getattr(mhc, "_hcu_wave64_installed", False))
        self.assertIs(mhc.mhc_pre, self.original_pre)
        self.assertFalse(mhc._use_tilelang_mhc_pre())
        self.assertFalse(mhc._use_tilelang_mhc_post())

    def test_yields_when_hcu_entrypoint_discovered_by_default(self):
        for plugins in (None, ""):
            env = {"HCU_TILELANG_MHC": "1"}
            if plugins is not None:
                env["SGLANG_PLUGINS"] = plugins
            mhc, _ = self._run_install(env, entries=("hcu",))
            self.assertIs(mhc.mhc_pre, self.original_pre)
            self.assertFalse(getattr(mhc, "_hcu_wave64_installed", False))

    def test_on_with_unselected_or_missing_plugin(self):
        for plugins, entries in (("  ", ("hcu",)), ("hcu", ())):
            mhc, _ = self._run_install({
                "SGLANG_PLUGINS": plugins, "SGLANG_OPT_USE_TILELANG_MHC_PRE": "on",
                "SGLANG_OPT_USE_TILELANG_MHC_POST": "ON",
            }, entries=entries)
            self.assertIsNot(mhc.mhc_pre, self.original_pre)
            self.assertNotEqual(mhc.mhc_post, "orig_mhc_post")

    def test_installs_on_hip_when_plugins_none(self):
        mhc, calls = self._run_install({"SGLANG_PLUGINS": "none"}, entries=("hcu",))
        self.assertIs(mhc.mhc_pre, self.original_pre)
        self.assertEqual(mhc.mhc_post, "orig_mhc_post")
        self.assertEqual(mhc.hc_split_sinkhorn, "orig_hc_split_sinkhorn")
        self.assertFalse(registry._RECORDS)
        mhc, calls = self._run_install(
            {"SGLANG_PLUGINS": "none", "SGLANG_OPT_USE_TILELANG_MHC_POST": "true"}, entries=("hcu",)
        )
        self.assertIs(mhc.mhc_pre, self.original_pre)
        self.assertEqual(mhc.hc_split_sinkhorn, "orig_hc_split_sinkhorn")
        self.assertTrue(mhc._use_deep_gemm_hc_prenorm())
        self.assertEqual(calls, [])
        self.assertFalse(mhc._use_tilelang_mhc_pre())
        self.assertTrue(mhc._use_tilelang_mhc_post())
        self.assertEqual(set(registry._RECORDS), {"mhc_post"})
        self.assertEqual(mhc.mhc_post_tilelang, "orig_mhc_post_tilelang")
        out = mhc.mhc_post(
            _FakeTensor((8, 4096)),
            _FakeTensor((8, 4, 4096)),
            _FakeTensor((8, 4, 1)),
            _FakeTensor((8, 4, 4)),
        )
        self.assertEqual(out.shape, (8, 4, 4096))
        self.assertEqual(self.kernels.mhc_post_tilelang.call_args.kwargs["num_h_blocks"], 4)

    def test_force_overrides_plugin_yield(self):
        mhc, _ = self._run_install(
            {"HCU_TILELANG_MHC": "force", "SGLANG_PLUGINS": "hcu"},
            entries=("hcu",),
        )
        self.assertTrue(getattr(mhc, "_hcu_wave64_installed", False))
        self.assertEqual(set(registry._RECORDS), {"mhc_pre", "mhc_post", "hc_split_sinkhorn"})

    def _install_pre(self):
        mhc, calls = self._run_install(
            {"SGLANG_PLUGINS": "none", "SGLANG_OPT_USE_TILELANG_MHC_PRE": "true"}
        )
        self.assertEqual(mhc.mhc_post, "orig_mhc_post")
        self.assertTrue(mhc._use_deep_gemm_hc_prenorm())
        self.assertEqual(calls, [])
        self.assertEqual(mhc.mhc_pre_gemm_sqrsum_splitk_kernel, "orig_mhc_pre_gemm_sqrsum_splitk_kernel")
        self.assertEqual(mhc.mhc_pre_gemm_sqrsum_tilelang, "orig_mhc_pre_gemm_sqrsum_tilelang")
        self.assertEqual(mhc.mhc_pre_big_fuse_tilelang, "orig_mhc_pre_big_fuse_tilelang")
        self.kernels.reset_mock()
        self.kernels.mhc_pre_gemm_sqrsum_splitk_kernel.return_value = (mock.Mock(), mock.Mock())
        return mhc

    def test_pre_fixed_split_across_prefill_sizes(self):
        fixed, _ = self._run_install({"HCU_TILELANG_MHC": "1"})
        self.assertTrue(fixed._use_tilelang_mhc_pre())
        self.assertTrue(fixed._use_tilelang_mhc_post())
        self.assertIsNot(fixed.mhc_pre, self.original_pre)
        self.assertTrue(callable(fixed.mhc_post))
        both, _ = self._run_install({
            "SGLANG_PLUGINS": "none", "HCU_TILELANG_MHC": "1",
            "SGLANG_OPT_USE_TILELANG_MHC_PRE": "true", "SGLANG_OPT_USE_TILELANG_MHC_POST": "true",
        })
        self.kernels.mhc_pre_gemm_sqrsum_splitk_kernel.return_value = (mock.Mock(), mock.Mock())
        both.mhc_pre(*_pre_inputs((2597,)))
        self.kernels.mhc_pre_gemm_sqrsum_splitk_kernel.assert_called_once_with(
            24, 16384, split_k=32, token_block=32, hidden_block=256
        )
        sizes = (0, 1, 8, 50, 400, 1941, 1991, 2048, 2049, 3882, 4096, 8192, 16384)
        for rows in sizes:
            batched = (2, rows // 2) if rows % 2 == 0 else (1, rows)
            for hidden, block in ((4096, 256), (7168, 128)):
                for norm in (False, True):
                    for outer in ((rows,), batched):
                        with self.subTest(outer=outer, hidden=hidden, norm=norm):
                            self._check_pre(outer, hidden, block, norm)

    def _check_pre(self, outer, hidden, block, norm):
        mhc = self._install_pre()
        args = _pre_inputs(outer, hidden)
        rows = args[0].numel() // (4 * hidden)
        weight = torch.empty(hidden, 2, device="meta")[:, 0] if norm else None
        post, comb, layer = mhc.mhc_pre(*args, norm_weight=weight, norm_eps=1e-5 if norm else None)
        self.assertEqual(post.shape, (*outer, 4, 1))
        self.assertEqual(comb.shape, (*outer, 4, 4))
        self.assertEqual(layer.shape, (*outer, hidden))
        self.assertEqual(
            (post.dtype, comb.dtype, layer.dtype), (torch.float32, torch.float32, torch.bfloat16)
        )
        self.original_pre.assert_not_called()
        mhc._mhc_pre_gemm_sqrsum_dispatch.assert_not_called()
        self.kernels.mhc_pre_gemm_sqrsum_tilelang.assert_not_called()
        factory = self.kernels.mhc_pre_gemm_sqrsum_splitk_kernel
        stage0, stage1 = factory.return_value
        stage1.assert_not_called()
        plain = self.kernels.mhc_pre_big_fuse_tilelang
        normalized = self.kernels.mhc_pre_big_fuse_with_norm_tilelang
        if not rows:
            factory.assert_not_called()
            stage0.assert_not_called()
            plain.assert_not_called()
            normalized.assert_not_called()
            return
        factory.assert_called_once_with(24, 4 * hidden, split_k=32, token_block=32, hidden_block=block)
        stage0.assert_called_once()
        x, fn, partial, sqrsum = stage0.call_args.args
        self.assertEqual(x.shape, (rows, 4 * hidden))
        self.assertIs(fn, args[1])
        self.assertEqual(partial.shape, (32, rows, 32))
        self.assertEqual(sqrsum.shape, (32, rows))
        self.assertEqual((partial.dtype, sqrsum.dtype), (torch.float32, torch.float32))
        chosen, other = (normalized, plain) if norm else (plain, normalized)
        chosen.assert_called_once()
        other.assert_not_called()
        fused = chosen.call_args.args
        for received, expected in zip(fused, (partial, sqrsum, args[2], args[3])):
            self.assertIs(received, expected)
        self.assertEqual(
            [t.shape for t in fused[4:8]],
            [(rows, 4, hidden), (rows, 4), (rows, 16), (rows, hidden)],
        )
        if norm:
            self.assertEqual(fused[8].dtype, torch.bfloat16)
            self.assertTrue(fused[8].is_contiguous())
            self.assertEqual(fused[9:], (hidden, *args[4:], 1e-5, 32, 4, 32))
        else:
            self.assertEqual(fused[8:], (hidden, *args[4:], 32, 4, 32))

    def test_pre_symmetric_layer_input_and_explicit_split(self):
        mhc = self._install_pre()
        group = object()
        mhc.get_parallel = lambda: types.SimpleNamespace(tp_group=group)
        pool = mock.MagicMock()
        mhc.use_symmetric_memory = mock.Mock(return_value=pool)
        self.fake_torch.empty = mock.Mock(wraps=torch.empty)
        pool.attach_mock(self.fake_torch.empty, "allocate")
        weight = torch.empty(4096, 2, device="meta", dtype=torch.bfloat16)[:, 0]
        for symmetric in (True, False):
            pool.reset_mock()
            mhc.is_allocation_symmetric = lambda symmetric=symmetric: symmetric
            mhc.mhc_pre(*_pre_inputs((2, 3, 647)), 1, 16, norm_weight=weight, norm_eps=1e-5)
            mhc.use_symmetric_memory.assert_called_with(group, disabled=not symmetric)
            self.assertEqual([c[0] for c in pool.mock_calls], [
                "allocate", "allocate", "__enter__", "allocate", "__exit__", "allocate", "allocate",
            ])
            self.assertEqual(pool.mock_calls[3].args, (3882, 4096))
            self.assertEqual(self.kernels.mhc_pre_gemm_sqrsum_splitk_kernel.call_args.kwargs["split_k"], 16)
            fused = self.kernels.mhc_pre_big_fuse_with_norm_tilelang.call_args.args
            self.assertTrue(fused[8].is_contiguous())
            self.assertEqual(fused[-3:], (16, 4, 32))

    def test_pre_falls_back_for_unsupported_dimensions(self):
        mhc = self._install_pre()
        for hidden, mult in ((1024, 4), (2048, 8)):
            args = _pre_inputs((3882,), hidden, mult)
            weight = torch.empty(hidden, device="meta")
            out = mhc.mhc_pre(*args, norm_weight=weight, norm_eps=1e-6)
            self.assertIs(out, self.original_pre.return_value)
            self.original_pre.assert_called_with(*args, 1, 32, norm_weight=weight, norm_eps=1e-6, eps_outside_sqrt=False)
        self.kernels.mhc_pre_gemm_sqrsum_splitk_kernel.assert_not_called()

    def test_outside_sqrt_keeps_upstream_formula(self):
        mhc = self._install_pre()
        args = _pre_inputs((8,))
        self.assertIs(mhc.mhc_pre(*args, eps_outside_sqrt=True), self.original_pre.return_value)
        self.assertTrue(self.original_pre.call_args.kwargs["eps_outside_sqrt"])

    def test_pre_input_contract(self):
        mhc = self._install_pre()
        args = _pre_inputs((2049,))
        for i in range(4):
            invalid = list(args)
            invalid[i] = args[i].to(torch.float16)
            with self.assertRaises(AssertionError):
                mhc.mhc_pre(*invalid)
        for i in (1, 2, 3):
            invalid = list(args)
            invalid[i] = args[i][:-1]
            with self.assertRaises(AssertionError):
                mhc.mhc_pre(*invalid)
        for splits, pre in ((2, 32), (1, 0), (1, -1), (1, 3), (1, 128)):
            self.assertIs(mhc.mhc_pre(*args, splits, pre), self.original_pre.return_value)
            self.original_pre.assert_called_with(*args, splits, pre, norm_weight=None, norm_eps=None, eps_outside_sqrt=False)
        with self.assertRaises(AssertionError):
            mhc.mhc_pre(*args, norm_weight=torch.empty(4096, device="meta"))
        with self.assertRaises(AssertionError):
            mhc.mhc_pre(*args, norm_weight=torch.empty(4095, device="meta"), norm_eps=1e-6)
        self.kernels.mhc_pre_gemm_sqrsum_splitk_kernel.assert_not_called()


if __name__ == "__main__":
    unittest.main()
