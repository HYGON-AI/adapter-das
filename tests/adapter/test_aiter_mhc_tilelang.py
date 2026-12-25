# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Check mHC dispatch and private JIT options without a GPU or installed TileLang."""

import sys
from types import FunctionType, SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from hcu_adapter.bridges import aiter_mhc_tilelang as mhc


class TestMhcCompatibility(TestCase):
    def setUp(self):
        self.addCleanup(mhc._reset_cov5_lock)
        self.addCleanup(mhc._cov5_functions.cache_clear)

    def test_target_must_match_device(self):
        target = SimpleNamespace(kind=SimpleNamespace(name="hcu"), mcpu="gfx936")
        modules = {
            "tilelang.backend.target": SimpleNamespace(determine_target=lambda *a, **kw: target),
            "tilelang.env": SimpleNamespace(env=SimpleNamespace(get_default_target=lambda: "auto")),
            "tilelang.hcu.target": SimpleNamespace(target_get_mcpu=lambda t: t.mcpu),
            "tvm.target": SimpleNamespace(Target=SimpleNamespace(current=lambda allow_none: None)),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(mhc, "_aicc_available", return_value=True),
            patch.object(mhc.hip_metadata, "current_device", return_value=0) as current,
        ):
            self.assertTrue(mhc._uses_hcu_aicc("gfx936"))
            self.assertFalse(mhc._uses_hcu_aicc("gfx938"))
            current.return_value = 1
            target.mcpu = "gfx938"
            self.assertFalse(mhc._uses_hcu_aicc("gfx936"))
            self.assertTrue(mhc._uses_hcu_aicc("gfx938"))

    def test_guards_before_cache(self):
        device = SimpleNamespace(type="cuda", index=0)
        originals = (object(), object())
        with (
            patch.object(mhc, "_architecture", return_value="gfx936") as arch,
            patch.object(mhc.hip_metadata, "runtime_identity", return_value=mhc._AFFECTED_RUNTIME) as runtime,
            patch.object(mhc, "_uses_hcu_aicc", return_value=True) as compiler,
            patch.object(mhc, "_cov5_functions") as build,
        ):
            self.assertIs(mhc.native_mhc_functions(device, *originals), build.return_value)
            compiler.assert_called_once_with("gfx936")
            compiler.return_value = False
            self.assertEqual(mhc.native_mhc_functions(device, *originals), originals)
            compiler.return_value = True
            runtime.return_value = ("other", 0)
            self.assertEqual(mhc.native_mhc_functions(device, *originals), originals)
            runtime.return_value = mhc._AFFECTED_RUNTIME
            arch.return_value = "gfx942"
            self.assertEqual(mhc.native_mhc_functions(device, *originals), originals)
            build.assert_called_once()

    def test_private_jits_separate_architectures(self):
        keys = SimpleNamespace(TIR_DISABLE_VECTORIZE="disable", TL_DEVICE_COMPILE_FLAGS="flags")
        tl = SimpleNamespace(PassConfigKey=keys, jit=lambda func, **kw: kw["pass_configs"])
        hcu = SimpleNamespace(get_hcu_device_compile_flags=lambda cfg: list(cfg.get("flags") or []))
        jit = SimpleNamespace(
            func=SimpleNamespace(orig_func=None), out_idx=None, target="auto", target_host=None,
            execution_backend="auto", verbose=False, debug_root_path=None,
            pass_configs={"flags": ["-O3"]}, compile_flags=["-mcode-object-version=6"],
        )
        post_names = ("_mhc_post_fwd", "_mhc_post_fwd_split_h", "_mhc_post_fwd_wo_shmem")
        code = (lambda: None).__code__
        pre = FunctionType(code, {
            "mhc_pre_gemm_sqrsum_splitk_kernel": None,
            "_mhc_pre_norm_fn_fwd_mul": jit,
            "_mhc_pre_big_fuse": jit,
        })
        post = FunctionType(code, dict.fromkeys(post_names, jit))
        with (
            patch.dict(sys.modules, {"tilelang": tl, "tilelang.contrib.hcu": hcu}),
            patch.object(mhc, "_cov5_splitk", return_value=None),
            self.assertLogs("hcu.adapter", level="INFO") as logs,
        ):
            base = {"flags": ["-O3", "-mcode-object-version=5"]}
            for arch in ("gfx936", "gfx938"):
                rebuilt_pre, rebuilt_post = mhc._cov5_functions(1, arch, pre, post)
                expected = {**base, "disable": True} if arch == "gfx936" else base
                self.assertEqual(rebuilt_pre.__globals__["_mhc_pre_norm_fn_fwd_mul"], base)
                self.assertEqual(rebuilt_pre.__globals__["_mhc_pre_big_fuse"], expected)
                for name in post_names:
                    self.assertEqual(rebuilt_post.__globals__[name], expected)
        self.assertEqual([r.levelname for r in logs.records], ["INFO", "INFO"])
        self.assertEqual(jit.pass_configs, {"flags": ["-O3"]})
        self.assertEqual(jit.compile_flags, ["-mcode-object-version=6"])
