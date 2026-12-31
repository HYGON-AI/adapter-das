# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Test modules that need an optional package must skip, not fail, without it.

Several test modules import a package that only some hosts have: the gfx946
MXFP4 probes import triton at module top for their @triton.jit bodies, and the
MiniMax CP pool tests drive the real sglang hybrid backend. On a host without
the package (the Windows baseline box, the CPU job) those files used to show up
as collection or setup errors in the full run instead of skips. They now guard
the import with pytest.importorskip; this test pins that by collecting them in
a child interpreter whose import system refuses the package.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Loaded with -p before any conftest, so every later import of the package named
# in HCU_TEST_BLOCK_IMPORT raises ModuleNotFoundError the way a host without it does.
BLOCKER = '''\
import os
import sys

_PACKAGE = os.environ["HCU_TEST_BLOCK_IMPORT"]


class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == _PACKAGE or fullname.startswith(_PACKAGE + "."):
            raise ModuleNotFoundError(f"No module named {fullname!r} (blocked for the test)")
        return None


sys.meta_path.insert(0, Blocker())
'''

# (blocked package, modules to collect, the importorskip module each one names)
CASES = [
    pytest.param(
        "triton",
        ("tests/kernels/test_dsv41_1214_wmxfp4amxfp8_gfx946.py",
         "tests/kernels/test_dsv41_mxfp4_gfx946_probe.py"),
        "triton",
        id="triton",
    ),
    pytest.param(
        "sglang",
        ("tests/adapter/test_minimax_cp_pools.py",),
        "sglang.srt.layers.attention.minimax_sparse.hybrid_backend",
        id="sglang",
    ),
]


@pytest.mark.parametrize("package, modules, guarded", CASES)
def test_modules_skip_at_import_without_the_package(tmp_path, package, modules, guarded):
    # The modules import torch ahead of their guard.
    pytest.importorskip("torch")
    (tmp_path / "block_imports.py").write_text(BLOCKER, encoding="utf-8")
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(p for p in (str(tmp_path), os.environ.get("PYTHONPATH")) if p),
        HCU_TEST_BLOCK_IMPORT=package,
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "block_imports", "-p", "no:cacheprovider",
         "--collect-only", "-q", "-rs", *modules],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=300,
    )
    output = result.stdout + result.stderr
    # pytest exits 5 ("no tests collected") when every module skips at import;
    # a module that fails to import turns that into 2 ("errors during collection").
    assert result.returncode == 5, output
    assert "errors during collection" not in output
    skipped = [line for line in result.stdout.splitlines() if line.startswith("SKIPPED")]
    assert len(skipped) == len(modules), output
    for module in modules:
        assert any(Path(module).name in line and f"could not import '{guarded}'" in line
                   for line in skipped), output
