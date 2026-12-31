# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The gfx946 MXFP4 probes must skip, not fail collection, on a host without triton.

Both probes import triton at module top for their @triton.jit bodies. On a host
that has torch but no triton (the Windows baseline box) that import used to
raise during collection, so the files showed up as collection errors in the
full local run instead of skips. They now guard the import with
pytest.importorskip; this test pins that by collecting them in a child
interpreter whose import system refuses triton.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROBES = (
    "tests/kernels/test_dsv41_1214_wmxfp4amxfp8_gfx946.py",
    "tests/kernels/test_dsv41_mxfp4_gfx946_probe.py",
)

# Loaded with -p before any conftest, so every later ``import triton`` raises
# ModuleNotFoundError the way a torch-only host does.
BLOCK_TRITON = '''\
import sys


class NoTriton:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "triton" or fullname.startswith("triton."):
            raise ModuleNotFoundError(f"No module named {fullname!r} (blocked for the test)")
        return None


sys.meta_path.insert(0, NoTriton())
'''


def test_probes_skip_at_import_without_triton(tmp_path):
    # The probes import torch ahead of their triton guard.
    pytest.importorskip("torch")
    (tmp_path / "block_triton.py").write_text(BLOCK_TRITON, encoding="utf-8")
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(p for p in (str(tmp_path), os.environ.get("PYTHONPATH")) if p),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "block_triton", "-p", "no:cacheprovider",
         "--collect-only", "-q", "-rs", *PROBES],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=300,
    )
    output = result.stdout + result.stderr
    # pytest exits 5 ("no tests collected") when both modules skip at import;
    # a module that fails to import turns that into 2 ("errors during collection").
    assert result.returncode == 5, output
    assert "errors during collection" not in output
    skipped = [line for line in result.stdout.splitlines() if line.startswith("SKIPPED")]
    assert len(skipped) == len(PROBES), output
    for probe in PROBES:
        assert any(Path(probe).name in line and "could not import 'triton'" in line
                   for line in skipped), output
