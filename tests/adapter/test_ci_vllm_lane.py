# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real per-file pytest hook without requiring a GPU."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools import cpu_contracts, vllm_lane


def test_device_inventory():
    doc = cpu_contracts.load()
    files = vllm_lane.device_files(doc)
    assert "tests/kernels/test_vllm_boltops_gemm.py" in files
    assert "tests/kernels/test_vllm_paged_mqa_mask.py" in files
    assert "tests/kernels/test_vllm_prefill_mqa_lightop.py" in files
    assert not set(files).intersection(doc["cpu"])
    assert vllm_lane.device_files({"gpu": {
        "tests/kernels/test_vllm_new.py": "needs HIP",
        "tests/kernels/test_other.py": "shared GPU",
        "tests/adapter/test_vllm_example.py": "host",
    }}) == ["tests/kernels/test_vllm_new.py"]


@pytest.mark.parametrize("body,counts,rc", [
    ("def test_a(): pass", (1, 0), 0),
    ("def test_a(): pytest.skip()", (0, 1), 0),
    ("def test_a(): pytest.xfail()", (0, 1), 0),
    ("@pytest.mark.xfail\ndef test_a(): pass", (0, 1), 0),
    ("def test_a(): pass\ndef test_b(): pytest.skip()", (1, 1), 0),
    ("", (0, 0), 5),
    ("def test_a(): assert False", (0, 1), 1),
])
def test_execution_counts(tmp_path, body, counts, rc):
    path = tmp_path / "test_probe.py"
    path.write_text("import pytest\n" + body + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tools.vllm_lane", "-q", str(path)],
        cwd=Path(__file__).resolve().parents[2],
        env=dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="",
                 HCU_ADAPTER_HOST="none"),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == rc, result.stdout + result.stderr
    assert "VLLM-RESULT passed=%d incomplete=%d" % counts in result.stdout
