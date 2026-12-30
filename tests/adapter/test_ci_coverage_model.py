# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the L1 service lifecycle without importing SGLang or allocating a GPU."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_coverage_pr_lane():
    workflow = yaml.safe_load((ROOT / ".github/workflows/pr-hcu-test.yml").read_text())
    steps = workflow["jobs"]["l1"]["steps"]
    fetch_index = next(
        i for i, s in enumerate(steps)
        if "coverage-model-das" in s.get("run", "") and "check_checkout.py" in s.get("run", "")
    )
    fetch = steps[fetch_index]
    assert "COVERAGE_MODEL_REPO_URL" in fetch["env"]
    gate_index = next(i for i, s in enumerate(steps) if "bash ci/l1_gpu_gate.sh" in s.get("run", ""))
    assert fetch_index < gate_index
    gate = steps[gate_index]
    assert {"L1_COVERAGE_ROOT", "ZA_MODEL", "L1_COVERAGE_MODES"} <= gate["env"].keys()
    assert gate["env"]["L1_COVERAGE_MODES"].split() == ["reference", "auto", "fp8_e4m3"]
    assert "/public/opendas/DL_DATA/coverage-model/hf" in gate["env"]["ZA_MODEL"]
    script = (ROOT / "ci/l1_gpu_gate.sh").read_text()
    assert script.index("run_seg coverage_model ") < script.index("# Family-representative cases")


def test_coverage_nightly_runs_all_four_modes():
    workflow = yaml.safe_load((ROOT / ".github/workflows/hcu-nightly-test.yml").read_text())
    steps = workflow["jobs"]["l15"]["steps"]
    fetch_index = next(
        i for i, s in enumerate(steps)
        if "coverage-model-das" in s.get("run", "") and "check_checkout.py" in s.get("run", "")
    )
    gate_index = next(i for i, s in enumerate(steps) if "bash ci/l1_gpu_gate.sh" in s.get("run", ""))
    assert fetch_index < gate_index
    assert "check_checkout.py" in steps[fetch_index]["run"]
    gate = steps[gate_index]
    assert {"L1_COVERAGE_ROOT", "ZA_MODEL", "L1_COVERAGE_MODES"} <= gate["env"].keys()
    assert gate["env"]["L1_COVERAGE_MODES"].split() == [
        "reference", "native", "auto", "fp8_e4m3",
    ]
    summary = next(step for step in steps if step.get("id") == "summary")
    assert "coverage_model" in summary["run"]


def test_mode_selection(monkeypatch):
    from ci import coverage_model_smoke as smoke

    monkeypatch.delenv("L1_COVERAGE_MODES", raising=False)
    assert smoke.select_modes() == ("reference", "auto", "fp8_e4m3")
    assert smoke.select_modes("reference,native auto fp8_e4m3") == (
        "reference", "native", "auto", "fp8_e4m3")
    with pytest.raises(ValueError, match="Unknown CoverageModel mode"):
        smoke.select_modes("reference bf16")
    with pytest.raises(ValueError, match="Duplicate"):
        smoke.select_modes("auto auto")


def test_launcher_uses_l1_gpu(tmp_path, monkeypatch):
    from ci import coverage_model_smoke as smoke

    gpu = "0"  # The L1 runner exposes one device at logical index 0.
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", gpu)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    cmd, env = smoke.launch_command(tmp_path, "reference", "30000")
    assert cmd == ["bash", str(tmp_path / "start_precision.sh"), "reference", gpu, "30000"]
    for mask in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        assert mask not in env
        assert os.environ[mask] == gpu

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(ValueError, match="matching HIP/CUDA masks"):
        smoke.launch_command(tmp_path, "reference", "30000")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", gpu)
    with pytest.raises(ValueError, match="ROCR_VISIBLE_DEVICES"):
        smoke.launch_command(tmp_path, "reference", "30000")


def test_missing_coverage_fixture_is_fatal(tmp_path):
    env = dict(os.environ, L1_COVERAGE_ROOT=str(tmp_path), ZA_MODEL=str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-I", "-S", ROOT / "ci/coverage_model_smoke.py"],
        env=env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode != 0
    assert "Missing CoverageModel fixture" in result.stderr


@pytest.mark.parametrize("verify_rc", [0, 1])
def test_coverage_lifecycle(tmp_path, verify_rc):
    from ci import coverage_model_smoke as smoke

    repo = tmp_path / "repo"
    model = tmp_path / "model"
    for name in smoke.REQUIRED_ROOT:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for name in smoke.REQUIRED_MODEL:
        path = model / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (repo / "fake_server.py").write_text("""
from http.server import HTTPServer, BaseHTTPRequestHandler
import os, subprocess, sys
from pathlib import Path
root = Path(os.environ['ZA_ROOT'])
port = os.environ['PORT']
Path(sys.argv[1]).write_text(f"server_args={{'port': {port}}}\\n")
(root / 'pid').write_text(str(os.getpid()))
worker = subprocess.Popen(['sleep', '30'])
(root / 'worker').write_text(str(worker.pid))
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == '/health' else 404)
        self.end_headers()
    def log_message(self, *args):
        pass
HTTPServer(('127.0.0.1', int(port)), Handler).serve_forever()
""")
    start = repo / "start_precision.sh"
    start.write_text(f"""#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")"
[[ "$1" == reference && "$2" == 0 && "$3" =~ ^[0-9]+$ ]]
[[ -z "${{HIP_VISIBLE_DEVICES:-}}" && -z "${{CUDA_VISIBLE_DEVICES:-}}" && -z "${{ROCR_VISIBLE_DEVICES:-}}" ]]
[[ "$ZA_MODEL" == "{model}" ]]
mkdir -p logs
export PORT="$3" ZA_ROOT="$PWD"
exec {sys.executable} -S fake_server.py "logs/hcu-$2-$$.log"
""")
    start.chmod(0o755)
    verify = repo / "verify_precision.sh"
    verify.write_text(f"""#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")"
[[ "$1" == reference && "$2" =~ ^[0-9]+$ ]]
log="$3"; out="$4"
[[ -r "$log" && ! -e "$out" ]]
grep -qx "server_args={{'port': $2}}" "$log"
[[ "$ZA_MODEL" == "{model}" ]]
mkdir -p "$out"
echo "verify checked"
exit {verify_rc}
""")
    verify.chmod(0o755)
    env = dict(os.environ, HIP_VISIBLE_DEVICES="0", CUDA_VISIBLE_DEVICES="0",
               L1_COVERAGE_ROOT=str(repo), ZA_MODEL=str(model),
               L1_COVERAGE_MODES="reference")
    env.pop("ROCR_VISIBLE_DEVICES", None)
    result = subprocess.run(
        [sys.executable, "-I", "-S", ROOT / "ci/coverage_model_smoke.py"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert "verify checked" in result.stdout, result.stderr
    assert result.returncode == verify_rc
    for name in ("pid", "worker"):
        with pytest.raises(ProcessLookupError):
            os.kill(int((repo / name).read_text()), 0)
