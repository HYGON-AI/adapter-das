# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Single-card CoverageModel regression for the SGLang CI lanes.

The workflow checks out HYGON-AI/coverage-model-das first. This script runs
that suite's unified entry points: start_precision.sh for each selected mode
and verify_precision.sh for the strict three-round CPU-golden comparison.

The PR lane runs reference, auto and fp8_e4m3. The nightly full regression
runs all four modes (reference, native, auto, fp8_e4m3) via L1_COVERAGE_MODES.
"""

import ctypes
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ALL_MODES = ("reference", "native", "auto", "fp8_e4m3")
DEFAULT_MODES = ("reference", "auto", "fp8_e4m3")

REQUIRED_ROOT = (
    "start_precision.sh", "verify_precision.sh", "start_hcu.sh", "env.sh",
    "engine_config.py", "verify_service.py", "verify_extended.sh",
    "check_sparse_boundary.py", "check_chunk.py", "check_hits.py",
    "za_models/coverage_lm.py", "za_models/ordered_moe.py",
    "ci/golden_bf16_fp32kept.json", "ci/golden_mixed_fp32kept.json",
    "ci/golden_mixed_fp8kv_gfx938.json",
    "ci/golden_boundary_bf16kv_prefill_fp32.json",
    "ci/golden_boundary_fp8kv_gfx938.json",
    "ci/golden_lookup_bf16kv.json", "ci/golden_lookup_fp8kv_gfx938.json",
)
REQUIRED_MODEL = (
    "config.json", "model.safetensors", "tokenizer.json", "configuration_coverage.py",
)


def select_modes(value=None):
    if value is None:
        value = os.environ.get("L1_COVERAGE_MODES", "")
    modes = tuple(value.replace(",", " ").split())
    if not modes:
        return DEFAULT_MODES
    invalid = [m for m in modes if m not in ALL_MODES]
    if invalid:
        raise ValueError(f"Unknown CoverageModel mode(s) {invalid}; expected subset of {ALL_MODES}")
    if len(set(modes)) != len(modes):
        raise ValueError(f"Duplicate CoverageModel modes: {modes}")
    return modes


def wait_ready(server, port):
    deadline = time.monotonic() + 600
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"CoverageModel exited during startup (rc={server.returncode})")
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:  # Connection refused or HTTP 503 during warmup.
            pass
        time.sleep(3)
    raise TimeoutError("CoverageModel /health did not reach HTTP 200 within 600s")


def adopt_server_workers():
    # In a Linux container PID 1 may not reap orphaned pipeline/worker processes.
    if sys.platform == "linux":
        pr_set_child_subreaper = 36
        if ctypes.CDLL(None, use_errno=True).prctl(pr_set_child_subreaper, 1, 0, 0, 0):
            print(f"WARN: cannot adopt server workers: {os.strerror(ctypes.get_errno())}")


def stop_server(server):
    try:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(server.pid, signal.SIGKILL)  # Also reap any surviving workers.
    except ProcessLookupError:
        pass
    server.wait()
    # Reap only this launcher's process group, including the shell's tee process.
    try:
        while True:
            os.waitpid(-server.pid, 0)
    except ChildProcessError:
        pass


def wait_server_log(root, existing, timeout=120):
    logs = root / "logs"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if logs.is_dir():
            created = [p for p in logs.glob("hcu-*.log") if p.name not in existing]
            if created:
                return max(created, key=lambda p: p.stat().st_mtime)
        time.sleep(0.5)
    raise TimeoutError(f"CoverageModel server log did not appear under {logs}")


def launch_command(root, mode, port):
    env = os.environ.copy()
    gpu = env.get("HIP_VISIBLE_DEVICES", "")
    if gpu not in tuple("01234567") or env.get("CUDA_VISIBLE_DEVICES") not in (None, "", gpu):
        raise ValueError("Expected a single HCU assigned by L1 with matching HIP/CUDA masks")
    if env.get("ROCR_VISIBLE_DEVICES"):
        raise ValueError("CoverageModel start_hcu.sh rejects a preset ROCR_VISIBLE_DEVICES allocation")

    # start_precision.sh -> start_hcu.sh rejects pre-set masks and re-exports
    # HIP_VISIBLE_DEVICES from its card argument.
    env.pop("HIP_VISIBLE_DEVICES")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    print(f"CoverageModel: start_precision.sh {mode} on assigned L1 card, port {port}")
    return ["bash", str(root / "start_precision.sh"), mode, gpu, str(port)], env


def run_mode(root, model, mode, work_root):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    os.environ.update(
        PORT=port, ZA_MODEL=str(model), HF_HUB_OFFLINE="1",
        NO_PROXY="127.0.0.1", no_proxy="127.0.0.1",
    )
    cmd, env = launch_command(root, mode, port)
    logs = root / "logs"
    existing = {p.name for p in logs.glob("hcu-*.log")} if logs.is_dir() else set()
    server = subprocess.Popen(cmd, cwd=root, env=env, start_new_session=True)
    try:
        wait_ready(server, port)
        log = wait_server_log(root, existing)
        out = work_root / mode
        result = subprocess.run(
            ["bash", str(root / "verify_precision.sh"), mode, port, str(log), str(out)],
            cwd=root, env=env,
        )
        if result.returncode != 0:
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-40:])
            print(f"CoverageModel: {mode} verification FAIL (rc={result.returncode}), "
                  f"server log tail:\n{tail}", file=sys.stderr)
            return result.returncode
        print(f"CoverageModel: {mode} verification PASS")
        return 0
    finally:
        stop_server(server)


def main():
    root = Path(os.environ["L1_COVERAGE_ROOT"]).resolve()
    model = Path(os.environ["ZA_MODEL"]).resolve()
    for base, names in ((root, REQUIRED_ROOT), (model, REQUIRED_MODEL)):
        for name in names:
            path = base / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing CoverageModel fixture: {path}")

    modes = select_modes()
    print(f"CoverageModel: modes={','.join(modes)}")
    with tempfile.TemporaryDirectory(prefix="coverage-model-") as work:
        adopt_server_workers()
        for index, mode in enumerate(modes, 1):
            print(f"CoverageModel: === {mode} ({index}/{len(modes)}) ===")
            rc = run_mode(root, model, mode, Path(work))
            if rc != 0:
                sys.exit(rc)
    print(f"CoverageModel: all modes PASS ({','.join(modes)})")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
