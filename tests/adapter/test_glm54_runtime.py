# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check launcher contracts without importing vLLM, torch or a device runtime."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hcu_adapter.features.glm54 import runtime

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "glm5.4-w4a8"


@pytest.mark.parametrize("abi", [None, 0, 1, 2])
def test_plugin_compatibility(monkeypatch, abi):
    plugin = SimpleNamespace()
    if abi is not None:
        plugin.DECODE_ABI = abi
        plugin.library_path = lambda: Path("installed.so")
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.parallel", SimpleNamespace(glm54_decode=plugin))
    if abi == 1:
        assert runtime.decode_library() == Path("installed.so")
        del plugin.library_path
    with pytest.raises(RuntimeError, match="Upgrade the plugin first"):
        runtime.decode_library()


def test_private_override(tmp_path, monkeypatch):
    monkeypatch.delenv("GLM54_IPC_DIR", raising=False)
    assert runtime.ipc_directory(producer=True) is None
    assert runtime.ipc_config() == {"fallback": False}
    monkeypatch.setenv("GLM54_IPC_DIR", "relative")
    with pytest.raises(ValueError, match="absolute"):
        runtime.ipc_config()
    path = tmp_path / 'my "IPC"'
    monkeypatch.setenv("GLM54_IPC_DIR", str(path))
    with pytest.raises(FileNotFoundError):
        runtime.ipc_config()
    assert runtime.ipc_directory(producer=True) == str(path)
    assert runtime.ipc_config() == {"fallback": False, "socket_dir": str(path)}
    path.chmod(0o755)
    with pytest.raises(ValueError, match="0700"):
        runtime.ipc_config()
    path.chmod(0o700)
    link = tmp_path / "link"
    link.symlink_to(path)
    monkeypatch.setenv("GLM54_IPC_DIR", str(link))
    with pytest.raises(ValueError, match="0700"):
        runtime.ipc_config()


@pytest.mark.parametrize("custom", [False, True])
def test_preload_and_serve_arguments(tmp_path, custom):
    # Intercept only the two launch commands. Run the actual config helpers.
    env = dict(PATH=os.environ["PATH"], PYTHONPATH=str(ROOT), MODEL="/model")
    if custom:
        env.update(GLM54_IPC_DIR=str(tmp_path / 'my "IPC"'), TRITON_CACHE_DIR="/my-cache")
    script = """
        curl() { [[ "$1" == -fsS ]]; }
        exec() {
            printf '%s\\n' "${TRITON_CACHE_DIR-unset}" "$@"
            exit 0
        }
        entry=$1
        shift
        source "$entry" "$@"
    """

    def launch(name, *args):
        result = subprocess.run(["bash", "-c", script, "bash", str(EXAMPLE / name), *args],
                                env=env, text=True, capture_output=True, check=True)
        cache, *argv = result.stdout.splitlines()
        assert cache == env.get("TRITON_CACHE_DIR", "unset")
        return argv

    producer = launch("preload.sh")
    flag = "--weight-cache-socket-dir"
    assert (flag in producer) == custom
    expected = {"fallback": False}
    if custom:
        expected["socket_dir"] = env["GLM54_IPC_DIR"]
        assert producer[producer.index(flag) + 1] == expected["socket_dir"]
    consumer = launch("serve.sh")
    assert json.loads(consumer[consumer.index("--model-loader-extra-config") + 1]) == expected
    cp = launch("serve_pcp.sh")
    assert cp[cp.index("--load-format") + 1] == "glm54_ipc"
    assert json.loads(cp[cp.index("--model-loader-extra-config") + 1]) == expected
