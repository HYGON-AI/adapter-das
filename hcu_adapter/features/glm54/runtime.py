# SPDX-License-Identifier: Apache-2.0
"""Shared, device-independent checks for GLM-5.4 launchers."""
import os
from pathlib import Path
import stat


def decode_library() -> Path:
    """Only require the companion plugin for optimized Decode."""
    hint = (
        "GLM54 fast Decode requires hcu-vllm-das-plugin with Decode ABI 1. "
        "Upgrade the plugin first using a gfx938 wheel, or run "
        "HCU_REQUIRE_GLM54_GFX938=1 python3 -m pip install --no-deps "
        "--no-build-isolation -e ./adapter_extension in vllm-plugin-das."
    )
    try:
        from hcu_vllm_das.parallel import glm54_decode
    except ImportError as exc:
        raise RuntimeError(hint) from exc
    if (getattr(glm54_decode, "DECODE_ABI", None) != 1
            or not callable(getattr(glm54_decode, "library_path", None))):
        raise RuntimeError(hint)
    return glm54_decode.library_path()


def ipc_directory(*, producer=False):
    """Let vLLM select and protect its default. Keep custom paths private."""
    directory = os.environ.get("GLM54_IPC_DIR")
    if not directory:
        return None
    path = Path(directory)
    if not path.is_absolute():
        raise ValueError("GLM54_IPC_DIR must be an absolute path")
    if producer:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError(f"GLM54_IPC_DIR must be a private, user-owned 0700 directory: {path}")
    return str(path)


def ipc_config():
    directory = ipc_directory()
    if directory is None:
        return {"fallback": False}
    return {"fallback": False, "socket_dir": directory}
