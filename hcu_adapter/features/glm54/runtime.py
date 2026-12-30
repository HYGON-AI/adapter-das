# SPDX-License-Identifier: Apache-2.0
"""Shared, device-independent checks for GLM-5.4 launchers."""
from functools import cache
import os
from pathlib import Path
import stat


def decode_library() -> Path:
    """Only require the companion plugin for optimized Decode."""
    hint = (
        "GLM54 fast Decode requires hcu-vllm-das-plugin with Decode ABI 1. "
        "Upgrade the plugin first using a gfx938 wheel, or run "
        "python3 -m pip install --no-deps "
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


@cache
def load_kernel(name):
    """Older Decode ABI 1 wheels lack the optional gfx938 kernel loader."""
    try:
        from hcu_vllm_das.parallel.glm54_decode import load_kernel as load
    except ImportError as exc:
        raise RuntimeError(
            f"GLM54 {name} requires load_kernel. Upgrade hcu-vllm-das-plugin "
            "to a gfx938 wheel with the GLM54 kernels from PR #850."
        ) from exc
    return load(name)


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


def graph_libraries(max_seqs):
    """Resolve the entire reachable set before binding any weights."""
    from hcu_vllm_das.parallel.glm54_placement import digest, load

    from .preload import static_layout

    expected = load(Path(__file__).with_name("pcp_c4_08.json"))
    if digest(static_layout()) != digest(expected):
        raise ValueError("GLM54 online Graph requires the exact 08 layout (33 slots/rank). "
                         "Check GLM54_STATIC_MAP and the matching preload.")
    if max_seqs <= 16:
        return {}

    from hcu_vllm_das.parallel import glm54_decode

    if (getattr(glm54_decode, "IPC_ABI", None) != 1
            or not callable(getattr(glm54_decode, "load_ipc_library", None))):
        raise RuntimeError(
            f"Upgrade hcu-vllm-das-plugin at {glm54_decode.__file__} to a gfx938 wheel "
            "with GLM54 IPC ABI 1 before enabling online Graph above 16 sequences."
        )
    libs = {w: glm54_decode.load_ipc_library(w) for w, minimum in
            ((4, 17), (8, 33), (12, 65), (16, 97)) if max_seqs >= minimum}
    try:
        from deepgemm import mega
    except ImportError as exc:
        raise RuntimeError("Online Graph requires DeepGEMM with HIP IPC support") from exc
    for name in ("allocate_hip_ipc_buffer", "open_hip_ipc_handles",
                 "close_hip_ipc_handles", "free_hip_ipc_buffer"):
        if not callable(getattr(getattr(mega, "_C", None), name, None)):
            raise RuntimeError(f"Online Graph requires DeepGEMM with mega._C.{name}")
    return libs
