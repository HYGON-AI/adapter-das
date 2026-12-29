#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Build the DeepInfer C++ extension in an isolated HIP staging tree."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


COMMON_SOURCES = (
    "engine/block_allocator.cpp", "pybind.cpp", "copy_streams.cpp",
    "engine/pybind.cpp", "engine/pybind_sequence.cpp",
    "engine/pybind_scheduler.cpp", "engine/pybind_output.cpp", "engine/zos.cpp",
    "engine/input_metadata/block_load_plan.cpp",
    "engine/input_metadata/prepare_tensor_input_base.cpp",
    "engine/input_metadata/prepare_tensor_input_v4.cpp", "engine/prepare_sample.cpp",
    "graph_timer/pybind.cpp", "shm_broadcast.cpp",
    "cuda_utils.cpp", "graph_timer/graph_timer_cuda.cpp",
)

FORMAT_SHIM = """#pragma once
#if __has_include_next(<format>)
#include_next <format>
#else
#ifndef FMT_HEADER_ONLY
#define FMT_HEADER_ONLY 1
#endif
#include <fmt/format.h>
#include <string>
namespace std {
template <typename... Args>
using format_string = fmt::format_string<Args...>;
template <typename... Args>
inline std::string format(fmt::format_string<Args...> f, Args&&... args) {
    return fmt::vformat(fmt::string_view(f), fmt::make_format_args(args...));
}
}  // namespace std
#endif
"""

_CUDA_VERSION_ASSERT = 'static_assert(CUDA_VERSION >= 13000, "Batched copies require CUDA 13.0 or newer");'
_MEMCPY_BATCH_HEAD = "void MemcpyBatch::submit(uint64_t stream, MemcpyKind kind) {"
_MEMCPY_BATCH_TAIL = """    if (batch_stream) {
        // Rejoin the caller before returning so buffer reuse on that stream stays ordered.
        ready.record(*batch_stream);
        ready.block(c10::cuda::getDefaultCUDAStream());
    }
}"""
_HIP_MEMCPY_BATCH_BRANCH = """void MemcpyBatch::submit(uint64_t stream, MemcpyKind kind) {
#ifdef __HIP_PLATFORM_AMD__
    if (sizes_.empty()) {
        return;
    }
    auto hip_stream = reinterpret_cast<hipStream_t>(stream);
    hipMemcpyKind memcpy_kind = hipMemcpyDeviceToDevice;
    if (kind == MemcpyKind::HostToDevice) {
        memcpy_kind = hipMemcpyHostToDevice;
    } else if (kind == MemcpyKind::DeviceToHost) {
        memcpy_kind = hipMemcpyDeviceToHost;
    }
    for (size_t i = 0; i < sizes_.size(); ++i) {
        auto status = hipMemcpyAsync(
            reinterpret_cast<void *>(dsts_[i]),
            reinterpret_cast<const void *>(srcs_[i]),
            sizes_[i],
            memcpy_kind,
            hip_stream);
        TORCH_CHECK(status == hipSuccess, "hipMemcpyAsync failed at copy ", i, ": ", static_cast<int>(status));
    }
#else"""


def git(root, *arguments):
    return subprocess.check_output(
        ["git", "-c", "safe.directory=" + str(root), "-C", str(root), *arguments],
        text=True, timeout=30,
    ).strip()


def _patch_stage_for_hip(stage: Path) -> None:
    shim_dir = stage / "shim_include"
    shim_dir.mkdir(parents=True, exist_ok=True)
    (shim_dir / "format").write_text(FORMAT_SHIM, encoding="utf-8")

    cuda_utils_cpp = stage / "csrc" / "cuda_utils.cpp"
    text = cuda_utils_cpp.read_text(encoding="utf-8")
    if _CUDA_VERSION_ASSERT not in text:
        raise RuntimeError("Expected CUDA_VERSION static_assert not found in csrc/cuda_utils.cpp")
    text = text.replace(
        _CUDA_VERSION_ASSERT,
        f"#ifndef __HIP_PLATFORM_AMD__\n{_CUDA_VERSION_ASSERT}\n#endif",
        1,
    )
    head_idx = text.find(_MEMCPY_BATCH_HEAD)
    tail_idx = text.find(_MEMCPY_BATCH_TAIL, head_idx if head_idx >= 0 else 0)
    if head_idx < 0 or tail_idx < 0:
        raise RuntimeError("Expected MemcpyBatch::submit block not found in csrc/cuda_utils.cpp")
    tail_end = tail_idx + len(_MEMCPY_BATCH_TAIL)
    orig_block = text[head_idx:tail_end]
    orig_body = orig_block[len(_MEMCPY_BATCH_HEAD):-1]
    patched_block = f"{_HIP_MEMCPY_BATCH_BRANCH}{orig_body}#endif\n}}"
    text = text[:head_idx] + patched_block + text[tail_end:]
    cuda_utils_cpp.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--toolchain", required=False, type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    output = args.output.resolve()
    workdir = args.workdir.resolve()
    is_checkout = (upstream / ".git").exists()
    if is_checkout and git(upstream, "status", "--porcelain"):
        raise RuntimeError("Upstream source tree must be clean before staging")
    revision = git(upstream, "rev-parse", "HEAD") if is_checkout else None
    if output.is_relative_to(upstream) or workdir.is_relative_to(upstream):
        raise ValueError("Build and output directories must be outside upstream")
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    environment = dict(os.environ)
    if args.toolchain is not None:
        toolchain = args.toolchain.resolve()
        compiler = toolchain / "usr/bin/g++-13"
        cc_compiler = toolchain / "usr/bin/gcc-13"
        if not compiler.is_file():
            raise FileNotFoundError(compiler)
        runtime = toolchain / "usr/lib/x86_64-linux-gnu"
        environment["LD_LIBRARY_PATH"] = str(runtime) + ":" + environment.get("LD_LIBRARY_PATH", "")
        runtime_library_dirs = [str(runtime)]
        runtime_manifest = str(runtime)
    else:
        cxx_path = shutil.which(os.environ.get("CXX", "g++"))
        cc_path = shutil.which(os.environ.get("CC", "gcc"))
        if not cxx_path or not Path(cxx_path).is_file():
            raise FileNotFoundError(f"C++ compiler not found: {cxx_path!r}")
        if not cc_path or not Path(cc_path).is_file():
            raise FileNotFoundError(f"C compiler not found: {cc_path!r}")
        compiler = Path(cxx_path)
        cc_compiler = Path(cc_path)
        runtime_library_dirs = []
        runtime_manifest = None
    environment.update({"CC": str(cc_compiler), "CXX": str(compiler), "MAX_JOBS": str(args.jobs)})
    os.environ.update(environment)
    subprocess.run([str(compiler), "--version"], check=True, timeout=15)
    workdir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="hcu-csrc-", dir=workdir))
    shutil.copytree(upstream / "csrc", stage / "csrc")
    _patch_stage_for_hip(stage)

    import setuptools
    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    if not torch.version.hip or not torch._C._GLIBCXX_USE_CXX11_ABI:
        raise RuntimeError("The recipe requires DTK HIP torch with CXX11 ABI")
    previous_cwd = Path.cwd()
    try:
        os.chdir(stage)
        extension = CUDAExtension(
            name="deepinfer._C",
            sources=["csrc/" + source for source in COMMON_SOURCES],
            include_dirs=[str(stage / "shim_include"), str(stage / "csrc")],
            libraries=["rt", "pthread"],
            runtime_library_dirs=runtime_library_dirs,
            # These HIP APIs exist in DTK2610 but are absent from its hipify
            # token table. Compile-time aliases preserve their real semantics.
            define_macros=[("cudaEventRecordWithFlags", "hipEventRecordWithFlags"),
                           ("cudaEventRecordExternal", "hipEventRecordExternal"),
                           ("cudaEventRecordDefault", "hipEventRecordDefault")],
            extra_compile_args={"cxx": ["-O2", "-g1", "-std=c++20",
                                        "-Wno-deprecated-declarations",
                                        "-D_GLIBCXX_USE_CXX11_ABI=1",
                                        "-D__HIP_PLATFORM_AMD__=1"]},
        )
        setuptools.setup(
            name="deepinfer-hcu-native", version="0.1.0",
            script_args=["build_ext", "--build-lib", str(output),
                         "--build-temp", str(stage / "objects")],
            ext_modules=[extension], cmdclass={"build_ext": BuildExtension},
        )
        manifest = {"upstream_pin": revision, "torch": torch.__version__,
                    "hip": torch.version.hip, "compiler": str(compiler),
                    "runtime_library_path": runtime_manifest, "stage": str(stage),
                    "extensions": [str(p) for p in (output / "deepinfer").glob("_C*.so")]}
        (output / "hcu-build.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest), flush=True)
    finally:
        os.chdir(previous_cwd)
        if is_checkout and git(upstream, "status", "--porcelain"):
            raise RuntimeError("Upstream source tree changed during the build")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
