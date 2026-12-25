#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Build both libraries from the installed plugin (wheel or editable).
set -euo pipefail
out=${1:?provide an output directory for the shared libraries}
mkdir -p "$out"
src=$(python3 -c 'import importlib.util as u, pathlib; print(pathlib.Path(next(iter(u.find_spec("hcu_vllm_das").submodule_search_locations))) / "csrc")')
for name in glm54_c4 glm54_decode_fp8; do
    hipcc -O3 -std=c++17 -ffp-contract=off -fno-fast-math --offload-arch=gfx938 \
        -shared -fPIC "$src/$name.hip" -o "$out/$name.so"
done
sha256sum "$out/glm54_c4.so" "$out/glm54_decode_fp8.so"
