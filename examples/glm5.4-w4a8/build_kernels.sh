#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Build both libraries from the installed plugin (wheel or editable).
set -euo pipefail
umask 077
out=${1:-./lib}
mkdir -p "$out"
building=$(mktemp -d "$out/.build.XXXXXX")
trap 'rm -f -- "$building/glm54_c4.so" "$building/glm54_decode_fp8.so"; rmdir "$building"' EXIT
src=$(python3 -c 'import importlib.util as u, pathlib; print(pathlib.Path(next(iter(u.find_spec("hcu_vllm_das").submodule_search_locations))) / "csrc")')
for name in glm54_c4 glm54_decode_fp8; do
    hipcc -O3 -std=c++17 -ffp-contract=off -fno-fast-math --offload-arch=gfx938 \
        -shared -fPIC "$src/$name.hip" -o "$building/$name.so"
    mv "$building/$name.so" "$out/$name.so"
done
sha256sum "$out/glm54_c4.so" "$out/glm54_decode_fp8.so"
