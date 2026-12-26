#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Only C4 is built here. The plugin builds FP8 Decode at installation.
set -euo pipefail
umask 077
out=${1:-./lib}
mkdir -p "$out"
building=$(mktemp -d "$out/.build.XXXXXX")
trap 'rm -f -- "$building/glm54_c4.so"; rmdir "$building"' EXIT
src=$(python3 -c 'import importlib.util as u, pathlib; print(pathlib.Path(next(iter(u.find_spec("hcu_vllm_das").submodule_search_locations))) / "csrc")')
hipcc -O3 -std=c++17 -ffp-contract=off -fno-fast-math --offload-arch=gfx938 \
    -shared -fPIC "$src/glm54_c4.hip" -o "$building/glm54_c4.so"
mv "$building/glm54_c4.so" "$out/glm54_c4.so"
sha256sum "$out/glm54_c4.so"
