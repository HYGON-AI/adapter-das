#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build only the gfx938 online graph transport. Run from the patched checkout.
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
out=$(cd "$base/../../hcu_adapter/features/glm54" && pwd)
test -f "$out/online_graph.py"
cd "$out"
temp=$(mktemp -d "$out/.online.XXXXXXXX")
trap 'rm -f -- "$temp"/ep{4,8,12,16}.so; rmdir "$temp"' EXIT
for m in 4 8 12 16; do
    aicc -DGLM54_EP_ROWS="$m" -std=c++17 -O3 -fno-fast-math -ffp-contract=off \
        -mcode-object-version=5 --offload-arch=gfx938 -fPIC -shared \
        ep_ipc.hip -o "$temp/ep$m.so"
done
for m in 4 8 12 16; do
    mv "$temp/ep$m.so" "$out/ep$m.so"
    sha256sum "$out/ep$m.so"
done
