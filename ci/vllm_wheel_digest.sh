#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Fingerprint the exact wheel names and bytes, independent of artifact location.
set -euo pipefail
export LC_ALL=C
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "${1:?wheel directory required}"
shopt -s nullglob
wheels=(*.whl)
native=(sgl_kernel-*.whl)
adapter=(hcu_adapter-*.whl)
expected=1
if [[ -f "$root/packaging/build.sh" ]]; then
    expected=2
fi
if (( ${#wheels[@]} != expected || ${#native[@]} != 1 || ${#adapter[@]} != expected - 1 )); then
    echo "Unexpected vLLM wheel set for this checkout" >&2
    exit 1
fi
sha256sum -- "${wheels[@]}" | sha256sum | cut -d ' ' -f1
