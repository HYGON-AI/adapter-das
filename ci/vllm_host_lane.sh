#!/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# vLLM host lane -- the vLLM-side adapter suite. Every file runs in its own
# fresh interpreter. Host tests run with the vLLM bridges installed
# (HCU_ADAPTER_HOST=vllm): the suites' isolated fixtures demand a CUDA-clean
# process, so one pytest per file is the contracted lane form (see the
# docstring in tests/adapter/conftest.py, which scopes these files out of
# every other host's session). Native Core checks explicitly disable both
# Adapter activation and platform plugins before Python starts.
#
# Usage:  bash ci/vllm_host_lane.sh [GPU_ID]     # omitted -> device 0
# Shards share a fresh HCU_L1_SHARD_DIR and HCU_L1_SHARD_COUNT. Run once
# per HCU_L1_SHARD_INDEX (zero based), then run with --summary to gate.
# Budget: ~10-15 min on one gfx938 card; each file pays one vllm import
#         (~40-60 s) and is capped at 300 s x HCU_L1_TIMEOUT_SCALE.
# Exit:   blocking mode (default) 0 green / 1 red.
#         VLLM_LANE_MODE=observe reports the same per-file inventory but
#         only tolerates failures in the existing host backlog. The native
#         Core checks remain mandatory even in the nightly observe job.
# Summary: "VLLM-LANE: <file> PASS|FAIL|EMPTY".
#
# VLLM_TARGET_ROOT (optional): the audited vLLM checkout the source-byte
# provenance tests pin to. Default = parent of the installed vllm package
# (self-consistency: proves the loaded modules resolve inside one install,
# catching shadow/overlay dists; pin a real checkout via env for full
# provenance).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT" || exit 1

GPU="${1:-0}"
if [[ "$GPU" == --summary ]]; then GPU=""; fi
TSCALE="${HCU_L1_TIMEOUT_SCALE:-1}"
export HIP_VISIBLE_DEVICES="$GPU"
# The suites' docstrings claim "no Plugin import/activation": tests drive the
# bridge modules directly (compat.install() et al). With vllm's platform
# plugins at their default, `import vllm._aiter_ops` resolves current_platform
# (HcuPlatform probe -> torch.cuda initialized, verified 2026-11-17), which
# kills the CUDA-clean precondition the isolated fixtures assert. Plugins off
# is the contracted lane form -- same as the clean-subprocess reruns in
# tests/adapter/conftest.py.
export VLLM_PLUGINS="${VLLM_PLUGINS:-none}"

if [ -z "${VLLM_TARGET_ROOT:-}" ]; then
    # find_spec locates the package without executing vllm/__init__.py, so
    # this probe stays cheap; HCU_ADAPTER_HOST=none keeps sitecustomize quiet.
    VLLM_TARGET_ROOT="$(env -u PYTHONPATH HCU_ADAPTER_HOST=none python3 - <<'PY'
import importlib.util, pathlib
spec = importlib.util.find_spec("vllm")
if spec is None or spec.origin is None:
    raise SystemExit(1)
print(pathlib.Path(spec.origin).resolve().parent.parent)
PY
)" || { echo "VLLM-LANE: vllm not importable on this stack"; exit 1; }
fi
export VLLM_TARGET_ROOT
# The phase root can expose the installed wheel through package symlinks.
# Preserve explicit phase overrides; the provenance test resolves the exact file.
export AR_ADAPTER_ROOT="${AR_ADAPTER_ROOT:-$ROOT}"
echo "VLLM-LANE: host=vllm gpu=$GPU target_root=$VLLM_TARGET_ROOT adapter_root=$AR_ADAPTER_ROOT"

# Git metadata belongs to this test phase, before source packages are resolved.
# Installed-wheel CI preserves the checkout and merge parents alongside symlinks.
if [ -e "$ROOT/.git" ]; then
    git -C "$ROOT" log -1 --format='VLLM-LANE: source_head=%H source_parents=%P' \
        || { echo "VLLM-LANE: unable to record checkout provenance"; exit 1; }
fi

# Record the installed release/owner paths without importing GPU frameworks.
# The shared Adapter lane also supports other admitted vLLM release lines;
# version strings here are evidence, not a new exact-wheel acceptance gate.
if ! env -u PYTHONPATH HCU_ADAPTER_HOST=none python3 - <<'PY'
import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import sys

rows = []
for distribution, module in (
    ("vllm", "vllm"), ("hcu-adapter", "hcu_adapter"),
    ("hcu-vllm-das-plugin", "hcu_vllm_das"),
    ("torch", "torch"), ("triton", "triton"),
):
    spec = importlib.util.find_spec(module)
    try:
        dist = metadata.distribution(distribution)
        version = dist.version
        location = str(Path(dist.locate_file("")).resolve())
    except metadata.PackageNotFoundError:
        version = location = None
    rows.append(dict(distribution=distribution, version=version, location=location,
                     module_origin=str(Path(spec.origin).resolve()) if spec and spec.origin else None))
print("VLLM-LANE: inventory " + json.dumps(dict(python=sys.executable, packages=rows)))
PY
then
    echo "VLLM-LANE: unable to record component inventory"
    exit 1
fi

# Mirror of tests/adapter/conftest.py _is_vllm_host_file. conftest remains
# the source of truth for the host-domain scoping; the per-file counts below
# make any drift between the two lists visible in every run.
FILES=()
for f in tests/adapter/test_vllm_*.py; do [ -f "$f" ] && FILES+=("$f"); done
for f in tests/adapter/cases/vllm_*.py;  do [ -f "$f" ] && FILES+=("$f"); done
[ -f tests/adapter/test_model_mutation.py ] && FILES+=("tests/adapter/test_model_mutation.py")
[ ${#FILES[@]} -gt 0 ] || { echo "VLLM-LANE: no vllm-host files found"; exit 1; }

# L0 already enforces exhaustive CPU/GPU classification. Reuse the GPU
# inventory so newly classified vLLM kernels cannot miss this host lane.
inventory=(--installed)
if [[ "${1:-}" == --summary ]]; then inventory+=(--summary); fi
kernels="$(HCU_ADAPTER_HOST=none VLLM_PLUGINS=none python3 -m tools.vllm_lane "${inventory[@]}")" || exit 1
[ -n "$kernels" ] || { echo "VLLM-LANE: missing kernel inventory"; exit 1; }
declare -A native=()
arch=""
while read -r f kind; do
    if [[ "$kind" == architecture ]]; then arch="$f"; continue; fi
    FILES+=("$f")
    if [[ "$kind" == native ]]; then native["$f"]=1; fi
done <<< "$kernels"

strict_file() { [[ "$1" == tests/kernels/* || -n "${native[$1]:-}" ]]; }

die() { echo "VLLM-LANE: $*" >&2; exit 1; }
log_dir=/tmp
sharded=0
if [[ "${1:-}" == --summary || -v HCU_L1_SHARD_COUNT || -v HCU_L1_SHARD_INDEX ]]; then
    sharded=1
    count="${HCU_L1_SHARD_COUNT:-}"
    index="${HCU_L1_SHARD_INDEX:-}"
    run="${HCU_L1_SHARD_DIR:-}"
    [[ -n "$run" && "$count" =~ ^[1-9][0-9]{0,5}$ && "$count" -le ${#FILES[@]} ]] \
        || die "set HCU_L1_SHARD_DIR and HCU_L1_SHARD_COUNT in 1..${#FILES[@]}"
    if [[ "${1:-}" == --summary ]]; then
        # Require a completed report for every shard, in exact inventory order.
        [[ ! -e "$run/duplicate" ]] || die "duplicate shard or reused run directory"
        passed=0 incomplete=0
        for ((s=0; s<count; s++)); do
            report="$run/shard-$s/results"
            [[ -s "$report" ]] || die "missing or failed shard $s"
            if [[ -n "$arch" && "$(<"$run/shard-$s/arch")" != "$arch" ]]; then
                die "inconsistent architecture for shard $s"
            fi
            mapfile -t lines < "$report" || die "cannot read $report"
            j=0
            for ((i=s; i<${#FILES[@]}; i+=count)); do
                f="${FILES[i]}"
                read -r path marker ok missing extra <<< "${lines[j]:-}"
                [[ "$path" == "$f" && "$marker" == VLLM-RESULT && -z "$extra" &&
                   "$ok" =~ ^passed=[1-9][0-9]*$ && "$missing" =~ ^incomplete=(0|[1-9][0-9]*)$ ]] \
                    || die "shard $s invalid or missing result for $f"
                if strict_file "$path" && [[ "$missing" != incomplete=0 ]]; then
                    die "shard $s incomplete result for $f"
                fi
                ((passed+=${ok#*=}, incomplete+=${missing#*=}))
                echo "VLLM-LANE: $path PASS -- $marker $ok $missing"
                ((j++))
            done
            [[ "$j" == "${#lines[@]}" ]] || die "unexpected results for shard $s"
        done
        echo "VLLM-LANE: GREEN (${#FILES[@]} files) shards=$count passed=$passed incomplete=$incomplete"
        exit 0
    fi
    [[ "$index" =~ ^(0|[1-9][0-9]{0,5})$ && "$index" -lt "$count" ]] \
        || die "HCU_L1_SHARD_INDEX must be in 0..$((count-1))"
    selected=()
    for ((i=index; i<${#FILES[@]}; i+=count)); do selected+=("${FILES[i]}"); done
    FILES=("${selected[@]}")
    log_dir="$run/shard-$index"
    if ! mkdir "$log_dir"; then
        # Do not let a stale successful report cover a failed duplicate launch.
        if [[ -d "$log_dir" ]]; then touch "$run/duplicate"; fi
        die "use a fresh shared HCU_L1_SHARD_DIR and distinct indices"
    fi
    if [[ -n "$arch" ]]; then echo "$arch" > "$log_dir/arch" || die "cannot record architecture"; fi
    echo "VLLM-LANE: shard $index/$count logs=$log_dir"
fi

FAILS=()
for f in "${FILES[@]}"; do
    log="$log_dir/l1_vllm_$(basename "$f" .py).log"
    if [[ -n "${native[$f]:-}" ]]; then
        cmd=(env -u _HCU_ADAPTER_ACTIVE_HOST HCU_ADAPTER_HOST=none VLLM_PLUGINS=none
             PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS=
             python3 -m tools.vllm_lane --native "$f")
    else
        cmd=(env HCU_ADAPTER_HOST=vllm python3 -m pytest -p tools.vllm_lane "$f" -q --no-header)
    fi
    timeout $((300 * TSCALE)) "${cmd[@]}" > "$log" 2>&1
    rc=$?
    summary="$(grep -E '^VLLM-RESULT passed=[0-9]+ incomplete=[0-9]+$' "$log" | tail -1)"
    if [[ "$rc" == 0 && "$summary" == "VLLM-RESULT passed="[1-9]* ]]; then
        if ! strict_file "$f" || [[ "$summary" == *" incomplete=0" ]]; then
            echo "VLLM-LANE: $f PASS -- $summary"
            if ((sharded)); then
                echo "$f $summary" >> "$log_dir/results.tmp" || die "cannot write shard report"
            fi
            continue
        fi
    elif [[ "$sharded" == 0 ]] && ! strict_file "$f" && {
        [[ "$rc" == 5 ]] || [[ "$rc" == 0 && "$summary" == "VLLM-RESULT passed=0 "* ]]
    }; then
        # Legacy host helpers and conditional suites may have no runnable tests.
        echo "VLLM-LANE: $f EMPTY -- $summary"
        continue
    fi
    echo "VLLM-LANE: $f FAIL (rc=$rc, $summary) -- tail:"
    tail -n 12 "$log" | sed 's/^/    /'
    FAILS+=("$f")
done

if [ ${#FAILS[@]} -gt 0 ]; then
    echo "VLLM-LANE: RED (${#FILES[@]} files, ${#FAILS[@]} failed)"
    for f in "${FAILS[@]}"; do
        if [[ -n "${native[$f]:-}" ]]; then exit 1; fi
    done
    [ "${VLLM_LANE_MODE:-blocking}" = observe ] && { echo "VLLM-LANE: observe mode -- reported, not gating"; exit 0; }
    exit 1
fi
if ((sharded)); then
    mv "$log_dir/results.tmp" "$log_dir/results" || die "cannot publish shard report"
    echo "VLLM-LANE: shard $index/$count complete (${#FILES[@]} files), run --summary to gate"
    exit 0
fi
echo "VLLM-LANE: GREEN (${#FILES[@]} files)"
