#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Run from the same environment as serve_fp8.sh, without an HTTP consumer.
set -euo pipefail
umask 077
base=$(cd "$(dirname "$0")" && pwd)
run=${1:?usage: run_graph.sh NEW_OUTPUT_DIR [8 16 32 64]}
shift
if (($# == 0)); then set -- 8 16 32 64; fi
for b in "$@"; do
    case "$b" in 8|16|32|64) ;; *) echo "unsupported batch $b" >&2; exit 2;; esac
done
[[ "${MODEL:?set the model directory}" = /* && -s "$MODEL/config.json" ]]
[[ "${GLM54_DECODE_LIB:?set the built FP8 library}" = /* && -s "$GLM54_DECODE_LIB" ]]
export GLM54_STATIC_MAP="${GLM54_STATIC_MAP:-$base/pcp_c4_08.json}"
[[ "$GLM54_STATIC_MAP" = /* ]]
cmp "$GLM54_STATIC_MAP" "$base/pcp_c4_08.json"
cache=/tmp/g54-hipc-static-ipc
[[ ! -L "$cache" && "$(stat -c '%a:%u' "$cache")" == "700:$(id -u)" ]]
curl -fsS --max-time 5 http://127.0.0.1:8053/health
if curl -s --max-time 4 http://127.0.0.1:8054/health; then
    echo "Stop the HTTP consumer before replay" >&2
    exit 1
fi
mkdir "$run"
cd "$run"
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HSA_USERPTR_FOR_PAGED_MEM=1 NCCL_IB_DISABLE=1
export ROCSHMEM_BACKEND=ipc ROCSHMEM_GDR_DISABLE_HDP=1 HIP_GRAPH_ACCUMULATE_DISPATCH=0
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="$base/graph${PYTHONPATH:+:$PYTHONPATH}"
export HCU_ADAPTER_GLM54_W4A8=1 HCU_ADAPTER_GLM54_PHASE_PARALLEL=1 GLM54_IPC_ONLY=1
export GLM54_DECODE_FAST=1 GLM54_DECODE_LL=0 GLM54_DECODE_VERIFY=1
export GLM54_DECODE_FLASHMLA=1 GLM54_MLA_KV_SCALE=1 GLM54_DECODE_FP8=1
unset GLM54_DFLASH2 GLM54_PCP GLM54_HOST_KV GLM54_TRACE_DIR
sha256sum "$base"/graph/*.py "$base/run_graph.sh" "$GLM54_STATIC_MAP" "$GLM54_DECODE_LIB" > launch.sha256
# Resolve source paths without importing device code in the launcher.
python3 - <<'PYEOF' > source.sha256
from hashlib import file_digest
from importlib.util import find_spec
from pathlib import Path

def package(name):
    return Path(next(iter(find_spec(name).submodule_search_locations)))

a = package("hcu_adapter") / "features" / "glm54"
p = package("hcu_vllm_das") / "parallel"
for path in sorted([*a.glob("*.py"), *(p / "glm54_decode").glob("*.py"),
                    *p.glob("glm54_*.py"), p / "minimax31_hisparse.py"]):
    with path.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), "  ", path.resolve(), sep="")
PYEOF
sha256sum --status -c source.sha256
stage() {
    local label=$1 rc=0
    shift
    "$@" > "$label.log" 2>&1 || rc=$?
    echo "$rc" > "$label.exit"
    if ((rc)); then tail -40 "$label.log" >&2; return "$rc"; fi
}
stage unit env HIP_VISIBLE_DEVICES=0 python3 -u "$base/graph/units.py"
stage graphs python3 -u "$base/graph/glm54_replay.py" "$@"
sha256sum --status -c launch.sha256 source.sha256
python3 "$base/graph/audit_graph.py" . "$@" | tee audit.json
