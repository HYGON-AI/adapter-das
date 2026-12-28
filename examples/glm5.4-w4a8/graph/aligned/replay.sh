#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Invoked by dispatch.py from a new, private output directory.
set -euo pipefail
umask 077
base=$(cd "$(dirname "$0")" && pwd)
source "$base/../devices.sh"
export PYTHONPATH="$base${PYTHONPATH:+:$PYTHONPATH}"
export BATCH_LIST="${1:?batch list}" TRIAL="${2:?trial}"
[[ "$PWD" == "${BATCH_ROOT:?use dispatch.py}" ]]
if [[ "$TRIAL" == winner ]]; then
    [[ "$BATCH_LIST" == 64 ]]
    widths=8
else
    python3 -B "$base/dynamic_driver.py" --plan > plan.json
    widths=$(python3 -c 'import json;print(*(m for m in json.load(open("plan.json"))["groups"] if int(m)<=12))')
fi
[[ "${MODEL:?set absolute model path}" = /* && -s "$MODEL/config.json" ]]
export GLM54_STATIC_MAP="${GLM54_STATIC_MAP:-$base/../../pcp_c4_08.json}"
c4_lib=$(python3 -c 'from hcu_vllm_das.parallel.glm54_c4_lib import library_path; print(library_path())')
decode_lib=$(python3 -c 'from hcu_adapter.features.glm54.runtime import decode_library; print(decode_library())')
for file in "$c4_lib" "$decode_lib" "$GLM54_STATIC_MAP"; do
    [[ "$file" = /* && -s "$file" ]]
done
unset GLM54_DFLASH2 GLM54_PCP GLM54_HOST_KV GLM54_TRACE_DIR
export HSA_USERPTR_FOR_PAGED_MEM=1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn NCCL_IB_DISABLE=1 GPU_MAX_HW_QUEUES=8
export ROCSHMEM_BACKEND=ipc ROCSHMEM_GDR_DISABLE_HDP=1 HIP_GRAPH_ACCUMULATE_DISPATCH=0
export HCU_ADAPTER_GLM54_W4A8=1 HCU_ADAPTER_GLM54_PHASE_PARALLEL=1
export GLM54_C4=1 GLM54_DECODE_FAST=1 GLM54_DECODE_LL=0 GLM54_DECODE_VERIFY=1
export GLM54_DECODE_FLASHMLA=1 GLM54_MLA_KV_SCALE=1 GLM54_DECODE_FP8=1
export BS64_PIN_HOST_NUMA=1 BS64_RMS_DIV=rn
check() {
    curl -fsS --max-time 4 -o /dev/null -w '8053 %{http_code}\n' http://127.0.0.1:8053/health
    if curl -s --max-time 2 -o /dev/null http://127.0.0.1:8054/health; then exit 3; else test "$?" = 7; fi
    python3 - "$1.ipc" <<'PY'
from pathlib import Path
import sys
from hcu_adapter.features.glm54.runtime import ipc_directory
from vllm.model_executor.model_loader.weight_cache.protocol import get_socket_dir, verify_private_dir

directory = get_socket_dir(ipc_directory())
verify_private_dir(directory)
sockets = sorted(p.stat().st_ino for p in Path(directory).iterdir() if not p.is_symlink() and p.is_socket())
if len(sockets) != 8:
    raise SystemExit(f"Expected eight IPC sockets in {directory}, found {len(sockets)}")
Path(sys.argv[1]).write_text("".join(f"{inode}\n" for inode in sockets))
PY
}
check before
sha256sum "$base/../devices.sh" "$base"/*.py "$base"/*.sh "$base"/*.json "$base/ep_ipc.hip" \
    "$decode_lib" "$c4_lib" "$GLM54_STATIC_MAP" > source.sha256
for m in $widths; do
    aicc -DGLM54_EP_ROWS="$m" -std=c++17 -O3 -fno-fast-math -ffp-contract=off \
        -mcode-object-version=5 --offload-arch=gfx938 -fPIC -shared "$base/ep_ipc.hip" -o "ep$m.so"
    sha256sum "ep$m.so" >>source.sha256
done
if [[ "$TRIAL" == winner ]]; then
    cp "$base/projection_plans.json" "$base/verified_features.json" .
    export BS64_IPC_LIB="$PWD/ep8.so"
    python3 -u "$base/fixed.py"
else
    python3 -u "$base/dynamic_driver.py"
fi
sha256sum --status -c source.sha256
check after
cmp before.ipc after.ipc
