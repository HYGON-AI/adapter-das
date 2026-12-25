#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TRITON_CACHE_DIR=/tmp/glm54-triton
: "${MODEL:?Set MODEL to the GLM-5.4 Channel INT4 W4A8 directory}"
export MODEL HCU_ADAPTER_GLM54_W4A8=1
CACHE=/tmp/g54-ipc
if [[ "${1:-}" == --static || -n "${GLM54_STATIC_MAP:-}" || "${GLM54_C4:-0}" == 1 ]]; then
    if [[ -n "${GLM54_STATIC_MAP:-}" ]]; then
        [[ "$GLM54_STATIC_MAP" = /* && -s "$GLM54_STATIC_MAP" ]]
    fi
    CACHE=/tmp/g54-hipc-static-ipc
fi
COMMON=(--tensor-parallel-size 8 --enable-expert-parallel --distributed-executor-backend mp
 --enforce-eager --max-model-len "${GLM54_MAX_LEN:-8192}" --max-num-batched-tokens "${GLM54_BATCH_TOKENS:-128}" --max-num-seqs "${GLM54_SEQS:-4}"
 --enable-chunked-prefill --no-enable-prefix-caching --dtype bfloat16
 --kv-cache-memory-bytes 8589934592 --disable-custom-all-reduce)
