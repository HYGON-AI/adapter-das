#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# FlashMLA FP8 direct storage, up to 16 independent rows per DP rank, no draft model.
set -euo pipefail
batch_budget=256
seqs=16
if [[ $# == 0 ]]; then
    config='{"glm54_decode":{"profile":"fp8_flashmla"}}'
elif [[ $# == 1 && $1 == --cudagraph ]]; then
    config='{"glm54_decode":{"profile":"fp8_flashmla","cudagraph":true}}'
    # One wave of eight 1024-token prompts plus room for active Decode.
    batch_budget=8320
    seqs=128
else
    echo "Usage: $0 [--cudagraph]" >&2
    exit 2
fi
launch_dir=$PWD
base=$(cd "$(dirname "$0")" && pwd)
export GLM54_SEQS=$seqs GLM54_BATCH_TOKENS=$batch_budget GLM54_MAX_LEN=2048
source "$base/runtime.sh"
if [[ $seqs == 128 ]]; then
    COMMON=("${COMMON[@]/--enable-chunked-prefill/--no-enable-chunked-prefill}")
    COMMON=("${COMMON[@]/8589934592/11274289152}")
fi
cd "$launch_dir"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}" ROCSHMEM_BACKEND=ipc ROCSHMEM_GDR_DISABLE_HDP=1
export HIP_GRAPH_ACCUMULATE_DISPATCH=0
python3 -c 'from hcu_adapter.features.glm54.runtime import decode_library; print(decode_library())' >/dev/null
if [[ $seqs == 128 ]]; then
    python3 -c 'from hcu_adapter.features.glm54.preload import use_default_08
from hcu_adapter.features.glm54.runtime import graph_libraries
use_default_08()
graph_libraries(128)'
fi
curl -fsS --max-time 4 http://127.0.0.1:8053/health
loader_config=$(ipc_config)
exec vllm serve "$MODEL" --served-model-name glm54 --host 127.0.0.1 --port 8054 \
  "${COMMON[@]}" --gpu-memory-utilization 0.80 --load-format ipc_cache \
  --model-loader-extra-config "$loader_config" \
  --additional-config "$config"
