#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# FlashMLA FP8 direct storage, two DP8 waves, no draft model.
set -euo pipefail
launch_dir=$PWD
base=$(cd "$(dirname "$0")" && pwd)
export GLM54_C4=1
export GLM54_SEQS=16 GLM54_BATCH_TOKENS=256 GLM54_MAX_LEN=2048
source "$base/runtime.sh"
cd "$launch_dir"
export GLM54_IPC_ONLY=1
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}" ROCSHMEM_BACKEND=ipc ROCSHMEM_GDR_DISABLE_HDP=1
export HIP_GRAPH_ACCUMULATE_DISPATCH=0
curl -fsS --max-time 4 http://127.0.0.1:8053/health
[[ ! -L "$CACHE" && "$(stat -c '%a:%u' "$CACHE")" == "700:$(id -u)" ]]
exec vllm serve "$MODEL" --served-model-name glm54 --host 127.0.0.1 --port 8054 \
  "${COMMON[@]}" --gpu-memory-utilization 0.80 --load-format ipc_cache \
  --model-loader-extra-config "{\"socket_dir\":\"$CACHE\",\"mode\":\"zero_copy\",\"fallback\":false}" \
  --additional-config '{"glm54_decode":{"profile":"fp8_flashmla"}}'
