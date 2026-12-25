#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
curl -fsS --max-time 4 http://127.0.0.1:8053/health >/dev/null
[[ ! -L "$CACHE" && "$(stat -c '%a:%u' "$CACHE")" == "700:$(id -u)" ]]
export GLM54_IPC_ONLY=1 GLM54_PCP=1 VLLM_USE_V2_MODEL_RUNNER=1 LIGHTOP_MQA_LOGITS_BETA=1
export GLM54_HOST_KV=1 GLM54_FP8_WIRE=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_SERVER_DEV_MODE=1
# A single 64K step spans all 106 execution slots in eager mode.
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
if [[ "${GLM54_PREFILL_53:-0}" == 1 ]]; then
    : "${GLM54_STATIC_MAP:?supply the matching 08 HIPC layout}"
    unset GLM54_MLS_LIB GLM54_MLS_COMPACT
    export GLM54_C4=1 GLM54_C4_EARLY_AG=1 GLM54_C4_EP_SCHEDULE=1 GLM54_C4_RADIX=1
fi
if [[ "${GLM54_C4:-0}" == 1 ]]; then
    : "${GLM54_C4_LIB:?build glm54_c4.hip and specify the absolute .so path}"
    test -s "$GLM54_C4_LIB"
    # Timed steps have one to three live suffixes. The 131072-row prefix
    # plus 3*16384 live rows and 2048 spare rows require 182272 slots.
    export GLM54_KV_BYTES=12365332480 GPU_MAX_HW_QUEUES=8
    export GLM54_C4_EARLY_AG="${GLM54_C4_EARLY_AG:-1}"
    export GLM54_C4_EP_SCHEDULE="${GLM54_C4_EP_SCHEDULE:-0}"
fi
exec vllm serve "$MODEL" --served-model-name glm54 --host 127.0.0.1 --port 8054 \
 --tensor-parallel-size 1 --prefill-context-parallel-size 8 --enable-expert-parallel \
 --distributed-executor-backend mp --no-async-scheduling --scheduler-cls hcu_adapter.features.glm54.pcp_scheduler.FixedPrefixScheduler --enforce-eager --max-model-len "${GLM54_LEN:-147457}" \
 --max-num-batched-tokens "${GLM54_BATCH_TOKENS:-65536}" --max-num-seqs "${GLM54_SEQS:-64}" \
 --enable-chunked-prefill --enable-prefix-caching --enable-prompt-tokens-details --dtype bfloat16 --disable-custom-all-reduce \
 --kv-cache-memory-bytes "${GLM54_KV_BYTES:-5335154688}" --gpu-memory-utilization 0.8 \
 --load-format glm54_pcp_ipc --model-loader-extra-config "{\"socket_dir\":\"$CACHE\",\"mode\":\"zero_copy\",\"fallback\":false}"
