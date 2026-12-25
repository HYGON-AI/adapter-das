#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if (($# > 1)); then echo "Usage: $0 [path-to-glm54_c4.so]" >&2; exit 2; fi
launch_dir=$PWD
c4_library=${1:-}
base=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export GLM54_C4="${GLM54_C4:-1}"
case "$GLM54_C4" in
    0)
        if [[ "${GLM54_PREFILL_53:-0}" == 1 || -n "$c4_library" ]]; then
            echo "GLM54_C4=0 conflicts with the fixed-prefix matrix or a C4 library argument." >&2
            exit 2
        fi ;;
    1) ;;
    *) echo "GLM54_C4 must be 0 or 1." >&2; exit 2 ;;
esac
source "$base/runtime.sh"
cd "$launch_dir"
export GLM54_IPC_ONLY=1 GLM54_PCP=1 VLLM_USE_V2_MODEL_RUNNER=1 LIGHTOP_MQA_LOGITS_BETA=1
export GLM54_HOST_KV=1 GLM54_FP8_WIRE=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
# A single 64K step spans all 106 execution slots in eager mode.
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
if [[ "${GLM54_PREFILL_53:-0}" == 1 ]]; then
    export VLLM_SERVER_DEV_MODE=1
fi
set --
if [[ -n "$c4_library" ]]; then
    test -s "$c4_library"
    set -- --additional-config "$(python3 -c 'import json,sys; print(json.dumps({"glm54_prefill":{"c4_library":sys.argv[1]}}))' "$c4_library")"
fi
if [[ "${GLM54_C4:-0}" == 1 ]]; then
    effective_library=${c4_library:-${GLM54_C4_LIB:-./lib/glm54_c4.so}}
    if [[ ! -s "$effective_library" ]]; then
        echo "Missing GLM54 C4 library $effective_library. Run build_kernels.sh first." >&2
        exit 1
    fi
    # Timed steps have one to three live suffixes. The 131072-row prefix
    # plus 3*16384 live rows and 2048 spare rows require 182272 slots.
    GLM54_KV_BYTES=12365332480
    export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-8}" NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
fi
curl -fsS --max-time 4 http://127.0.0.1:8053/health >/dev/null
[[ ! -L "$CACHE" && "$(stat -c '%a:%u' "$CACHE")" == "700:$(id -u)" ]]
exec vllm serve "$MODEL" --served-model-name glm54 --host 127.0.0.1 --port 8054 \
 --tensor-parallel-size 1 --prefill-context-parallel-size 8 --enable-expert-parallel \
 --distributed-executor-backend mp --no-async-scheduling --scheduler-cls hcu_adapter.features.glm54.pcp_scheduler.FixedPrefixScheduler --enforce-eager --max-model-len "${GLM54_LEN:-147457}" \
 --max-num-batched-tokens "${GLM54_BATCH_TOKENS:-65536}" --max-num-seqs "${GLM54_SEQS:-64}" \
 --enable-chunked-prefill --enable-prefix-caching --enable-prompt-tokens-details --dtype bfloat16 --disable-custom-all-reduce \
 --kv-cache-memory-bytes "${GLM54_KV_BYTES:-5335154688}" --gpu-memory-utilization 0.8 \
 --load-format glm54_pcp_ipc --model-loader-extra-config "{\"socket_dir\":\"$CACHE\",\"mode\":\"zero_copy\",\"fallback\":false}" "$@"
