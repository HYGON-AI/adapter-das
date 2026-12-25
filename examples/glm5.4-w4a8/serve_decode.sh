#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Opt-in static HIPC decode on the existing TP8 IPC producer.
set -euo pipefail
: "${GLM54_STATIC_MAP:?set the producer placement manifest}"
export GLM54_DECODE_FAST="${GLM54_DECODE_FAST:-1}"
if [[ $GLM54_DECODE_FAST == 1 ]]; then
    [[ "${GLM54_DECODE_LIB:?set the absolute path to the gfx938 decode library}" = /* && -s "$GLM54_DECODE_LIB" ]]
fi
export GLM54_DECODE_LL="${GLM54_DECODE_LL:-$GLM54_DECODE_FAST}"
unset GLM54_PCP GLM54_TRACE_DIR
export GLM54_SEQS=${GLM54_SEQS:-8} GLM54_BATCH_TOKENS=${GLM54_BATCH_TOKENS:-1024} NCCL_IB_DISABLE=1
export ROCSHMEM_BACKEND=ipc ROCSHMEM_GDR_DISABLE_HDP=1 HIP_GRAPH_ACCUMULATE_DISPATCH=0
if [[ -n "${GLM54_DFLASH2:-}" ]]; then
    test -s "$GLM54_DFLASH2/model.safetensors"
    export GLM54_DECODE_FP8=1 GLM54_DECODE_FLASHMLA=1
    export HCU_ADAPTER_GLM54_PHASE_PARALLEL=1
    source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
    export GLM54_IPC_ONLY=1
    curl -fsS --max-time 4 http://127.0.0.1:8053/health
    [[ ! -L "$CACHE" && "$(stat -c '%a:%u' "$CACHE")" == "700:$(id -u)" ]]
    exec vllm serve "$MODEL" --served-model-name glm54 --host 127.0.0.1 --port 8054 \
      "${COMMON[@]}" --max-model-len 2048 --gpu-memory-utilization 0.80 --load-format ipc_cache \
      --model-loader-extra-config "{\"socket_dir\":\"$CACHE\",\"mode\":\"zero_copy\",\"fallback\":false}" \
      --no-async-scheduling --speculative-config '{"method":"custom_class","model":"hcu_adapter.features.glm54.dflash2.Proposer","num_speculative_tokens":7}'
fi
exec bash "$(dirname "${BASH_SOURCE[0]}")/serve_phase.sh"
