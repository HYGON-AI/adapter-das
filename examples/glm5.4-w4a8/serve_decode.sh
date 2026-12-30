#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if (( $# > 1 )); then echo "Usage: $0 [MODEL_DIR]" >&2; exit 2; fi
MODEL=${1-${MODEL:-}}
: "${MODEL:?Pass MODEL_DIR or set MODEL to the preloaded checkpoint}"
exec vllm serve "$MODEL" \
  --served-model-name glm54 \
  --api-server-count 1 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --max-model-len 148480 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 512 \
  --enable-prompt-tokens-details \
  --gpu-memory-utilization 0.8 \
  --load-format glm54_ipc
