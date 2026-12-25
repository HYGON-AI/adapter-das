#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
curl -fsS --max-time 4 http://127.0.0.1:8053/health || {
    echo "Start preload.sh first and wait for all eight ranks" >&2
    exit 1
}
[[ ! -L "$CACHE" && "$(stat -c '%a:%u' "$CACHE")" == "700:$(id -u)" ]]
export GLM54_IPC_ONLY=1
exec vllm serve "$MODEL" --served-model-name glm54 --host 127.0.0.1 --port 8054 \
 "${COMMON[@]}" --gpu-memory-utilization 0.80 --load-format ipc_cache \
 --model-loader-extra-config "{\"socket_dir\":\"$CACHE\",\"mode\":\"zero_copy\",\"fallback\":false}"
