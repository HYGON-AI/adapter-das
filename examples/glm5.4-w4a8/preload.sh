#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
case "$#:${1:-}" in
    0:) ;;
    1:--static) export GLM54_C4=1 ;;
    *) echo "Usage: $0 [--static]" >&2; exit 2 ;;
esac
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
umask 077
set --
if [[ -n "${GLM54_IPC_DIR:-}" ]]; then
    directory=$(python3 -c 'from hcu_adapter.features.glm54.runtime import ipc_directory; print(ipc_directory(producer=True))')
    set -- --weight-cache-socket-dir "$directory"
fi
if curl -s -o /dev/null --max-time 2 http://127.0.0.1:8053/health; then
    echo "Preload port 8053 already in use" >&2
    exit 1
fi
unset GLM54_IPC_ONLY
exec python3 preload_cli.py preload --model "$MODEL" "${COMMON[@]}" \
 "$@" --weight-cache-health-host 127.0.0.1 --weight-cache-health-port 8053
