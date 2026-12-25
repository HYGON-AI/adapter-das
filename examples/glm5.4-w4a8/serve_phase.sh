#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export HCU_ADAPTER_GLM54_PHASE_PARALLEL=1
export GLM54_SEQS="${GLM54_SEQS:-8}" GLM54_BATCH_TOKENS="${GLM54_BATCH_TOKENS:-1024}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/serve.sh"
