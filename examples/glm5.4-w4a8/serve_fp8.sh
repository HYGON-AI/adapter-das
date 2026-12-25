#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# FlashMLA FP8 direct storage, two DP8 waves, no draft model.
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
unset GLM54_DFLASH2 GLM54_PCP GLM54_HOST_KV GLM54_TRACE_DIR
export GLM54_STATIC_MAP="${GLM54_STATIC_MAP:-$base/pcp_c4_08.json}"
cmp "$GLM54_STATIC_MAP" "$base/pcp_c4_08.json"
export GLM54_SEQS=16 GLM54_BATCH_TOKENS=256 GLM54_MAX_LEN=2048
export GLM54_DECODE_FAST=1 GLM54_DECODE_LL=1 GLM54_DECODE_FP8=1
export GLM54_DECODE_FLASHMLA=1 GLM54_MLA_KV_SCALE=1 GLM54_DECODE_VERIFY=1
exec bash "$base/serve_decode.sh"
