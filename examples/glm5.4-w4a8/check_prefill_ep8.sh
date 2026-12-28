#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
python3 -c 'from hcu_vllm_das.parallel.glm54_c4_lib import library_path; print(library_path())'
export GLM54_STATIC_MAP="${GLM54_STATIC_MAP:-$base/pcp_c4_08.json}"
cmp "$GLM54_STATIC_MAP" "$base/pcp_c4_08.json"
unset GLM54_MLS_LIB GLM54_MLS_COMPACT
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" NCCL_IB_DISABLE=1 OMP_NUM_THREADS=1
export GPU_MAX_HW_QUEUES=8 LIGHTOP_MQA_LOGITS_BETA=1
exec python3 -u "$base/check_prefill_ep8.py"
