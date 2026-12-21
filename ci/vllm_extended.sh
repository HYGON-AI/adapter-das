#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# The caller owns the HCU reservation. Never substitute idle devices.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HCU_GPU_IDS:?explicit reservation required}" "${OUTPUT_DIR:?fresh run directory required}"
export HCU_ADAPTER_HOST=none
python3 -m tools.hcu_ci_preflight --devices "$HCU_GPU_IDS"
export HIP_VISIBLE_DEVICES="$HCU_GPU_IDS" CUDA_VISIBLE_DEVICES="$HCU_GPU_IDS"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
export HCU_ADAPTER_HOST=vllm VLLM_PLUGINS=hcu_adapter
mkdir -p "$(dirname "$OUTPUT_DIR")"
mkdir "$OUTPUT_DIR"  # refuse stale reports from a previous attempt
rc=0
case "$1" in
  vllm-comm)
    [[ "$HCU_GPU_IDS" =~ ^[0-9]+,[0-9]+$ ]]
    export VLLM_PLUGINS=none HCU_DEEPEP_BRIDGE=1
    for flag in 0 1; do
      VLLM_HCU_USE_CUSTOM_OPS="$flag" timeout 600 python3 -m torch.distributed.run \
        --standalone --nproc-per-node=2 --module tools.vllm_comm --out "$OUTPUT_DIR/comm-$flag" \
        2>&1 | tee "$OUTPUT_DIR/comm-$flag.log" || rc=1
    done
    ;;
  vllm-readiness)
    [[ "$HCU_GPU_IDS" != *,* ]]
    export VLLM_ENABLE_V1_MULTIPROCESSING=0
    for family in dense moe mla gdn hybrid; do
      for mode in eager graph; do
        timeout 600 python3 -m tools.vllm_readiness "$family" "$mode" \
          --out "$OUTPUT_DIR/$family-$mode.json" 2>&1 | tee "$OUTPUT_DIR/$family-$mode.log" || rc=1
      done
    done
    ;;
  vllm-observe)
    [[ "$HCU_GPU_IDS" != *,* ]]
    args=()
    if [[ -n "${HCU_VLLM_GSM8K_JSONL:-}" ]]; then
      args+=(--gsm8k "$HCU_VLLM_GSM8K_JSONL")
    fi
    if [[ -n "${HCU_VLLM_BASELINE:-}" ]]; then
      args+=(--baseline "$HCU_VLLM_BASELINE")
    fi
    HCU_ADAPTER_HOST=none python3 -m tools.vllm_model_suite --observe "${args[@]}" \
      --devices "$HCU_GPU_IDS" --out "$OUTPUT_DIR" "${HCU_VLLM_MODEL_ID:-q25-05b}"
    exit 0
    ;;
  *) exit 2 ;;
esac
HCU_ADAPTER_HOST=none python3 -m tools.vllm_extended_report "$1" "$OUTPUT_DIR" --worker-status "$rc"
