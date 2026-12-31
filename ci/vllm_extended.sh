#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# The caller owns the HCU reservation. Never substitute idle devices.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HCU_GPU_IDS:?explicit reservation required}" "${OUTPUT_DIR:?fresh run directory required}"
case "$1" in
  vllm-pp-mtp-bf16|vllm-pp-mtp-fp8|vllm-pp-mtp-w4a8|vllm-pp-mtp-slimquant|vllm-pp-mtp-bf16-rust|vllm-pp-mtp-fp8-rust|vllm-pp-mtp-w4a8-rust|vllm-pp-mtp-slimquant-rust) [[ "$HCU_GPU_IDS" =~ ^[0-9]+(,[0-9]+){3}$ ]] ;;
  parallel) [[ "$HCU_GPU_IDS" =~ ^[0-9]+(,[0-9]+){1,2}$ ]] ;;
  vllm-kv-gfx928|vllm-kv-gfx92a|vllm-kv-gfx936|vllm-kv-gfx938|vllm-kv-gfx946) [[ "$HCU_GPU_IDS" =~ ^(0|[1-9][0-9]*)$ ]] ;;
  vllm-mooncake|vllm-comm) [[ "$HCU_GPU_IDS" =~ ^[0-9]+,[0-9]+$ ]] ;;
  vllm-preload|vllm-g5-gfx936|vllm-g5-gfx938)
    [[ "$HCU_GPU_IDS" =~ ^[0-9]+,[0-9]+$ ]]
    [[ "${HIP_VISIBLE_DEVICES-$HCU_GPU_IDS}" == "$HCU_GPU_IDS" &&
       "${CUDA_VISIBLE_DEVICES-$HCU_GPU_IDS}" == "$HCU_GPU_IDS" ]] || exit 2
    ;;
  vllm-readiness|vllm-observe|vllm-numerics) [[ "$HCU_GPU_IDS" != *,* ]] ;;
  *) exit 2 ;;
esac
# Standalone callers prepare and run together. Actions must finish preparation
# before entering the step that tolerates nightly probe failures.
case "${2:-}" in
  ""|--prepare)
    HCU_ADAPTER_HOST=none python3 -m tools.hcu_ci_preflight --devices "$HCU_GPU_IDS" --wait-for-release
    mkdir -p "$(dirname "$OUTPUT_DIR")"
    mkdir "$OUTPUT_DIR"  # refuse stale reports from a previous attempt
    if [[ ${2:-} == --prepare ]]; then
      if [[ "$1" != parallel ]]; then mkdir "$OUTPUT_DIR/.ready-$1-$HCU_GPU_IDS"; fi
      exit 0
    fi
    ;;
  --run-prepared)
    # Consume the matching reservation once. A pre-existing directory alone is not enough.
    rmdir "$OUTPUT_DIR/.ready-$1-$HCU_GPU_IDS"
    ;;
  *) exit 2 ;;
esac
export HIP_VISIBLE_DEVICES="$HCU_GPU_IDS" CUDA_VISIBLE_DEVICES="$HCU_GPU_IDS"
export HF_HUB_OFFLINE=1
# Only source probes need the checkout in child interpreters. The service
# controllers run via python -m from this directory and launch installed CLIs.
case "$1" in
  vllm-comm|vllm-readiness|vllm-numerics) export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
export HCU_ADAPTER_HOST=vllm VLLM_PLUGINS=hcu_adapter
rc=0
model_args=()
if [[ -n "${HCU_VLLM_MODEL_ROOT:-}" ]]; then
  model_args+=(--model-root "$HCU_VLLM_MODEL_ROOT")
fi
case "$1" in
  vllm-g5-*)
    unset HCU_ADAPTER_HOST VLLM_PLUGINS
    # A runner may also host opt-in batch-invariance probes. Keep G5 on defaults.
    unset VLLM_BATCH_INVARIANT FA_BATCH_INVARIANCE_ENABLE
    python3 -m ci.vllm_g5_report --arch "${1#vllm-g5-}" --devices "$HCU_GPU_IDS" \
      --out "$OUTPUT_DIR" "${model_args[@]}"
    [[ -s "$OUTPUT_DIR/g5.json" ]] || exit 1
    exit 0
    ;;
  vllm-kv-*)
    unset VLLM_PLUGINS
    export HCU_ADAPTER_HOST=none
    python3 -m ci.vllm_kv_report --arch "${1#vllm-kv-}" --device "$HCU_GPU_IDS" \
      --out "$OUTPUT_DIR" "${model_args[@]}"
    exit 0
    ;;
  vllm-pp-mtp-*)
    unset VLLM_PLUGINS
    export HCU_ADAPTER_HOST=none
    python3 -m tools.vllm_model_suite --manifest tests/manifests/vllm_pp_mtp_v036.json \
      --devices "$HCU_GPU_IDS" --out "$OUTPUT_DIR" --compare-graphs --probe-logprobs "${model_args[@]}" \
      "q36-${1#vllm-pp-mtp-}-pp2-tp2-ep-mtp3"
    exit 0
    ;;
  vllm-preload)
    unset HCU_ADAPTER_HOST VLLM_PLUGINS
    # Keep the controller's empty output directory separate from the reservation.
    mkdir "$OUTPUT_DIR/reuse"
    python3 -m tools.vllm_preload_reuse --devices "$HCU_GPU_IDS" \
      "${model_args[@]}" --out "$OUTPUT_DIR/reuse"
    [[ -s "$OUTPUT_DIR/reuse/summary.json" ]] || exit 1
    exit 0
    ;;
  vllm-mooncake)
    unset HCU_ADAPTER_HOST VLLM_PLUGINS
    if [[ -n "${HCU_MOONCAKE_MODEL:-}" ]]; then
      model_args=(--model "$HCU_MOONCAKE_MODEL")
    fi
    python3 -m tools.vllm_mooncake_ci --out "$OUTPUT_DIR" --devices "$HCU_GPU_IDS" \
      --upstream "${UPSTREAM_TREE:?pinned upstream checkout is required}" \
      "${model_args[@]}" --device "${HCU_MOONCAKE_DEVICE:-}"
    exit 0
    ;;
  vllm-comm)
    export VLLM_PLUGINS=none HCU_DEEPEP_BRIDGE=1
    for flag in 0 1; do
      VLLM_HCU_USE_CUSTOM_OPS="$flag" timeout 600 python3 -m torch.distributed.run \
        --standalone --nproc-per-node=2 --module tools.vllm_comm --out "$OUTPUT_DIR/comm-$flag" \
        2>&1 | tee "$OUTPUT_DIR/comm-$flag.log" || rc=1
    done
    ;;
  vllm-readiness)
    export VLLM_ENABLE_V1_MULTIPROCESSING=0
    for family in dense moe mla gdn hybrid; do
      for mode in eager graph; do
        timeout 600 python3 -m tools.vllm_readiness "$family" "$mode" \
          --out "$OUTPUT_DIR/$family-$mode.json" 2>&1 | tee "$OUTPUT_DIR/$family-$mode.log" || rc=1
      done
    done
    ;;
  vllm-numerics)
    # Keep the controller isolated. Only fresh BF16 workers see the reserved HCU.
    HCU_ADAPTER_HOST=none VLLM_PLUGINS=none HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 \
      timeout 5400 python3 -m tools.vllm_numerics --bf16-switch --out "$OUTPUT_DIR" --device "$HCU_GPU_IDS" "${model_args[@]}"
    exit 0
    ;;
  vllm-observe)
    args=()
    if [[ -n "${HCU_VLLM_GSM8K_JSONL:-}" ]]; then
      args+=(--gsm8k "$HCU_VLLM_GSM8K_JSONL")
    fi
    if [[ -n "${HCU_VLLM_BASELINE:-}" ]]; then
      args+=(--baseline "$HCU_VLLM_BASELINE")
    fi
    HCU_ADAPTER_HOST=none python3 -m tools.vllm_model_suite --observe "${model_args[@]}" "${args[@]}" \
      --devices "$HCU_GPU_IDS" --out "$OUTPUT_DIR" "${HCU_VLLM_MODEL_ID:-q25-05b}"
    exit 0
    ;;
  *) exit 2 ;;
esac
HCU_ADAPTER_HOST=none python3 -m tools.vllm_extended_report "$1" "$OUTPUT_DIR" --worker-status "$rc"
