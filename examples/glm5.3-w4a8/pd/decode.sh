#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

export HCU_CONFIG="${HCU_CONFIG:-builtin:glm53-w4a8-decode.yaml}"

# All inference requests use local or private worker addresses.
export NO_PROXY="*" no_proxy="*"
export PYTHONDONTWRITEBYTECODE=1

# DTK26.10 candidate; set node and coordinator variables per topology.json.
NODE_HOST="${NODE_HOST:?Set node IP}"
NODE_IFNAME="${NODE_IFNAME:-bond1}"
HOST="${HOST:-${NODE_HOST}}"
SOCKET_IFNAME="${SOCKET_IFNAME:-${NODE_IFNAME}}"
IB_DEVICES="${IB_DEVICES:-shca_0,shca_1,shca_2,shca_3}"
mkdir -p /var/log/shca
# Runtime paths
: "${ADAPTER_DIR:?Set adapter source root}"
: "${PLUGIN_DIR:?Set plugin source root}"
: "${SGLANG_DIR:?Set official SGLang 0.5.22 source root}"
: "${MODEL_PATH:?Set the compressed-tensors GLM-5.3 checkpoint path}"
export PYTHONPATH="$ADAPTER_DIR:$SGLANG_DIR/python:$PLUGIN_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HCU_PLATFORM_SEMANTICS=cuda
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/var/cache/glm53-candidate/triton}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/var/cache/glm53-candidate/torch_extensions}"
glm_ninja_bin="$(HCU_ADAPTER_HOST=none python3 -c 'import ninja; print(ninja.BIN_DIR)')"
export PATH="$glm_ninja_bin:$PATH"
unset NCCL_TOPO_FILE

export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${SOCKET_IFNAME}}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${SOCKET_IFNAME}}"

# Keep deployment-specific IB selection for RCCL, DeepEP, and Mooncake.
export NCCL_IB_HCA="${IB_DEVICES}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export ROCSHMEM_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export MC_TE_FILTERS="${IB_DEVICES}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-0}"
export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-shca}"
export NCCL_PLUGIN_P2P="${NCCL_PLUGIN_P2P:-ib}"
export ROCSHMEM_IB_GID_INDEX="${ROCSHMEM_IB_GID_INDEX:-0}"
export MC_GID_INDEX="${MC_GID_INDEX:-0}"

# Accuracy must use real speculation and expert routing.
unset SGLANG_SIMULATE_ACC_LEN SGLANG_SIMULATE_ACC_METHOD SGLANG_SIMULATE_ACC_TOKEN_MODE
unset SGLANG_SIMULATE_UNIFORM_EXPERTS SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS
unset SGLANG_SIMULATED_EXPERT_BALANCE
unset SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK

if [[ -n "${TOPO_FILE:-}" ]]; then
    if [[ ! -r "${TOPO_FILE}" ]]; then
        echo "Topology file not readable: ${TOPO_FILE}" >&2
        exit 1
    fi
    export ROCSHMEM_TOPO_FILE_FORCE="${TOPO_FILE}"
fi

PORT="${PORT:-${DECODE_PORT:-30032}}"
DIST_PORT="${DIST_PORT:-5000}"
DIST_INIT_HOST="${DIST_INIT_HOST:?Set role coordinator IP}"
DIST_INIT_ADDR="${DIST_INIT_ADDR:-${DIST_INIT_HOST}:${DIST_PORT}}"
NNODES="${NNODES:-2}"
NODE_RANK="${NODE_RANK:?Set node rank within this role}"
TP_SIZE="${TP_SIZE:-16}"
EP_SIZE="${EP_SIZE:-16}"
DCP_SIZE="${DCP_SIZE:-1}"

case "${DCP_SIZE}" in
    1)
        attn_dp_size="${DP_SIZE:-${TP_SIZE}}"
        if (( attn_dp_size == TP_SIZE && TP_SIZE % (NNODES * 8) == 0 )); then
            draft_vp_size="${DRAFT_VP_SIZE:-8}"
        elif (( attn_dp_size == TP_SIZE && TP_SIZE % (NNODES * 4) == 0 )); then
            draft_vp_size="${DRAFT_VP_SIZE:-4}"
        else
            draft_vp_size="${DRAFT_VP_SIZE:-1}"
        fi
        dsa_prefill_backend=flashmla_auto
        ;;
    2|4|8)
        if [[ ! "${TP_SIZE}" =~ ^[1-9][0-9]*$ ]] || (( TP_SIZE <= DCP_SIZE || TP_SIZE % DCP_SIZE != 0 )); then
            echo "EAGLE requires TP_SIZE divisible by DCP_SIZE and at least two attention DP groups" >&2
            exit 1
        fi
        attn_dp_size=$(( TP_SIZE / DCP_SIZE ))
        if [[ "${DP_SIZE:-${attn_dp_size}}" != "${attn_dp_size}" ]]; then
            echo "For this EAGLE topology use DP_SIZE=${attn_dp_size} with TP_SIZE=${TP_SIZE} and DCP_SIZE=${DCP_SIZE}" >&2
            exit 1
        fi
        draft_vp_size=1
        dsa_prefill_backend=flashmla_kv
        export SGLANG_DSA_FUSE_TOPK=0
        export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1
        ;;
    *)
        echo "DCP_SIZE must be 1, 2, 4, or 8" >&2
        exit 1
        ;;
esac

exec python3 -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --trust-remote-code \
    --host "${HOST}" \
    --port "${PORT}" \
    --dist-init-addr "${DIST_INIT_ADDR}" \
    --nnodes "${NNODES}" \
    --node-rank "${NODE_RANK}" \
    --tp-size "${TP_SIZE}" \
    --moe-dense-tp-size 1 \
    --attn-dp-size "${attn_dp_size}" \
    --dcp-size "${DCP_SIZE}" \
    --dcp-comm-backend ag_rs \
    --ep-size "${EP_SIZE}" \
    --moe-a2a-backend deepep \
    --enable-dp-lm-head \
    --deepep-mode low_latency \
    --context-length 1048576 \
    --speculative-draft-lm-head-vp-size "${draft_vp_size}" \
    --page-size 64 \
    --dsa-prefill-backend "${dsa_prefill_backend}" \
    --dsa-decode-backend flashmla_kv \
    --quantization compressed-tensors \
    --moe-runner-backend deep_gemm \
    --dtype bfloat16 \
    --dist-timeout 10000 \
    --watchdog-timeout 3600 \
    --kv-cache-dtype fp8_e4m3 \
    --mem-fraction-static "${MEM_FRACTION_STATIC:-0.858}" \
    --disable-radix-cache \
    --chunked-prefill-size -1 \
    --cuda-graph-max-bs-decode 16 \
    --max-running-requests 128 \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 5 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 6 \
    --json-model-override-args '{"index_share_for_mtp_iteration": false}' \
    --tokenizer-worker-num 1 \
    --enable-cache-report \
    --enable-request-time-stats-logging \
    --enable-metrics \
    --expert-balancedness-report-mode both \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-ib-device "${IB_DEVICES}"
