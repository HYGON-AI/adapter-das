# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from .glm53_launch import _server_args

_COMMON = {
    "HCU_SLIMQUANT": "0",
    "HCU_AITER_AR": "1",
    "HCU_DEEPEP_BRIDGE": "0",
    "AITER_AR_TRANSPORT": "ipc",
    "ROCSHMEM_GDR_DISABLE_HDP": "1",
    "SGLANG_HCU_JIT_OVERLAY": "0",
    "SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES": "0",
    "SGLANG_DEEPEP_USE_MOE_EP_GROUP": "1",
    "SGLANG_USE_LIGHTOP": "1",
    "SGLANG_GROUPGEMM": "1",
    "W8A8_SUPPORT_METHODS": "3",
}
_ROLES = {
    "prefill": {
        "HCU_PREFILL_CP": "1",
        "HCU_MINIMAX_CP_PACK_FP8": "1",
        "MC_ENABLE_DEST_DEVICE_AFFINITY": "1",
        "LIGHTOP_PER_TOKEN_INT8_METHOD": "native",
        "SGLANG_HCU_DEEPEP_NO_M_INDICES_SYNC": "1",
    },
    "decode": {
        "HCU_PREFILL_CP": "0",
        "GPU_MAX_HW_QUEUES": "4",
        "DEEPEP_ENABLE_LL_LAYERED_OPT": "0",
        "LIGHTOP_PER_TOKEN_INT8_METHOD": "triton",
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "128",
    },
}
active_role = None


def _model_matches(path):
    if not re.fullmatch(r"minimax[-_]m3[._-]1[-_]flash(?:[-_].*)?", path.name.lower()):
        return False
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict):
        return False
    text = config.get("text_config")
    return (
        config.get("model_type") == "minimax_m3_vl"
        and config.get("architectures") == ["MiniMaxM3SparseForConditionalGeneration"]
        and isinstance(text, dict)
        and text.get("hidden_size") == 6144
        and text.get("num_hidden_layers") == 60
        and text.get("num_local_experts") == 128
    )


def _role(argv, original):
    plugins = {s.strip() for s in os.getenv("SGLANG_PLUGINS", "").split(",")}
    if "hcu_minimax_m31" not in plugins or "hcu" in plugins:
        return None
    args = _server_args(argv, original)
    if (
        not args or not args.model_path
        or args.disaggregation_mode not in _ROLES
        or args.disaggregation_transfer_backend != "mooncake"
        or args.quantization != "slimquant_w4a8_marlin"
        or args.moe_a2a_backend != "deepep"
        or args.ep_size != 8 or args.nnodes != 1
        or not _model_matches(args.model_path)
    ):
        return None
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--tp-size", "--tp", "--tensor-parallel-size", type=int)
    parser.add_argument("--attn-cp-size", type=int, default=1)
    parser.add_argument("--attn-dp-size", type=int, default=1)
    parser.add_argument("--enable-prefill-cp", action="store_true")
    parser.add_argument("--speculative-algorithm")
    parser.add_argument("--speculative-dspark-block-size", type=int)
    parser.add_argument("--kv-cache-dtype")
    parser.add_argument("--moe-runner-backend")
    parser.add_argument("--deepep-mode")
    try:
        cfg = parser.parse_known_args(argv[1:])[0]
    except argparse.ArgumentError:
        return None
    if (
        cfg.tp_size != 8 or cfg.speculative_algorithm != "DSPARK"
        or cfg.speculative_dspark_block_size != 7 or cfg.kv_cache_dtype != "fp8_e4m3"
        or cfg.moe_runner_backend != "deep_gemm"
    ):
        return None
    prefill = args.disaggregation_mode == "prefill"
    if (cfg.attn_cp_size, cfg.attn_dp_size, cfg.enable_prefill_cp, cfg.deepep_mode) != (
        (8, 1, True, "normal") if prefill else (1, 8, False, "auto")
    ):
        return None
    return args.disaggregation_mode


def apply_launch_defaults(argv, original):
    global active_role
    active_role = None
    role = _role(argv, original)
    if role is None or not (Path("/dev/kfd").exists() or Path("/opt/hyhal").exists()):
        return
    from . import hcu_config, hcu_env

    mode, _ = hcu_env.resolve("HCU_MODEL_ENV", evaluate_auto=False)
    if str(mode).lower() in ("off", "0", "none", "false", ""):
        return
    for key, value in {**_COMMON, **_ROLES[role]}.items():
        override = hcu_config.lookup(key)
        os.environ.setdefault(key, value if override is None else str(override))
    active_role = role
