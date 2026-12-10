# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Apply configured GLM-5.3 launch settings before SGLang starts its workers."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from . import hcu_config, hcu_env
from .glm53_env_rules import LAUNCH_ENV_KEYS, resolve_environment


def _channel_fp8(group):
    weights = group.get("weights") or {}
    acts = group.get("input_activations") or {}
    return (
        (weights.get("type"), weights.get("num_bits"), weights.get("strategy"))
        == ("float", 8, "channel")
        and (acts.get("type"), acts.get("num_bits"), acts.get("strategy"), acts.get("dynamic"))
        == ("float", 8, "token", True)
    )


def checkpoint_family(path):
    with (path / "config.json").open() as stream:
        model = json.load(stream)
    if model.get("model_type") in ("glm5_next_text", "glm5_next", "glm5v_next"):
        text = model.get("text_config")
        if not isinstance(text, dict):
            text = model
        if (text.get("hidden_size"), text.get("n_routed_experts")) != (4096, 288):
            return None
        quant = model.get("quantization_config") or text.get("quantization_config") or {}
        groups = (quant.get("config_groups") or {}).values()
        if quant.get("quant_method") == "compressed-tensors" and groups and all(_channel_fp8(group) for group in groups):
            return "flash-fp8"
        return None
    if (model.get("hidden_size"), model.get("num_hidden_layers"), model.get("n_routed_experts")) != (6144, 78, 256):
        return None
    quant = model.get("quantization_config") or {}
    groups = (quant.get("config_groups") or {}).values()
    if model.get("model_type") != "glm_moe_dsa" or quant.get("quant_method") != "compressed-tensors" or not groups:
        return None
    if all(_channel_fp8(group) for group in groups):
        return "fp8"
    found_experts = False
    for group in groups:
        w = group.get("weights") or {}
        a = group.get("input_activations") or {}
        if (w.get("type"), w.get("strategy"), w.get("num_bits")) not in (
            ("int", "channel", 4), ("int", "channel", 8)
        ) or (a.get("type"), a.get("num_bits"), a.get("strategy"), a.get("dynamic")) != ("int", 8, "token", True):
            return None
        if w["num_bits"] == 4 and any("experts" in target for target in group.get("targets", [])):
            found_experts = True
    return "w4a8" if found_experts else None


def parse_options(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config")
    parser.add_argument("--model-path", "--model", type=Path)
    parser.add_argument("--disaggregation-ib-device")
    parser.add_argument("--ep-size", "--expert-parallel-size", "--ep", default="1")
    parser.add_argument("--tp-size", "--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--pp-size", "--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--dcp-size", "--decode-context-parallel-size", type=int, default=1)
    parser.add_argument("--attn-cp-size", "--attention-context-parallel-size", type=int, default=1)
    parser.add_argument("--enable-prefill-cp", action="store_true")
    parser.add_argument("--attn-dp-size", "--attention-data-parallel-size", type=int, default=1)
    parser.add_argument("--dp-size", "--data-parallel-size", type=int, default=1)
    parser.add_argument("--enable-dp-attention", action="store_true")
    parser.add_argument("--disaggregation-mode")
    parser.add_argument("--disaggregation-transfer-backend")
    parser.add_argument("--moe-a2a-backend")
    # The adapter bootstrap passes the arguments after `sglang serve`.
    if argv and argv[0] == "--model-type":
        argv = argv[2:]
    elif argv and argv[0].startswith("--model-type="):
        argv = argv[1:]
    if argv and not argv[0].startswith("-"):
        argv = ["--model-path", *argv]
    args, _ = parser.parse_known_args(argv)
    if args.config is None:
        return args
    if not args.config:
        parser.error("--config requires a YAML file path")
    config_path = Path(args.config)
    if not config_path.is_file():
        parser.error(f"--config file not found: {config_path}")

    # Merge only the launch settings used here, before importing SGLang.
    import yaml

    with config_path.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    if settings is None:
        return args
    if not isinstance(settings, dict):
        raise ValueError(f"{config_path}: SGLang config must be a mapping")
    defaults = []
    for key, value in settings.items():
        flag = "--" + key.replace("_", "-")
        action = parser._option_string_actions.get(flag)
        if action is None or flag == "--config" or value is None:
            continue
        if isinstance(action, argparse._StoreTrueAction):
            if value is True:
                defaults.append(flag)
        else:
            defaults.append(f"{flag}={value}")
    args, _ = parser.parse_known_args([*defaults, *argv])
    return args


def attention_dp_size(args):
    # SGLang also interprets dp_size as attention DP in GLM prefill CP layouts.
    if args.attn_dp_size == 1 and (args.enable_dp_attention or args.enable_prefill_cp):
        return args.dp_size
    return args.attn_dp_size


def validate_role(preset, role, args):
    if role in ("prefill", "supernode-prefill", "8gpu-prefill"):
        if args.disaggregation_mode != "prefill":
            raise SystemExit(f"{preset} requires --disaggregation-mode prefill")
        return
    if role in ("decode", "supernode-decode", "8gpu-decode"):
        if args.disaggregation_mode != "decode":
            raise SystemExit(f"{preset} requires --disaggregation-mode decode")
        return
    if role not in ("ifb", "ifb-cp", "ifb-dp"):
        raise SystemExit(f"{preset} has an unsupported launch role: {role}")
    if args.disaggregation_mode in ("prefill", "decode"):
        raise SystemExit(f"{preset} requires IFB mode; remove --disaggregation-mode {args.disaggregation_mode}")

    attn_dp = attention_dp_size(args)
    if role == "ifb-cp":
        if attn_dp > 1 or args.dcp_size > 1:
            raise SystemExit(f"{preset} does not support attention DP or DCP")
        # With attention DP disabled, SGLang defaults the CP width to TP.
        if not args.enable_prefill_cp or max(args.attn_cp_size, args.tp_size) <= 1:
            raise SystemExit(f"{preset} requires --enable-prefill-cp and a CP width greater than 1 (from --attn-cp-size or --tp-size)")
    if role == "ifb-dp" and attn_dp <= 1:
        raise SystemExit(f"{preset} requires --attn-dp-size greater than 1 or --enable-dp-attention with --dp-size greater than 1")


def apply_official_defaults(argv, original):
    # exec keeps the PID and makes loader and device defaults visible from
    # process creation. Consume the marker before SGLang spawns any workers.
    marker = "_HCU_GLM53_REEXEC_PID"
    if os.environ.pop(marker, None) == str(os.getpid()):
        return
    option_end = argv.index("--") if "--" in argv else len(argv)
    options = argv[:option_end]
    if "--help" in options or "-h" in options:
        return
    args = parse_options(argv)
    config = hcu_config.load()
    settings = config["hosts"].get("sglang", {})
    configured = {**config["overrides"], **settings.get("env", {})}
    family = None
    plugins = os.environ.get("SGLANG_PLUGINS", configured.get("SGLANG_PLUGINS"))
    hcu_allowed = plugins is None or "hcu" in {p.strip() for p in str(plugins).split(",")}
    if hcu_allowed and args.model_path and (args.model_path / "config.json").is_file():
        family = checkpoint_family(args.model_path)
    preset, _ = hcu_env.resolve("HCU_CONFIG")
    role = None
    if preset.startswith("builtin:glm53-"):
        # The loader resolves exact legacy aliases to the canonical recipe.
        stem = Path(config["path"]).stem
        for candidate_family in ("flash-fp8", "fp8", "w4a8"):
            prefix = f"glm53-{candidate_family}-"
            if stem.startswith(prefix):
                expected_family = candidate_family
                role = stem.removeprefix(prefix)
                break
        else:
            raise SystemExit(f"{preset} has an unsupported launch family")
        if family != expected_family:
            raise SystemExit(f"{preset} requires a local GLM-5.3 {expected_family} checkpoint and HCU plugin")
        validate_role(preset, role, args)
    elif (family in ("fp8", "flash-fp8") and not preset.startswith("builtin:")
          and "SGLANG_USE_FP8_W8A8_MOE" in settings.get("env", {})):
        if args.disaggregation_mode in ("prefill", "decode"):
            role = args.disaggregation_mode
        elif attention_dp_size(args) > 1:
            role = "ifb-dp"
        elif args.enable_prefill_cp:
            role = "ifb-cp"
    env, sources = resolve_environment(args, family, os.environ, configured, LAUNCH_ENV_KEYS, role=role)
    if family == "w4a8" and env["HCU_W4A8_MOE"] != "native":
        raise SystemExit("GLM-5.3 W4A8 requires native MoE; check HCU_W4A8_MOE")
    if sources:
        # a launch-time env decision is service-level state: printed once per
        # service, stamped, through the adapter logger (never a bare print)
        logging.getLogger("hcu.adapter").warning(
            "HCU SGLang env: " + " ".join(
                f"{key}={env[key]}({source})" for key, source in sorted(sources.items())
            ), extra={"once_per_service": True},
        )
    # SGLang v0.5.22's YAML merger only recognizes a standalone --config.
    server_argv = []
    for arg in options:
        if arg.startswith("--config="):
            server_argv.extend(arg.split("=", 1))
        else:
            server_argv.append(arg)
    if env != os.environ or len(server_argv) != option_end:
        env[marker] = str(os.getpid())
        prefix = original[1:len(original) - len(argv)]
        os.execve(sys.executable, [sys.executable, *prefix, *server_argv, *argv[option_end:]], env)
