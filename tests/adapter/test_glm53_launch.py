# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hcu_adapter import glm53_launch, hcu_config
from hcu_adapter.glm53_env_rules import LAUNCH_ENV_KEYS


PRESETS = [
    ("fp8-prefill", "--disaggregation-mode prefill"),
    ("fp8-decode", "--disaggregation-mode decode"),
    ("fp8-ifb-cp", "--enable-prefill-cp --attn-cp-size 8"),
    ("fp8-ifb-dp", "--attn-dp-size 8"),
    ("flash-fp8-prefill", "--disaggregation-mode prefill"),
    ("flash-fp8-decode", "--disaggregation-mode decode"),
    ("flash-fp8-ifb-dp", "--attn-dp-size 8"),
    ("w4a8-prefill", "--disaggregation-mode prefill"),
    ("w4a8-decode", "--disaggregation-mode decode"),
    ("w4a8-supernode-prefill", "--disaggregation-mode prefill"),
    ("w4a8-supernode-decode", "--disaggregation-mode decode"),
    ("w4a8-8gpu-prefill", "--disaggregation-mode prefill"),
    ("w4a8-8gpu-decode", "--disaggregation-mode decode"),
    ("w4a8-ifb", ""),
]
SITE_KEYS = set("""
HIP_VISIBLE_DEVICES NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_DISABLE NCCL_IB_GID_INDEX
NCCL_NET_PLUGIN NCCL_PLUGIN_P2P ROCSHMEM_IB_GID_INDEX MC_GID_INDEX MC_TE_FILTERS
MC_ALLOWED_IBV_DEVICES HIPBLASLT_TUNING_OVERRIDE_FILE ROCBLAS_TENSILE_LIBPATH
""".split())


@pytest.fixture
def launch(tmp_path, monkeypatch):
    for key in LAUNCH_ENV_KEYS | {"_HCU_GLM53_REEXEC_PID"}:
        monkeypatch.delenv(key, raising=False)
    calls = []
    monkeypatch.setattr(os, "execve", lambda *args: calls.append(args))

    def run(preset, options="", *, local=True, config=None, model_flag="--model-path"):
        model = tmp_path / "model"
        if local:
            model.mkdir(exist_ok=True)
            if preset.startswith("flash-fp8-"):
                cfg = {
                    "model_type": "glm5_next_text",
                    "hidden_size": 4096,
                    "n_routed_experts": 288,
                    "quantization_config": {
                        "quant_method": "compressed-tensors",
                        "config_groups": {
                            "experts": {
                                "targets": ["Linear"],
                                "weights": {"num_bits": 8, "type": "float", "strategy": "channel"},
                                "input_activations": {
                                    "num_bits": 8,
                                    "type": "float",
                                    "strategy": "token",
                                    "dynamic": True,
                                },
                            },
                        },
                    },
                }
            else:
                fp8 = preset.startswith("fp8-")
                dtype = "float" if fp8 else "int"
                cfg = {
                    "model_type": "glm_moe_dsa",
                    "hidden_size": 6144,
                    "num_hidden_layers": 78,
                    "n_routed_experts": 256,
                    "quantization_config": {
                        "quant_method": "compressed-tensors",
                        "config_groups": {
                            "experts": {
                                "targets": ["re:.*experts.*"],
                                "weights": {"num_bits": 8 if fp8 else 4, "type": dtype, "strategy": "channel"},
                                "input_activations": {"num_bits": 8, "type": dtype, "strategy": "token", "dynamic": True},
                            },
                        },
                    },
                }
            (model / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        monkeypatch.setenv("HCU_CONFIG", str(config) if config else f"builtin:glm53-{preset}.yaml")
        monkeypatch.setattr(hcu_config, "_STATE", {"loaded": False})
        model_args = [model_flag, str(model)] if model_flag else [str(model)]
        args = [*model_args, *options.split()]
        entry = ["-m", "sglang.launch_server"] if model_flag else ["sglang", "serve"]
        glm53_launch.apply_official_defaults(args, [sys.executable, *entry, *args])
        return calls.pop()[2]

    return run


def test_glm53_preset_files():
    directory = Path(glm53_launch.__file__).with_name("launch_configs")
    assert {path.name for path in directory.glob("glm53-*.yaml")} == {
        f"glm53-{preset}.yaml" for preset, _ in PRESETS
    }


@pytest.mark.parametrize("preset,options", PRESETS)
def test_glm53_preset_loads_without_site_settings(launch, preset, options):
    import yaml

    builtin = Path(glm53_launch.__file__).with_name("launch_configs") / f"glm53-{preset}.yaml"
    configured = yaml.safe_load(builtin.read_text(encoding="utf-8"))["hosts"]["sglang"]["env"]
    assert set(configured) <= LAUNCH_ENV_KEYS
    env = launch(preset, options)
    assert env["SGLANG_USE_LIGHTOP"] == "1"
    assert SITE_KEYS.isdisjoint(env)
    for key, value in configured.items():
        assert env[key] == str(value)
    if preset.startswith("w4a8-"):
        assert env["HCU_W4A8_MOE"] == "native"
        assert "SGLANG_GLM_HCU_GEMM" not in env
    if preset == "w4a8-supernode-prefill":
        assert "SGLANG_DSA_HCU_INT8_INDEX_K_CACHE" not in env
        assert env["MEGAMOE_DCU_PEER_MEMORY"] == "fabric"
        assert env["SGLANG_HCU_MEGA_MOE_RUNTIME"] == "megamoe"
        assert env["SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE"] == "0"
        assert env["SGLANG_PREFILL_SKIP_INTERMEDIATE_LM_HEAD"] == "1"
        assert env["SGLANG_GLM_DRAFT_PREFILL_TAIL_ROWS"] == "1"
        assert env["SGLANG_DISAGG_STREAM_DSA_INDEX_K"] == "1"
        assert env["SGLANG_DISAGG_CP0_ONLY_AUX"] == "1"
        assert env["SGLANG_ENABLE_CP_V2"] == "1"
        assert env["SGLANG_HCU_USE_LIGHTOP_ROPE"] == "1"
        assert env["SGLANG_HCU_GLM_CT_BF16_ROUTER"] == "1"
    elif preset == "w4a8-supernode-decode":
        assert "SGLANG_DSA_HCU_INT8_INDEX_K_CACHE" not in env
        assert "LIGHTOP_SPARSE_MQA_GROUP6_ROWS_PER_CTA" not in env
        assert env["LIGHTOP_GFX938_DECODE_OPT"] == "1"
        assert env["DEEPEP_ENABLE_LL_LAYERED_OPT"] == "0"
        assert env["ROCSHMEM_IPC_MNVL"] == "1"
        assert env["ROCSHMEM_IPC_MNVL_NPES"] == "32"
        assert env["SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE"] == "0"
        assert env["SGLANG_LIGHTOP_MLA_KV_FUSED"] == "1"
        assert env["SGLANG_LIGHTOP_FUSION_PHASES"] == "verify,draft_decode,draft_extend"
        assert env["SGLANG_GLM_INT8_NORM_QUANT"] == "1"
        assert env["SGLANG_GLM_INT8_SILU_QUANT"] == "1"
        assert env["SGLANG_HCU_USE_LIGHTOP_ROPE"] == "1"
    elif preset == "w4a8-8gpu-prefill":
        assert "SGLANG_DSA_HCU_INT8_INDEX_K_CACHE" not in env
        assert env["MEGAMOE_DCU_PEER_MEMORY"] == "ipc"
        assert env["SGLANG_HCU_MEGA_MOE_RUNTIME"] == "megamoe"
        assert env["SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE"] == "0"
        assert env["SGLANG_PREFILL_SKIP_INTERMEDIATE_LM_HEAD"] == "1"
        assert env["SGLANG_GLM_DRAFT_PREFILL_TAIL_ROWS"] == "1"
        assert env["SGLANG_DISAGG_STREAM_DSA_INDEX_K"] == "1"
        assert env["SGLANG_DISAGG_CP0_ONLY_AUX"] == "1"
        assert env["SGLANG_ENABLE_CP_V2"] == "1"
        assert env["SGLANG_HCU_USE_LIGHTOP_ROPE"] == "1"
        assert env["SGLANG_HCU_GLM_CT_BF16_ROUTER"] == "1"
    elif preset == "w4a8-8gpu-decode":
        assert "SGLANG_DSA_HCU_INT8_INDEX_K_CACHE" not in env
        assert "LIGHTOP_SPARSE_MQA_GROUP6_ROWS_PER_CTA" not in env
        assert "ROCSHMEM_IPC_MNVL_NPES" not in env
        assert "ROCSHMEM_GDA_PROVIDER" not in env
        assert env["LIGHTOP_GFX938_DECODE_OPT"] == "1"
        assert env["DEEPEP_ENABLE_LL_LAYERED_OPT"] == "1"
        assert env["ROCSHMEM_BACKEND"] == "gda"
        assert env["ROCSHMEM_IPC_MNVL"] == "0"
        assert env["SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE"] == "0"
        assert env["SGLANG_LIGHTOP_MLA_KV_FUSED"] == "1"
        assert env["SGLANG_LIGHTOP_FUSION_PHASES"] == "verify,draft_decode,draft_extend"
        assert env["SGLANG_GLM_INT8_NORM_QUANT"] == "1"
        assert env["SGLANG_GLM_INT8_SILU_QUANT"] == "1"
        assert env["SGLANG_HCU_USE_LIGHTOP_ROPE"] == "1"
    elif preset in ("w4a8-prefill", "w4a8-decode"):
        assert "LIGHTOP_GFX938_DECODE_OPT" not in env
        assert env["SGLANG_DSA_HCU_INT8_INDEX_K_CACHE"] == "1"
        assert env["SGLANG_OPT_USE_TOPK_V2"] == "0"


@pytest.mark.parametrize("preset,options,error", [
    ("fp8-prefill", "", "requires --disaggregation-mode prefill"),
    ("w4a8-supernode-prefill", "", "requires --disaggregation-mode prefill"),
    ("w4a8-supernode-prefill", "--disaggregation-mode decode", "requires --disaggregation-mode prefill"),
    ("w4a8-supernode-decode", "--disaggregation-mode prefill", "requires --disaggregation-mode decode"),
    ("w4a8-8gpu-prefill", "", "requires --disaggregation-mode prefill"),
    ("w4a8-8gpu-prefill", "--disaggregation-mode decode", "requires --disaggregation-mode prefill"),
    ("w4a8-8gpu-decode", "", "requires --disaggregation-mode decode"),
    ("w4a8-8gpu-decode", "--disaggregation-mode prefill", "requires --disaggregation-mode decode"),
    ("w4a8-decode", "--disaggregation-mode prefill", "requires --disaggregation-mode decode"),
    ("w4a8-ifb", "--disaggregation-mode decode", "requires IFB mode"),
    ("fp8-ifb-cp", "--attn-cp-size 8", "requires --enable-prefill-cp"),
    ("fp8-ifb-cp", "--enable-prefill-cp", "requires --enable-prefill-cp"),
    ("fp8-ifb-cp", "--enable-prefill-cp --attn-cp-size 8 --attn-dp-size 2", "does not support attention DP or DCP"),
    ("fp8-ifb-cp", "--enable-prefill-cp --tp-size 8 --dp-size 2", "does not support attention DP or DCP"),
    ("fp8-ifb-cp", "--enable-prefill-cp --attn-cp-size 8 --dcp-size 4", "does not support attention DP or DCP"),
    ("fp8-ifb-dp", "--dp-size 8", "requires --attn-dp-size"),
    ("fp8-ifb-dp", "--enable-dp-attention", "requires --attn-dp-size"),
    ("flash-fp8-prefill", "", "requires --disaggregation-mode prefill"),
    ("flash-fp8-decode", "--disaggregation-mode prefill", "requires --disaggregation-mode decode"),
    ("flash-fp8-ifb-dp", "--disaggregation-mode decode", "requires IFB mode"),
    ("flash-fp8-ifb-dp", "--dp-size 8", "requires --attn-dp-size"),
])
def test_glm53_rejects_wrong_role(launch, preset, options, error):
    with pytest.raises(SystemExit, match=error):
        launch(preset, options)


@pytest.mark.parametrize("preset,options,expected_family", [
    ("fp8-ifb-dp", "--attn-dp-size 8", "fp8"),
    ("flash-fp8-ifb-dp", "--attn-dp-size 8", "flash-fp8"),
])
def test_glm53_requires_local_weights(launch, preset, options, expected_family):
    with pytest.raises(SystemExit, match=f"requires a local GLM-5.3 {expected_family} checkpoint"):
        launch(preset, options, local=False)


@pytest.mark.parametrize("model_flag", ["--model", None], ids=["model-alias", "serve-positional"])
def test_glm53_ifb_cp_infers_width_from_tp(launch, model_flag):
    env = launch("fp8-ifb-cp", "--enable-prefill-cp --cp-strategy interleave --tp-size 8", model_flag=model_flag)
    assert env["SGLANG_ENABLE_CP_V2"] == "1"


@pytest.mark.parametrize("model_type", [("--model-type", "llm"), ("--model-type=llm",)])
def test_positional_model_after_model_type(model_type, tmp_path):
    server = tmp_path / "server.yaml"
    server.write_text("pp-size: 2\n", encoding="utf-8")
    args = glm53_launch.parse_options([*model_type, "/tmp/m", "--config", str(server)])
    assert args.model_path == Path("/tmp/m")
    assert args.pp_size == 2


@pytest.mark.parametrize("separator", [" ", "="], ids=["separate", "equals"])
def test_sglang_config_supplies_pd_options(launch, tmp_path, monkeypatch, separator):
    server = tmp_path / "server.yaml"
    server.write_text("""\
disaggregation-mode: prefill
pp-size: 2
disaggregation-transfer-backend: mooncake
disaggregation-ib-device: shca_0
moe-a2a-backend: deepep
ep-size: 8
""", encoding="utf-8")
    monkeypatch.setenv("NCCL_IB_HCA", "shca_1")
    option = f"--config{separator}{server}"
    execve = os.execve

    def check_forwarded_config(executable, argv, env):
        assert argv[argv.index("--config") + 1] == str(server)
        execve(executable, argv, env)

    monkeypatch.setattr(os, "execve", check_forwarded_config)
    env = launch("fp8-prefill", option)
    assert env["SGLANG_HCU_GLM_CT_BF16_ROUTER"] == "1"
    assert env["MC_TE_FILTERS"] == env["MC_ALLOWED_IBV_DEVICES"] == "shca_0"
    assert env["ROCSHMEM_ALLOWED_IBV_DEVICES"] == "shca_1"
    env = launch("fp8-prefill", f"--pp-size 1 {option}")
    assert env["SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD"] == "1"
    with pytest.raises(SystemExit, match="requires --disaggregation-mode prefill"):
        launch("fp8-prefill", f"{option} --disaggregation-mode decode")


@pytest.mark.parametrize("options", [("--config",), ("--config=",)])
def test_sglang_config_requires_a_value(options, capsys):
    with pytest.raises(SystemExit) as exc:
        glm53_launch.parse_options(options)
    assert exc.value.code == 2
    assert "--config" in capsys.readouterr().err


@pytest.mark.parametrize("separator", [" ", "="], ids=["separate", "equals"])
def test_sglang_config_reports_missing_file(tmp_path, capsys, separator):
    server = tmp_path / "missing.yaml"
    with pytest.raises(SystemExit) as exc:
        glm53_launch.parse_options(f"--config{separator}{server}".split())
    assert exc.value.code == 2
    assert f"config file not found: {server}" in capsys.readouterr().err


def test_sglang_config_ignores_options_after_separator(tmp_path):
    server = tmp_path / "server.yaml"
    server.write_text("pp-size: 2\n", encoding="utf-8")
    args = glm53_launch.parse_options(["--", "--config", str(server), f"--config={server}"])
    assert args.config is None
    assert args.pp_size == 1

    args = glm53_launch.parse_options([f"--config={server}", "--", "--config=missing.yaml"])
    assert args.pp_size == 2


def test_sglang_config_supplies_ifb_parallel_options(launch, tmp_path):
    server = tmp_path / "server.yaml"
    server.write_text("attn-dp-size: 2\ndcp-size: 4\n", encoding="utf-8")
    assert launch("fp8-ifb-dp", f"--config {server}")["SGLANG_DSA_FUSE_TOPK"] == "0"
    assert launch("fp8-ifb-dp", f"--config {server} --dcp-size 1")["SGLANG_DSA_FUSE_TOPK"] == "1"

    server.write_text("enable-prefill-cp: true\ntp-size: 8\nattn-cp-size: 1\n", encoding="utf-8")
    assert launch("fp8-ifb-cp", f"--config {server}")["SGLANG_ENABLE_CP_V2"] == "1"


@pytest.mark.parametrize("preset,options,key,value", [
    ("fp8-prefill", "--disaggregation-mode prefill", "SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD", "1"),
    ("fp8-prefill", "--disaggregation-mode prefill --pp-size 2", "SGLANG_HCU_GLM_CT_BF16_ROUTER", "1"),
    ("fp8-ifb-dp", "--attn-dp-size 8", "SGLANG_DSA_FUSE_TOPK", "1"),
    ("fp8-ifb-dp", "--attn-dp-size 2 --dcp-size 4", "SGLANG_DSA_FUSE_TOPK", "0"),
])
def test_copied_fp8_presets_keep_automatic_environment(launch, tmp_path, monkeypatch, preset, options, key, value):
    import yaml

    builtin = Path(glm53_launch.__file__).with_name("launch_configs") / f"glm53-{preset}.yaml"
    custom = tmp_path / "custom.yaml"
    custom.write_bytes(builtin.read_bytes())
    expected = launch(preset, options)
    expected["HCU_CONFIG"] = str(custom)
    assert launch(preset, options, config=custom) == expected
    assert expected[key] == value

    settings = yaml.safe_load(custom.read_text(encoding="utf-8"))
    override = "0" if value == "1" else "1"
    settings["hosts"]["sglang"]["env"][key] = override
    custom.write_text(yaml.safe_dump(settings), encoding="utf-8")
    assert launch(preset, options, config=custom)[key] == override
    monkeypatch.setenv(key, value)
    assert launch(preset, options, config=custom)[key] == value


def test_dcp_topk_and_explicit_override(launch, monkeypatch):
    options = "--disaggregation-mode null --attn-dp-size=2 --dcp-size=4"
    assert launch("fp8-ifb-dp", options)["SGLANG_DSA_FUSE_TOPK"] == "0"
    assert launch("fp8-ifb-dp", "--dp-size 8 --enable-dp-attention")["SGLANG_DSA_FUSE_TOPK"] == "1"
    monkeypatch.setenv("SGLANG_DSA_FUSE_TOPK", "1")
    assert launch("fp8-ifb-dp", options)["SGLANG_DSA_FUSE_TOPK"] == "1"


def test_example_config_does_not_apply_fp8_prefill_recipe(launch, monkeypatch):
    example = Path(glm53_launch.__file__).resolve().parents[1] / "hcu_adapter.example.yaml"
    monkeypatch.setenv("NCCL_SOCKET_IFNAME", "ib0")
    options = "--disaggregation-mode prefill --pp-size 1"
    env = launch("fp8-prefill", options, config=example)
    assert "SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD" not in env
    assert "SGLANG_DSA_FUSE_TOPK" not in env

    monkeypatch.setenv("SGLANG_DSA_FUSE_TOPK", "0")
    env = launch("fp8-prefill", options, config=example)
    assert "SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD" not in env
    assert env["SGLANG_DSA_FUSE_TOPK"] == "0"


def test_fp8_prefill_transport_and_pipeline_defaults(launch, monkeypatch):
    options = ("--disaggregation-mode prefill --disaggregation-transfer-backend mooncake "
               "--disaggregation-ib-device shca_0,shca_1")
    pp1 = launch("fp8-prefill", options)
    assert pp1["MC_TE_FILTERS"] == pp1["MC_ALLOWED_IBV_DEVICES"] == "shca_0,shca_1"
    assert pp1["SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD"] == pp1["SGLANG_DSA_FUSE_TOPK"] == "1"
    assert "SGLANG_HCU_GLM_CT_BF16_ROUTER" not in pp1

    monkeypatch.setenv("MC_ALLOWED_IBV_DEVICES", "shca_1")
    pp2 = launch("fp8-prefill", options + " --pp-size 2")
    assert pp2["MC_TE_FILTERS"] == "shca_0,shca_1"
    assert pp2["MC_ALLOWED_IBV_DEVICES"] == "shca_1"
    assert pp2["SGLANG_HCU_GLM_CT_BF16_ROUTER"] == pp2["MC_ENABLE_DEST_DEVICE_AFFINITY"] == "1"
    assert "SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD" not in pp2
    assert "SGLANG_DSA_FUSE_TOPK" not in pp2


@pytest.mark.parametrize("old,new,options", [
    ("fp8-prefill-cp8", "fp8-prefill", "--disaggregation-mode prefill"),
    ("fp8-prefill-pp2-cp8-ep8", "fp8-prefill", "--disaggregation-mode prefill --pp-size 2"),
    ("w4a8-prefill-pp2-cp8-ep8", "w4a8-prefill", "--disaggregation-mode prefill --pp-size 2"),
    ("fp8-decode-dp32-ep32-vp4", "fp8-decode", "--disaggregation-mode decode --attn-dp-size 32 --ep-size 32"),
    ("fp8-ifb-cp8", "fp8-ifb-cp", "--enable-prefill-cp --attn-cp-size 8"),
    ("fp8-ifb-cp8-ep8", "fp8-ifb-cp", "--enable-prefill-cp --attn-cp-size 8 --ep-size 8"),
    ("fp8-ifb-dp8", "fp8-ifb-dp", "--attn-dp-size 8"),
    ("fp8-ifb-dcp4", "fp8-ifb-dp", "--attn-dp-size 2"),
    ("w4a8-ifb-tp8", "w4a8-ifb", ""),
])
def test_old_glm53_builtin_names(launch, caplog, old, new, options):
    env = launch(old, options)
    assert Path(hcu_config.path()).name == f"glm53-{new}.yaml"
    assert f"builtin:glm53-{old}.yaml is deprecated; use builtin:glm53-{new}.yaml" in caplog.text
    if old == "fp8-ifb-dcp4":
        assert env["SGLANG_DSA_FUSE_TOPK"] == "0"

    role = new.split("-", 1)[1]
    for mode in ("prefill", "decode"):
        if role != mode:
            error = "requires IFB mode" if role.startswith("ifb") else f"requires --disaggregation-mode {role}"
            with pytest.raises(SystemExit, match=error):
                launch(old, f"{options} --disaggregation-mode {mode}")
    if role in ("prefill", "decode"):
        with pytest.raises(SystemExit, match=f"requires --disaggregation-mode {role}"):
            launch(old)
    elif role == "ifb-cp":
        with pytest.raises(SystemExit, match="requires --enable-prefill-cp"):
            launch(old)
    elif role == "ifb-dp":
        with pytest.raises(SystemExit, match="requires --attn-dp-size"):
            launch(old)


def test_unknown_topology_suffix_is_not_a_builtin(launch):
    with pytest.raises(hcu_config.HcuConfigError, match="Missing built-in launch config"):
        launch("fp8-prefill-unknown", "--disaggregation-mode prefill")


@pytest.mark.parametrize("old,new", [
    ("fp8-prefill-pp2-cp8-ep8", "fp8-prefill"),
    ("fp8-decode-dp32-ep32-vp4", "fp8-decode"),
])
def test_legacy_glm53_builtin_loads_during_bootstrap(old, new):
    env = dict(os.environ, HCU_ADAPTER_HOST="none", HCU_CONFIG=f"builtin:glm53-{old}.yaml")
    env.pop("HCU_ADAPTER_LOG", None)
    result = subprocess.run(
        [sys.executable, "-c", "from hcu_adapter import hcu_config; print(hcu_config.path())"],
        cwd=Path(glm53_launch.__file__).resolve().parents[1],
        env=env, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()).name == f"glm53-{new}.yaml"


def test_custom_config_uses_launch_options_instead_of_filename(launch, tmp_path):
    builtin = Path(glm53_launch.__file__).with_name("launch_configs") / "glm53-fp8-decode.yaml"
    custom = tmp_path / "glm53-fp8-prefill-pp2-cp8-ep8.yaml"
    custom.write_bytes(builtin.read_bytes())
    options = "--disaggregation-mode decode"
    expected = launch("fp8-decode", options)
    expected["HCU_CONFIG"] = str(custom)
    assert launch("fp8-decode", options, config=custom) == expected


@pytest.mark.parametrize("model_type,nested", [
    ("glm5_next_text", False),
    ("glm5_next", False),
    ("glm5v_next", True),
])
def test_flash_fp8_checkpoint_family_variants(tmp_path, model_type, nested):
    quant = {
        "quant_method": "compressed-tensors",
        "config_groups": {
            "linear": {
                "targets": ["Linear"],
                "weights": {"num_bits": 8, "type": "float", "strategy": "channel"},
                "input_activations": {"num_bits": 8, "type": "float", "strategy": "token", "dynamic": True},
            },
        },
    }
    text = {"hidden_size": 4096, "n_routed_experts": 288}
    cfg = {"model_type": model_type, "text_config": text, "quantization_config": quant} if nested else {
        "model_type": model_type, **text, "quantization_config": quant,
    }
    model_dir = tmp_path / f"{model_type}-{nested}"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert glm53_launch.checkpoint_family(model_dir) == "flash-fp8"

    bad = dict(cfg)
    if nested:
        bad["text_config"] = {"hidden_size": 6144, "n_routed_experts": 256}
    else:
        bad["hidden_size"] = 6144
    (model_dir / "config.json").write_text(json.dumps(bad), encoding="utf-8")
    assert glm53_launch.checkpoint_family(model_dir) is None


def test_flash_fp8_prefill_and_decode_contracts(launch):
    pd_opts = "--disaggregation-transfer-backend mooncake --disaggregation-ib-device shca_0"
    prefill = launch("flash-fp8-prefill", f"--disaggregation-mode prefill {pd_opts}")
    assert prefill["MC_TE_FILTERS"] == prefill["MC_ALLOWED_IBV_DEVICES"] == "shca_0"
    assert prefill["SGLANG_KVALLOC_KERNEL"] == "1"
    assert prefill["SGLANG_DSA_KPOOL_LIGHTOP_TOPK"] == "1"
    assert "SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD" not in prefill
    assert "SGLANG_HCU_SPEC_ASYNC_SCHEDULING" not in prefill
    assert "ROCSHMEM_DISABLE_HDP_FLUSH" not in prefill

    decode = launch("flash-fp8-decode", f"--disaggregation-mode decode {pd_opts}")
    assert decode["MC_TE_FILTERS"] == decode["MC_ALLOWED_IBV_DEVICES"] == "shca_0"
    assert decode["SGLANG_KVALLOC_KERNEL"] == "0"
    assert decode["SGLANG_KDA_REPLAYSSM_DEFER_COMMIT"] == "1"
    assert decode["SGLANG_KDA_USE_TILELANG_VERIFY"] == "1"
    assert decode["SGLANG_DSA_HCU_USE_LIGHTOP_DECODE_GATHER"] == "1"
    assert decode["SGLANG_HCU_GLM5_FLASH_DRAFT_PROBABILITIES"] == "1"
    assert "SGLANG_HCU_SPEC_ASYNC_SCHEDULING" not in decode


def test_flash_fp8_copied_preset_ifb_dp_dcp(launch, tmp_path, monkeypatch):
    import yaml

    builtin = Path(glm53_launch.__file__).with_name("launch_configs") / "glm53-flash-fp8-ifb-dp.yaml"
    custom = tmp_path / "custom-flash-ifb-dp.yaml"
    custom.write_bytes(builtin.read_bytes())

    assert launch("flash-fp8-ifb-dp", "--attn-dp-size 2 --dcp-size 4", config=custom)["SGLANG_DSA_FUSE_TOPK"] == "0"
    assert launch("flash-fp8-ifb-dp", "--attn-dp-size 8 --dcp-size 1", config=custom)["SGLANG_DSA_FUSE_TOPK"] == "1"

    settings = yaml.safe_load(custom.read_text(encoding="utf-8"))
    settings["hosts"]["sglang"]["env"]["SGLANG_DSA_FUSE_TOPK"] = "1"
    custom.write_text(yaml.safe_dump(settings), encoding="utf-8")
    assert launch("flash-fp8-ifb-dp", "--attn-dp-size 2 --dcp-size 4", config=custom)["SGLANG_DSA_FUSE_TOPK"] == "1"
    monkeypatch.setenv("SGLANG_DSA_FUSE_TOPK", "0")
    assert launch("flash-fp8-ifb-dp", "--attn-dp-size 8", config=custom)["SGLANG_DSA_FUSE_TOPK"] == "0"
