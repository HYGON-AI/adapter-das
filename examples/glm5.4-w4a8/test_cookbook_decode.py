# SPDX-License-Identifier: Apache-2.0
"""CLI and profile isolation for the published GLM-5.4 DP8 service."""
import shlex
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from hcu_adapter.features.glm54.hs_profile import history_stride, tuned_bench
from hcu_adapter.features.glm54.serving import configure_decode_mtp, configure_serving, native_widths


@pytest.mark.parametrize("doc,heading", [
    ("README.md", "## DP8EP8 在线 Decode"),
    ("DECODE.md", "## DP8EP8 online Decode"),
])
def test_documented_argv(doc, heading):
    section = Path(__file__).with_name(doc).read_text().split(heading, 1)[1]
    command = section.split("```bash\n", 1)[1].split("```", 1)[0]
    assert shlex.split(command.replace("\\\n", "")) == [
        "vllm", "serve", "$MODEL", "--served-model-name", "glm54", "--api-server-count", "1",
        "--data-parallel-size", "8", "--enable-expert-parallel", "--max-model-len", "148480",
        "--max-num-seqs", "16", "--max-num-batched-tokens", "512", "--enable-prompt-tokens-details",
        "--gpu-memory-utilization", "0.8", "--load-format", "glm54_ipc",
    ]


def service():
    return NS(load_config=NS(load_format="glm54_ipc"), speculative_config=None,
              kv_transfer_config=None, additional_config={}, parallel_config=NS(use_ubatching=False),
              cache_config=NS(enable_prefix_caching=True, kv_cache_memory_bytes=None),
              model_config=NS(max_model_len=148480),
              scheduler_config=NS(max_num_batched_tokens=512, max_num_seqs=16, async_scheduling=None),
              compilation_config=NS(mode=None, cudagraph_mode=None, cudagraph_capture_sizes=None,
                                    max_cudagraph_capture_size=None))


def test_real_defaults_are_idempotent():
    cfg = service()
    with patch("vllm.config.speculative.SpeculativeConfig") as spec:
        configure_decode_mtp(cfg)
        configure_decode_mtp(cfg)
        spec.assert_called_once_with(target_model_config=cfg.model_config,
                                     target_parallel_config=cfg.parallel_config,
                                     method="mtp", num_speculative_tokens=3,
                                     use_local_argmax_reduction=True)
        assert not tuned_bench(cfg)
        assert cfg.cache_config.enable_prefix_caching and not cfg.additional_config
        assert cfg.kv_transfer_config is None
        assert native_widths(16, True) == [4, 8, 16, 32, 64]


@pytest.mark.parametrize("field,value", [
    ("load_config.load_format", "glm54_ifb"), ("model_config.max_model_len", 8192),
    ("scheduler_config.max_num_seqs", 8), ("scheduler_config.max_num_batched_tokens", 256),
    ("cache_config.enable_prefix_caching", False),
    ("parallel_config.use_ubatching", True), ("kv_transfer_config", object()),
    ("speculative_config", object()), ("additional_config", {"glm54_hisparse": True}),
])
def test_no_implicit_profile_for_other_modes(field, value):
    cfg = service()
    parent, _, key = field.rpartition(".")
    setattr(getattr(cfg, parent) if parent else cfg, key, value)
    original = cfg.speculative_config
    configure_decode_mtp(cfg)
    assert cfg.speculative_config is original


@pytest.mark.parametrize("length,requests,step,enabled", [
    (148480, 16, 512, True),
    (8192, 16, 512, True),
    (148480, 4, 512, True),
    (148480, 16, 256, True),
    (8192, 4, 256, True),
    (148480, 16, 64, True),
    (148481, 16, 512, False),
    (148480, 8, 512, False),
    (148480, 16, 63, False),
    (148480, 16, 513, False),
])
def test_direct_mtp_tuning(length, requests, step, enabled):
    cfg = service()
    cfg.load_config.load_format = "glm54_direct"
    cfg.model_config.max_model_len = length
    cfg.scheduler_config.max_num_seqs = requests
    cfg.scheduler_config.max_num_batched_tokens = step
    with patch("vllm.config.speculative.SpeculativeConfig") as spec:
        configure_decode_mtp(cfg)
    if enabled:
        assert spec.call_args.kwargs["num_speculative_tokens"] == 3
        assert max(native_widths(requests, True)) == 4 * requests
    else:
        spec.assert_not_called()


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("length,requests,step,override", [
    (148480, 16, 512, None),
    (8192, 4, 256, None),
    (148480, 4, 512, None),
    (8192, 16, 512, None),
    (8192, 4, 256, 123),
])
def test_direct_mtp_memory_budget(explicit, length, requests, step, override):
    cfg = service()
    cfg.load_config.load_format = "glm54_direct"
    cfg.model_config.max_model_len = length
    cfg.scheduler_config.max_num_seqs = requests
    cfg.scheduler_config.max_num_batched_tokens = step
    cfg.cache_config.kv_cache_memory_bytes = override
    if explicit:
        cfg.speculative_config = NS(method="mtp", num_speculative_tokens=3)
    with patch("vllm.config.speculative.SpeculativeConfig", side_effect=NS) as spec:
        configure_decode_mtp(cfg)
    assert spec.call_count == (0 if explicit else 1)
    assert cfg.speculative_config.num_speculative_tokens == 3
    with patch.dict("os.environ"):
        configure_serving(cfg, pcp=False, ifb=False)
    assert max(cfg.compilation_config.cudagraph_capture_sizes) == 4 * requests
    assert cfg.cache_config.kv_cache_memory_bytes == (149504 * 107 * 640 if override is None else override)


@pytest.mark.parametrize("prefix,owners", [
    (4096, 16), (65536, 12), (131072, 8), (147456, 8),
])
def test_bench_profile_requires_explicit_connector(prefix, owners):
    cfg = service()
    cfg.cache_config.enable_prefix_caching = False
    cfg.model_config.max_model_len = prefix + 1024
    cfg.scheduler_config.max_num_seqs = owners
    cfg.speculative_config = NS(num_speculative_tokens=3)
    cfg.additional_config = dict(glm54_hisparse=True, glm54_hs_fast=True,
                                 glm54_hs_wide=True, glm54_hs_radix=True)
    assert not tuned_bench(cfg)
    cfg.kv_transfer_config = NS(kv_connector="Glm54DecodeBenchConnector",
                               kv_connector_module_path="hcu_adapter.features.glm54.decode_bench")
    assert tuned_bench(cfg)
    assert history_stride(cfg.model_config.max_model_len) == prefix
    assert max(native_widths(owners, True, True)) == owners * 4


def test_consumer_reuses_private_producer(tmp_path, monkeypatch):
    from hcu_adapter.features.glm54.ipc_loader import GlmIpcLoader

    tmp_path.chmod(0o700)
    monkeypatch.setenv("GLM54_IPC_DIR", str(tmp_path))
    loader = GlmIpcLoader(NS(model_loader_extra_config={}))
    assert loader.socket_dir == str(tmp_path)
    assert not loader.fallback and loader.mode == "zero_copy"
    with pytest.raises(ValueError, match="fallback"):
        GlmIpcLoader(NS(model_loader_extra_config={"fallback": True}))
    with pytest.raises(ValueError, match="zero-copy"):
        GlmIpcLoader(NS(model_loader_extra_config={"mode": "copy"}))
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError, match="0700"):
        GlmIpcLoader(NS(model_loader_extra_config={}))


def test_real_mtp_memory_budget():
    cfg = service()
    cfg.speculative_config = NS(num_speculative_tokens=3)
    configure_serving(cfg, pcp=False, ifb=False)
    assert cfg.cache_config.kv_cache_memory_bytes // (107 * 640) == 149504
    cfg.cache_config.kv_cache_memory_bytes = 123
    configure_serving(cfg, pcp=False, ifb=False)
    assert cfg.cache_config.kv_cache_memory_bytes == 123


def test_decode_history_tile_preserves_cp_default():
    from hcu_adapter.features.glm54.native_dp import LocalPrompt
    from hcu_adapter.features.glm54.pcp_forward import PCPForward

    assert LocalPrompt.history_tile == 2048
    assert PCPForward.history_tile == 4096
