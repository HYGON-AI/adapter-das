# SPDX-License-Identifier: Apache-2.0
"""CLI and profile isolation for the published GLM-5.4 DP8 service."""
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from hcu_adapter.features.glm54.hs_profile import history_stride, tuned_bench
from hcu_adapter.features.glm54.serving import configure_decode_mtp, native_widths


@pytest.mark.parametrize("positional", [False, True])
def test_documented_argv(tmp_path, positional):
    vllm = tmp_path / "vllm"
    vllm.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    vllm.chmod(0o700)
    env = dict(PATH=f"{tmp_path}:{os.environ['PATH']}", MODEL="/path with spaces")
    cmd = Path(__file__).with_name("serve_decode.sh")
    path = "/override with spaces" if positional else env["MODEL"]
    argv = ["bash", cmd, path] if positional else ["bash", cmd]
    assert subprocess.check_output(argv, env=env, text=True).splitlines() == [
        "serve", path, "--served-model-name", "glm54", "--api-server-count", "1",
        "--data-parallel-size", "8", "--enable-expert-parallel", "--max-model-len", "148480",
        "--max-num-seqs", "16", "--max-num-batched-tokens", "512", "--enable-prompt-tokens-details",
        "--gpu-memory-utilization", "0.8", "--load-format", "glm54_ipc",
    ]


def test_launcher_rejects_ambiguous_or_missing_model():
    cmd = Path(__file__).with_name("serve_decode.sh")
    for args in ([], [""], ["/one", "/two"]):
        assert subprocess.run(["bash", cmd, *args], env={"PATH": os.environ["PATH"]}).returncode != 0


def service():
    return NS(load_config=NS(load_format="glm54_ipc"), speculative_config=None,
              kv_transfer_config=None, additional_config={}, parallel_config=NS(use_ubatching=False),
              cache_config=NS(enable_prefix_caching=True), model_config=NS(max_model_len=148480),
              scheduler_config=NS(max_num_batched_tokens=512, max_num_seqs=16))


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
    ("scheduler_config.max_num_seqs", 8), ("cache_config.enable_prefix_caching", False),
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
    from hcu_adapter.features.glm54.serving import configure_serving
    cfg = service()
    cfg.speculative_config = NS(num_speculative_tokens=3)
    cfg.scheduler_config.async_scheduling = False
    cfg.compilation_config = NS(mode=None, cudagraph_mode=None, cudagraph_capture_sizes=None,
                                max_cudagraph_capture_size=None)
    cfg.cache_config.kv_cache_memory_bytes = None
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
