# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for single-command CP8, DP8 and IFB startup on vLLM 0.33."""
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config.load import LoadConfig
from vllm.distributed import parallel_state
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.weight_cache.ipc_loader import IpcModelLoader

from hcu_adapter.features.glm54 import ifb_config, ifb_runner, ipc_loader, pcp
from hcu_adapter.features.glm54.engine import GlmLoopForConditionalGeneration
from hcu_adapter.features.glm54.serving import configure_decode_mtp


def config(fmt, cp):
    return NS(load_config=LoadConfig(load_format=fmt),
              device_config=NS(device="cpu"), speculative_config=None, kv_transfer_config=None,
              model_config=NS(model="checkpoint", dtype=torch.bfloat16, max_model_len=148480,
                              hf_config=NS(model_type="glm_loop")),
              scheduler_config=NS(max_num_seqs=16, max_num_batched_tokens=512),
              cache_config=NS(enable_prefix_caching=True, kv_cache_memory_bytes=None),
              parallel_config=NS(prefill_context_parallel_size=cp, data_parallel_size=8 if cp == 1 else 1,
                                 tensor_parallel_size=1, pipeline_parallel_size=1, enable_eplb=False,
                                 decode_context_parallel_size=1, enable_expert_parallel=True))


@pytest.mark.parametrize("fmt,cp", [("glm54_direct", 8), ("glm54_direct", 1), ("glm54_ifb_direct", 1)])
def test_direct_target(monkeypatch, fmt, cp):
    ipc_loader.install()
    cfg = config(fmt, cp)
    monkeypatch.setenv("GLM54_IPC_DIR", "invalid-for-ipc")
    loader = get_model_loader(cfg.load_config)
    assert not isinstance(loader, IpcModelLoader)
    assert loader.get_external_weight_memory(cfg) == 0
    assert pcp.matches(cfg) == (cp == 8)
    assert ifb_runner.matches(cfg) == (fmt == "glm54_ifb_direct")
    target = GlmLoopForConditionalGeneration.__new__(GlmLoopForConditionalGeneration)
    torch.nn.Module.__init__(target)
    target.text = NS(read=Mock())
    group = NS(world_size=8, rank_in_group=5)
    with (patch.object(parallel_state, "get_pcp_group" if cp == 8 else "get_dp_group", return_value=group),
          patch.object(loader, "create_model", return_value=target),
          patch("vllm.model_executor.model_loader.base_loader.process_weights_after_loading") as process,
          patch("vllm.model_executor.model_loader.base_loader.log_online_quantization_time"),
          patch("hcu_adapter.features.glm54.ifb.bind") as bind):
        assert loader.load_model(cfg, cfg.model_config) is target
        target.text.read.assert_called_once_with()
        process.assert_called_once_with(target, cfg.model_config, torch.device("cpu"))
        assert bind.called == (fmt == "glm54_ifb_direct")
        assert loader.consumer_rank == 5
        target.text.read.side_effect = FileNotFoundError("missing shard")
        with pytest.raises(FileNotFoundError, match="missing shard"):
            loader.load_model(cfg, cfg.model_config)
        assert target.text.read.call_count == 2


@pytest.mark.parametrize("fmt", ["glm54_direct", "glm54_ifb_direct"])
def test_direct_draft(fmt):
    ipc_loader.install()
    cfg = config(fmt, 1)
    draft = NS(model="checkpoint", hf_config=NS(architectures=[ifb_config.DRAFT_ARCH]))
    cfg.speculative_config = NS(method="mtp", num_speculative_tokens=3, draft_load_config=None,
                                draft_model_config=draft, target_model_config=cfg.model_config)
    loader = get_model_loader(cfg.load_config)
    with (patch.object(parallel_state, "get_dp_group", return_value=NS(world_size=8, rank_in_group=5)),
          patch("vllm.model_executor.model_loader.utils.initialize_model") as create,
          patch.object(loader, "load_weights") as read):
        loader.load_model(cfg, draft)
        create.return_value.read_prediction_layer.assert_called_once_with(cfg, "checkpoint")
        read.assert_not_called()
        draft.model = "wrong-checkpoint"
        with pytest.raises(ValueError, match="target checkpoint"):
            loader.load_model(cfg, draft)


def test_direct_formats_are_explicit():
    ipc_loader.install()
    for fmt in ("glm54_ipc", "glm54_ifb"):
        assert isinstance(get_model_loader(LoadConfig(load_format=fmt)), IpcModelLoader)
    with pytest.raises(ValueError, match="no model loader options"):
        get_model_loader(LoadConfig(load_format="glm54_direct", model_loader_extra_config={"fallback": True}))
    with patch("vllm.config.speculative.SpeculativeConfig") as spec:
        configure_decode_mtp(config("glm54_ifb_direct", 1))
        spec.assert_not_called()
        configure_decode_mtp(config("glm54_direct", 1))
        assert spec.call_args.kwargs["num_speculative_tokens"] == 3
