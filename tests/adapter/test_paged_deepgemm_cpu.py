# SPDX-License-Identifier: Apache-2.0
"""Control plane checks for explicit DeepGEMM page64 scoring."""
import logging
import sys
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from hcu_adapter._base import Missing
from hcu_adapter.bridges import vllm_paged_mqa as api
from hcu_adapter.infra import registry
from hcu_adapter.kernels import vllm_paged_mqa_dtk as native


@pytest.mark.parametrize("requested", [None, "aiter", "deepgemm", "triton", "emu"])
@pytest.mark.parametrize("enabled", [False, True])
def test_selection(monkeypatch, requested, enabled):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1" if enabled else "0")
    monkeypatch.setenv("HCU_DISABLE_OPS", "")
    monkeypatch.setattr(registry, "_RECORDS", dict(registry._RECORDS))
    monkeypatch.setattr(registry, "_BOUND", dict(registry._BOUND))
    ops = {} if requested is None else {api.OP: requested}
    monkeypatch.setitem(api.hcu_config.load(), "ops", ops)
    expected = requested or "aiter"
    if not enabled and expected != "emu":
        expected = "triton"
    providers = {
        "aiter": (api.get_triton_paged_mqa_metadata, api.aiter_paged_mqa_logits),
        "deepgemm": (api.get_triton_paged_mqa_metadata, api.deepgemm_paged_mqa_logits),
        "triton": (api.get_triton_paged_mqa_metadata, api.triton_paged_mqa_logits),
        "emu": (api.get_paged_mqa_logits_metadata, api.fp8_fp4_paged_mqa_logits),
    }
    assert api.get_paged_mqa_provider() == providers[expected]
    assert registry.get(api.OP)["implementation"] == expected
    assert ops == ({} if requested is None else {api.OP: requested})
    if expected != "emu":
        assert providers[expected][0](None, 64, 80) is None
    monkeypatch.setenv("HCU_DISABLE_OPS", api.OP)
    with pytest.raises(NotImplementedError, match=api.OP):
        api.get_paged_mqa_provider()


@pytest.mark.parametrize("case", ["missing", "legacy", "stub", "wrong_plan", "wrong_score", "supported"])
def test_dtk_api(monkeypatch, case):
    def plan(lengths, block, units):
        raise AssertionError("premature schedule")

    def score(q, cache, weights, lengths, pages, meta, width, *, is_prefill=False):
        raise AssertionError("premature launch")

    mod = NS(get_paged_mqa_logits_metadata=plan, fp8_fp4_paged_mqa_logits=score)
    if case == "missing":
        mod = None
    elif case == "legacy":
        mod = NS(paged_mqa_logits=score)
    elif case == "stub":
        mod.get_paged_mqa_logits_metadata = Missing("plan", "deepgemm")
    elif case == "wrong_plan":
        mod.get_paged_mqa_logits_metadata = lambda: None
    elif case == "wrong_score":
        mod.fp8_fp4_paged_mqa_logits = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "deepgemm", mod)
    expected = (plan, score) if case == "supported" else None
    assert native._provider.__wrapped__() == expected


@pytest.mark.parametrize("pages,reason", [
    (1, "score width 128 exceeds page64 table capacity 64"),
    (2, "unsupported device, geometry or layout"),
])
def test_normal_decode_reports_core_fallback_once(monkeypatch, caplog, pages, reason):
    import torch

    logger = logging.getLogger("vllm.hcu")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(native, "_reported", set())
    caplog.set_level("INFO", logger="vllm.hcu")
    q = torch.empty(2, 4, 32, 128, dtype=torch.float8_e4m3fn)
    kv = torch.empty(4, 64, 1, 132, dtype=torch.uint8)
    w = torch.empty(8, 32, dtype=torch.float32)
    lengths = torch.zeros(2, 4, dtype=torch.int32)
    table = torch.empty(2, pages, dtype=torch.int32)
    for _ in range(2):
        assert native.try_decode(q, kv, w, lengths, table, 128) is None
    events = [m for m in caplog.messages if "HCU paged MQA" in m]
    assert len(events) == 1 and "keeping Core" in events[0]
    assert reason in events[0]
    assert "executed" not in events[0] and "tensor(" not in events[0]


@pytest.mark.parametrize("supported", [True, False])
def test_executed_and_fallback_are_distinct_from_configuration(monkeypatch, caplog, supported):
    import torch
    import hcu_adapter.kernels as kernels

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("HCU_DISABLE_OPS", "")
    monkeypatch.setattr(registry, "_RECORDS", dict(registry._RECORDS))
    monkeypatch.setattr(registry, "_BOUND", dict(registry._BOUND))
    monkeypatch.setitem(api.hcu_config.load(), "ops", {api.OP: "deepgemm"})
    monkeypatch.setattr(native, "_reported", set())
    # Core configures its own non-propagating logger in an installed process.
    logger = logging.getLogger("vllm.hcu")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)
    caplog.set_level("INFO", logger="vllm.hcu")
    _, score = api.get_paged_mqa_provider()
    assert registry.get(api.OP)["implementation"] == "deepgemm"

    # Simulate the CUDA dispatch boundary, but exercise real CPU page metadata.
    q = torch.empty(4, 1, 32, 128, dtype=torch.float8_e4m3fn)
    query = NS(shape=q.shape, dtype=q.dtype, is_cuda=True, device=q.device,
               contiguous=q.contiguous)
    value = torch.empty(4, 64, dtype=torch.float32)
    cache = torch.empty(4, 64, 1, 132, dtype=torch.uint8)
    weights = torch.ones(4, 32, dtype=torch.float32)
    lengths = torch.tensor([[0], [2], [45], [64]], dtype=torch.int32)
    table = torch.tensor([[-1], [3], [2], [1]], dtype=torch.int32)
    phase = "eager"
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: NS(multi_processor_count=80))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: phase == "capture")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: phase == "compile")
    monkeypatch.setattr(kernels, "mla_attention_emu", NS(
        _validate_fp32_paged_mqa=lambda *args: None), raising=False)
    monkeypatch.setattr(kernels, "vllm_paged_mqa_triton", NS(
        fp32_paged_mqa_logits=lambda *args, **kwargs: "fallback"), raising=False)
    monkeypatch.setitem(sys.modules, "hcu_adapter.kernels._paged_mqa_mask_triton",
                        NS(owned_logits_mask=lambda result, lengths: result))
    launch = MagicMock(return_value=value)
    monkeypatch.setattr(native, "_supported", lambda *args: admitted)
    monkeypatch.setattr(native, "_provider", lambda: provider)

    def run():
        return score((query, None), cache, weights, lengths, table, None, 64)

    def records():
        return [msg for msg in caplog.messages if "HCU paged MQA" in msg]

    admitted, provider = True, (lambda *args: None, launch)
    launch.side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        run()
    launch.side_effect = None
    for phase in ("compile", "capture", "suppressed", "eager", "eager"):
        logger.setLevel(logging.WARNING if phase == "suppressed" else logging.INFO)
        admitted, provider = supported, None
        assert run() == "fallback"
        admitted, provider = True, (lambda *args: None, launch)
        assert run() is value
        if phase != "eager":
            assert not records()
    fallback, execution = records()
    assert "triton" in fallback and ("ABI" if supported else "unsupported") in fallback
    assert "executed deepgemm.fp8_fp4_paged_mqa_logits" in execution
    assert launch.call_args.args[3].tolist() == [[1], [2], [45], [64]]
    assert launch.call_args.args[4].tolist() == [[0], [3], [2], [1]]
    assert registry.get(api.OP)["implementation"] == "deepgemm"
