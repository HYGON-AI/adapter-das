# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise DTK paged MQA on signed, row-major FP8 pages with FP32 scale tails."""

import pytest
import torch


def _fill(buffers, step, steps=1):
    q, cache, weights, lengths, table = buffers
    pages, heads = cache.shape[0], q.shape[2]
    gen = torch.Generator().manual_seed(1936 + step)
    # Dyadic inputs are exact in E4M3FN. Keep the originals on CPU for the
    # reference, independent of the page encoding and the device reader.
    query = torch.randint(-3, 4, q.shape, generator=gen).float() / 4
    keys = torch.randint(-3, 4, (pages, 64, 128), generator=gen).float() / 4
    scales = torch.randint(1, 16, (pages, 64), generator=gen).float() / 16
    w = torch.randint(-8, 9, (16, heads), generator=gen).float() / 16
    lens = torch.tensor([0, 1, 7, 31, 63, 64, 65, 99, 127, 128, 129, 255, 256, 449, 511, 512],
                        dtype=torch.int32).roll(3 * step)
    ids = torch.stack([torch.randperm(pages, generator=gen)[:8] for _ in range(16 // steps)])
    ids[(lens.view(-1, steps) == 0).all(1)] = -1
    table.copy_(ids.int())
    lengths.copy_(lens[:, None])
    q.copy_(query.to(q.dtype))
    weights.copy_(w)
    payload = cache.view(pages, 64 * 132)
    payload[:, :8192].copy_(keys.to(q.dtype).view(torch.uint8).reshape(pages, 8192))
    payload[:, 8192:].copy_(scales.view(torch.uint8))

    selected = ids.clamp_min(0).repeat_interleave(steps, dim=0)
    k = keys[selected].reshape(16, 512, 128)
    dots = torch.bmm(query[:, 0], k.transpose(1, 2))
    scores = (dots.relu() * w[:, :, None]).sum(1) * scales[selected].reshape(16, 512)
    outside = torch.arange(512) >= lens[:, None]
    return scores.masked_fill_(outside, 0), outside


def _check(output, reference):
    expected, outside = reference
    assert output.is_cuda and output.dtype == torch.float32
    actual = output.cpu()
    assert torch.count_nonzero(actual[outside]) == 0
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("stride", [8448, 503808])
@torch.inference_mode()
def test_deepgemm_paged_mqa_replay(monkeypatch, heads, stride):
    if not (torch.cuda.is_available() and torch.version.hip):
        pytest.skip("requires HCU")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    supported = props.gcnArchName.split(":")[0] in ("gfx936", "gfx938")

    from hcu_adapter.infra import hcu_config
    from hcu_adapter.kernels import mla_attention_emu, vllm_paged_mqa_aiter, vllm_paged_mqa_triton

    def unexpected(*args, **kwargs):
        pytest.fail("explicit DeepGEMM paged MQA fell back to another scorer")

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    monkeypatch.setitem(hcu_config.load()["ops"], "vllm_paged_mqa_logits", "deepgemm")
    monkeypatch.setattr(vllm_paged_mqa_triton, "fp32_paged_mqa_logits", unexpected)
    monkeypatch.setattr(vllm_paged_mqa_aiter, "fp32_paged_mqa_logits", unexpected)
    monkeypatch.setattr(mla_attention_emu, "fp8_fp4_paged_mqa_logits", unexpected)
    from hcu_adapter.bridges.vllm_paged_mqa import get_paged_mqa_provider

    metadata, score = get_paged_mqa_provider()
    q = torch.empty((16, 1, heads, 128), device="cuda", dtype=torch.float8_e4m3fn)
    storage = torch.full((12, stride), 127, device="cuda", dtype=torch.uint8)
    cache = storage[:, :8448].view(12, 64, 1, 132)
    assert cache.stride(0) == stride
    weights = torch.empty((16, heads), device="cuda", dtype=torch.float32)
    lengths = torch.empty((16, 1), device="cuda", dtype=torch.int32)
    table = torch.empty((16, 8), device="cuda", dtype=torch.int32)
    buffers = q, cache, weights, lengths, table

    def run():
        schedule = metadata(lengths, 64, props.multi_processor_count)
        return score((q, None), cache, weights, lengths, table, schedule, 512)

    initial = _fill(buffers, 0)
    if not supported:
        marker = object()
        monkeypatch.setattr(vllm_paged_mqa_triton, "fp32_paged_mqa_logits",
                            lambda *args, **kwargs: marker)
        assert run() is marker
        return
    eager = run()
    _check(eager, initial)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        for _ in range(3):
            run()
        with torch.cuda.graph(graph, stream=side):
            captured = run()
    torch.cuda.current_stream().wait_stream(side)
    for step in (1, 2, 3):
        fresh = _fill(buffers, step)
        captured.fill_(torch.nan)
        graph.replay()
        _check(captured, fresh)
    _check(eager, initial)
    assert (storage[:, 8448:] == 127).all()


@torch.inference_mode()
def test_normal_decode_speculative_replay(monkeypatch):
    if not (torch.cuda.is_available() and torch.version.hip):
        pytest.skip("requires HCU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in ("gfx936", "gfx938"):
        pytest.skip("requires DTK paged MQA")
    from hcu_adapter.bridges.vllm_paged_mqa import OP, resolve_decode_scorer
    from hcu_adapter.features.dsa.hy4_sparse_indexer import make_paged
    from hcu_adapter.infra import hcu_config

    def unexpected(*args, **kwargs):
        pytest.fail("supported multi-step NORMAL request fell back to Core")

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    monkeypatch.setitem(hcu_config.load()["ops"], OP, "deepgemm")
    score = make_paged(unexpected, scorer=resolve_decode_scorer())
    q = torch.empty((16, 1, 32, 128), device="cuda", dtype=torch.float8_e4m3fn)
    cache = torch.empty((12, 64, 1, 132), device="cuda", dtype=torch.uint8)
    weights = torch.empty((16, 32), device="cuda", dtype=torch.float32)
    lengths = torch.empty((16, 1), device="cuda", dtype=torch.int32)
    table = torch.empty((4, 8), device="cuda", dtype=torch.int32)
    buffers = q, cache, weights, lengths, table

    def run():
        return score((q.view(4, 4, 32, 128), None), cache, weights,
                     lengths.view(4, 4), table, None, 512)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _fill(buffers, 0, steps=4)
        for _ in range(3):
            run()
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
        for step in range(2):
            expected, outside = _fill(buffers, step, steps=4)
            graph.replay()
            # Core consumes only the valid prefix, padding is unspecified.
            torch.testing.assert_close(captured.cpu()[~outside], expected[~outside])


@torch.inference_mode()
def test_paged_mqa_fallback_reports_provider_and_matches_reference(monkeypatch, caplog):
    """16 heads are valid for the public interface but outside the DTK fast path."""
    if not (torch.cuda.is_available() and torch.version.hip):
        pytest.skip("requires HCU")
    import logging
    from hcu_adapter.kernels import vllm_paged_mqa_dtk as native

    logger = logging.getLogger("vllm.hcu")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr(logger, "propagate", False)
    caplog.set_level("INFO", logger="vllm.hcu")
    monkeypatch.setattr(native, "_reported", set())
    q = torch.empty((16, 1, 16, 128), device="cuda", dtype=torch.float8_e4m3fn)
    cache = torch.empty((12, 64, 1, 132), device="cuda", dtype=torch.uint8)
    weights = torch.empty((16, 16), device="cuda", dtype=torch.float32)
    lengths = torch.empty((16, 1), device="cuda", dtype=torch.int32)
    table = torch.empty((16, 8), device="cuda", dtype=torch.int32)
    for step in (0, 1):
        reference = _fill((q, cache, weights, lengths, table), step)
        scores = native.fp32_paged_mqa_logits((q, None), cache, weights, lengths, table, None, 512)
        _check(scores, reference)
    dispatch = [msg for msg in caplog.messages if "HCU paged MQA" in msg]
    assert len(dispatch) == 1 and "fallback" in dispatch[0] and "unsupported" in dispatch[0]
