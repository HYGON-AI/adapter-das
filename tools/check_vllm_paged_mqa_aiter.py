# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Run from the repository root on a gfx936/gfx938 HCU with vLLM installed."""

import json
import runpy
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch

from hcu_adapter.kernels.mla_attention_emu import (
    fp8_fp4_paged_mqa_logits as reference,
)
from hcu_adapter.kernels.vllm_paged_mqa_aiter import (
    fp32_paged_mqa_logits as candidate,
)

CASES = tuple(product((32, 64), (8448, 8704, 2015232)))


def _run(inputs, heads, page_stride):
    pitched = page_stride != 8448
    query, cache, weights, lengths, table, *_ = inputs(
        device="cuda", padded=False, heads=heads,
    )
    if pitched:
        storage = torch.full(
            (cache.shape[0], page_stride), 197,
            device="cuda", dtype=torch.uint8,
        )
        payload = storage[:, 128:128 + 8448]
        payload.copy_(cache.reshape(cache.shape[0], 8448))
        cache = payload.view(cache.shape[0], 64, 1, 132)
    table[0].fill_(-1)

    def run():
        return candidate(
            (query, None), cache, weights, lengths, table, None, 129,
        )

    output = run()
    expected = reference(
        (query, None), cache, weights, lengths, table, None, 129,
    )
    torch.testing.assert_close(output, expected, atol=0.002, rtol=0.002)
    saved = output.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for _ in range(3):
        query.copy_(query.flip(0))
        weights.mul_(-0.8)
        lengths.copy_(lengths.roll(1, 0))
        table.copy_(table.roll(1, 0))
        captured.fill_(torch.nan)
        graph.replay()
        torch.cuda.synchronize()
        expected = reference(
            (query, None), cache, weights, lengths, table, None, 129,
        )
        torch.testing.assert_close(captured, expected, atol=0.002, rtol=0.002)
        valid = torch.arange(129, device="cuda")[None, :] < lengths
        assert torch.equal(captured[~valid], torch.zeros_like(captured[~valid]))
    torch.testing.assert_close(output, saved, atol=0, rtol=0)


@torch.inference_mode()
def check_case(heads, page_stride, *, require_native=False):
    """Count actual launcher calls for eager and capture, never Python replays."""
    from hcu_adapter._base import Missing
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    fixture = Path(__file__).resolve().parents[1] / "tests/kernels/test_vllm_paged_mqa_fp32.py"
    inputs = runpy.run_path(str(fixture))["inputs"]
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    native = None
    if arch in ("gfx936", "gfx938"):
        try:
            import aiter
        except ModuleNotFoundError as exc:
            if exc.name not in ("aiter", "aiter.ops", "aiter.ops.opus",
                                "aiter.ops.opus.paged_mqa_logits"):
                raise
        else:
            op = getattr(aiter, "paged_mqa_logits", None)
            if callable(op) and not isinstance(op, Missing):
                native = op
    if require_native and native is None:
        raise RuntimeError(f"AITER paged MQA unavailable on {arch}")

    with ExitStack() as stack:
        triton = stack.enter_context(patch.object(
            ops, "rocm_fp8_paged_mqa_logits_triton", wraps=ops.rocm_fp8_paged_mqa_logits_triton,
        ))
        pitched = page_stride != 8448
        counted = None
        if native is not None:
            counted = stack.enter_context(patch.object(aiter, "paged_mqa_logits", wraps=native))
            counted.supports_page_stride = getattr(native, "supports_page_stride", False)
        use_native = counted is not None and (
            not pitched or (arch == "gfx938" and counted.supports_page_stride is True)
        )
        _run(inputs, heads, page_stride)
        actual = (counted.call_count if counted is not None else 0, triton.call_count)
        assert actual == ((2, 0) if use_native else (0, 2)), (arch, heads, page_stride, actual)
        return actual


def main():
    from vllm.v1.worker.workspace import init_workspace_manager

    torch.cuda.set_device(0)
    init_workspace_manager(torch.device("cuda:0"))
    total = 0
    for heads, page_stride in CASES:
        calls, triton_calls = check_case(heads, page_stride, require_native=True)
        total += calls
        print(json.dumps({
            "pitched": page_stride != 8448,
            "heads": heads,
            "page_stride": page_stride,
            "native_calls": total,
            "triton_calls_this_case": triton_calls,
            "graph_replays": 3,
            "passed": True,
        }), flush=True)


if __name__ == "__main__":
    main()
