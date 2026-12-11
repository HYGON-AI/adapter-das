# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Top-k tie, scalar/batched parameter and graph replay contracts."""

import pytest
import torch
from importlib import import_module

from sgl_kernel.sampling import top_k_renorm_prob


def _flashinfer_renorm(kind):
    sampling = import_module("flashinfer.sampling")
    return getattr(sampling, f"top_{kind}_renorm_probs")


@pytest.mark.parametrize("kind", ["k", "p"])
def test_flashinfer_renorm_exports_real_implementations(kind):
    from hcu_adapter.flashinfer import sampling

    assert _flashinfer_renorm(kind) is getattr(sampling, f"top_{kind}_renorm_probs")


@pytest.mark.parametrize("kind", ["k", "p"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batched", [False, True])
def test_flashinfer_renorm_scalar_and_batched_contract(kind, dtype, batched, device):
    probs = torch.tensor(
        [[0.5, 0.25, 0.125, 0.125], [0.125, 0.5, 0.25, 0.125]],
        dtype=dtype,
        device=device,
    )
    original = probs.clone()
    if kind == "k":
        parameter = torch.tensor([2, 1], device=device) if batched else 2
        keyword = "top_k"
    else:
        parameter = torch.tensor([0.6, 0.4], device=device) if batched else 0.6
        keyword = "top_p"
    expected = torch.tensor(
        [[2 / 3, 1 / 3, 0, 0], [0, 1, 0, 0] if batched else [0, 2 / 3, 1 / 3, 0]],
        dtype=dtype,
        device=device,
    )
    actual = _flashinfer_renorm(kind)(probs, **{keyword: parameter})
    assert actual.dtype == probs.dtype
    assert actual.shape == probs.shape
    assert torch.equal(probs, original)
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("kind", ["k", "p"])
def test_flashinfer_renorm_graph_replay_uses_fresh_probs_and_parameters(kind):
    function = _flashinfer_renorm(kind)
    probs = torch.tensor([[0.5, 0.25, 0.125, 0.125]], device="cuda")
    parameter = torch.tensor([2] if kind == "k" else [0.6], device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            function(probs, parameter)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = function(probs, parameter)
    graph.replay()
    torch.testing.assert_close(actual, torch.tensor([[2 / 3, 1 / 3, 0, 0]], device="cuda"))
    probs.copy_(torch.tensor([[0.125, 0.5, 0.25, 0.125]], device="cuda"))
    parameter.fill_(1 if kind == "k" else 0.4)
    graph.replay()
    # float expectation: assert_close also requires the kernel's float32 dtype
    torch.testing.assert_close(actual, torch.tensor([[0.0, 1.0, 0.0, 0.0]], device="cuda"))


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU required")
    return request.param


@pytest.mark.parametrize("parameter", [2, torch.tensor(2), torch.tensor([2, 2])])
def test_top_k_ties_keep_exactly_k_entries(device, parameter):
    probs = torch.tensor([[0.25] * 4, [0.5, 0.25, 0.25, 0]], device=device)
    actual = top_k_renorm_prob(probs, parameter)
    expected = torch.tensor([[0.5, 0.5, 0, 0], [2 / 3, 1 / 3, 0, 0]], device=device)
    torch.testing.assert_close(actual, expected)
    assert torch.equal((actual > 0).sum(-1), torch.tensor([2, 2], device=device))


def test_top_k_per_row_parameters_and_clamping(device):
    probs = torch.full((4, 4), 0.25, device=device)
    ks = torch.tensor([0, 1, 3, 9], device=device)
    expected = torch.tensor(
        [[1, 0, 0, 0], [1, 0, 0, 0], [1 / 3, 1 / 3, 1 / 3, 0], [0.25] * 4],
        device=device,
    )
    torch.testing.assert_close(top_k_renorm_prob(probs, ks), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_top_k_graph_replay_uses_fresh_probs_and_k():
    probs = torch.full((2, 4), 0.25, device="cuda")
    ks = torch.tensor([1, 2], device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            top_k_renorm_prob(probs, ks)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = top_k_renorm_prob(probs, ks)
    for values, counts, expected in [
        ([[0.1, 0.3, 0.3, 0.3], [0.4, 0.4, 0.1, 0.1]], [2, 1],
         [[0, 0.5, 0.5, 0], [1, 0, 0, 0]]),
        ([[0.25] * 4, [0.1, 0.1, 0.4, 0.4]], [1, 2],
         [[1, 0, 0, 0], [0, 0, 0.5, 0.5]]),
    ]:
        probs.copy_(torch.tensor(values, device="cuda"))
        ks.copy_(torch.tensor(counts, device="cuda"))
        graph.replay()
        torch.testing.assert_close(actual, torch.tensor(expected, device="cuda"))
