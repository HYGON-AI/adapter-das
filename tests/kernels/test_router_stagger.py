# SPDX-License-Identifier: Apache-2.0
"""Native accumulation order across variable rows and changing Graph inputs."""
import pytest
import torch

from hcu_adapter.kernels.router_stagger_triton import project, project_decode, supported


@pytest.mark.parametrize('m',list(range(5))+list(range(32,65,2)))
@torch.inference_mode()
def test_native_logit_bytes_for_every_admitted_row_count(m):
    if not torch.cuda.is_available():pytest.skip('HCU required')
    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]!='gfx938':
        pytest.skip('Qualified gfx938 required')
    torch.manual_seed(231141+m)
    x=torch.randn(m,5120,device='cuda',dtype=torch.bfloat16)
    w=torch.randn(384,5120,device='cuda',dtype=torch.bfloat16)
    assert supported(x,w)
    if not m:
        y=project(x,w);assert y.shape==(0,384) and y.dtype==torch.float32
        return
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):project(x,w)
    stream.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):out=project(x,w)
    for amplitude in (.01,.25,8.):
        x.normal_(std=amplitude);w.normal_(std=.014)
        w[:192].copy_(w[0].expand(192,-1))
        before=x.clone();weight_before=w.clone()
        graph.replay()
        reference=torch.mm(x,w.T,out_dtype=torch.float32)
        torch.testing.assert_close(out.view(torch.uint8),reference.view(torch.uint8),rtol=0,atol=0)
        torch.testing.assert_close(before,x,rtol=0,atol=0)
        torch.testing.assert_close(weight_before,w,rtol=0,atol=0)


@torch.inference_mode()
def test_unsupported_cpu_shape_and_dtype():
    assert not supported(torch.zeros(7,5120,dtype=torch.bfloat16),
                         torch.zeros(384,5120,dtype=torch.bfloat16))


@torch.inference_mode()
def test_cancellation_keeps_native_experts_across_capture_buckets():
    if not torch.cuda.is_available():
        pytest.skip('HCU required')
    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx938':
        pytest.skip('Qualified gfx938 required')
    w = torch.zeros(384, 5120, device='cuda', dtype=torch.bfloat16)
    w[:, 0] = -1
    w[0, 0], w[0, 512], w[0, 640] = 64, -64, 2 ** -20
    w[1:6, 0], w[6, 0] = 1, 2 ** -21
    first_ids = None
    for m in (1, 2, 4, 32, 48, 64):
        x = torch.ones(m, 5120, device='cuda', dtype=torch.bfloat16)
        assert not supported(torch._neg_view(x), w)
        assert not supported(x, torch._neg_view(w))
        actual = project(x, w)
        native = torch.mm(x, w.T, out_dtype=torch.float32)
        torch.testing.assert_close(actual, native, rtol=0, atol=0)
        ids = actual[0].argsort(descending=True, stable=True)[:6]
        native_ids = native[0].argsort(descending=True, stable=True)[:6]
        assert torch.equal(ids, native_ids)
        if first_ids is not None:
            assert torch.equal(ids, first_ids)
        first_ids = ids


@pytest.mark.parametrize('renormalize', [False, True])
@torch.inference_mode()
def test_sqrtsoftplus_negative_logits_preserve_native_zero_ties(renormalize):
    if not torch.cuda.is_available():
        pytest.skip('HCU required')
    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx938':
        pytest.skip('Qualified gfx938 required')
    from hcu_adapter.kernels.fused_topk_bias_384_triton import fused_topk_bias_384_k6

    logits = torch.full((2, 384), -24., device='cuda')
    logits[:, -6:] = -19.
    bias = torch.zeros(384, device='cuda')
    kwargs = dict(scoring_func='sqrtsoftplus', renormalize=renormalize)
    weights, ids = fused_topk_bias_384_k6(logits, bias, **kwargs)
    assert torch.equal(ids, torch.arange(6, device='cuda').expand(2, -1))
    assert torch.equal(weights, torch.zeros_like(weights))
    # Reuse the captured addresses with different winning experts.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused_topk_bias_384_k6(logits, bias, **kwargs)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out_weights, out_ids = fused_topk_bias_384_k6(logits, bias, **kwargs)
    for start in (0, 100, 378):
        logits.fill_(-24.)
        logits[:, start:start + 6] = 1.
        graph.replay()
        eager_weights, eager_ids = fused_topk_bias_384_k6(logits, bias, **kwargs)
        assert torch.equal(out_ids, eager_ids)
        torch.testing.assert_close(out_weights, eager_weights, rtol=0, atol=0)


@pytest.mark.parametrize('m', [5, 6, 7, 11, 12, 13])
@torch.inference_mode()
def test_decode_gate_dispatch_device(monkeypatch, m):
    """Check the Gate and mapped Top-6 launches even on CPU-only CI."""
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    from hcu_adapter.kernels import fused_topk_bias_384_triton as topk
    from hcu_adapter.kernels import router_stagger_triton as gate

    current = torch.device('cuda:0')
    target = torch.device('cuda:1')
    launches = []

    @contextmanager
    def use_device(device):
        nonlocal current
        previous, current = current, device
        try:
            yield
        finally:
            current = previous

    def record(*args, **kwargs):
        launches.append(current)

    monkeypatch.setattr(torch.cuda, 'device', use_device)
    monkeypatch.setattr(gate, '_compatible', lambda a, w: True)
    for name in ('_decode_gate_partials', '_decode_gate_reduce'):
        kernel = MagicMock()
        kernel.__getitem__.return_value = record
        monkeypatch.setattr(gate, name, kernel)
    x = MagicMock(device=target, shape=(m, 5120))
    result = gate.project_decode(x, None)
    if m in (6, 12):
        assert launches == [target, target]
        assert result is x.new_empty.return_value
        assert current == torch.device('cuda:0')

        result.shape, result.device = (m, 384), target
        mapping = MagicMock(spec=torch.Tensor, device=target, dtype=torch.int32, shape=(384,))
        mapping.is_neg.return_value = False
        mapping.is_contiguous.return_value = True
        monkeypatch.setattr(topk, 'supported_topk_384_k6', lambda *args, **kwargs: True)
        kernel = MagicMock()
        kernel.__getitem__.return_value = record
        monkeypatch.setattr(topk, '_topk_bias_384_k6_64x6_kernel', kernel)
        monkeypatch.setattr(torch, 'empty', record)
        topk.fused_topk_bias_384_k6(result, None, logical_to_physical=mapping)
        assert launches == [target] * 5  # Gate x2, output allocations x2, Top-6
        assert current == torch.device('cuda:0')
        kernel.__getitem__.return_value = MagicMock(side_effect=RuntimeError('routing failed'))
        with pytest.raises(RuntimeError, match='routing failed'):
            topk.fused_topk_bias_384_k6(result, None, logical_to_physical=mapping)
        assert current == torch.device('cuda:0')

        gate._decode_gate_reduce.__getitem__.return_value = MagicMock(
            side_effect=RuntimeError('reduction failed'))
        with pytest.raises(RuntimeError, match='reduction failed'):
            gate.project_decode(x, None)
    else:
        assert result is None and not launches
        x.new_empty.assert_not_called()
    assert current == torch.device('cuda:0')


def _require_gfx938(index):
    if (torch.version.hip is None or torch.cuda.device_count() <= index
            or torch.cuda.get_device_properties(index).gcnArchName.split(':')[0] != 'gfx938'):
        pytest.skip(f'gfx938 required on device {index}')


@pytest.mark.parametrize('m', [6, 12])
@torch.inference_mode()
def test_decode_gate_peer_device_nondefault_stream(m):
    from hcu_adapter.kernels.fused_topk_bias_384_triton import fused_topk_bias_384_k6

    _require_gfx938(1)
    device = torch.device('cuda:1')
    stream = torch.cuda.Stream(device=device)
    rng = torch.Generator(device=device).manual_seed(231141 + m)
    with torch.cuda.device(device), torch.cuda.stream(stream):
        x = torch.randn(m, 5120, dtype=torch.bfloat16, device=device, generator=rng) * .1
        w = torch.randn(384, 5120, dtype=torch.bfloat16, device=device, generator=rng) * .014
        bias = torch.randn(384, device=device, generator=rng)
        mapping = torch.randperm(384, dtype=torch.int32, device=device, generator=rng)
        padding = torch.arange(m, device=device) == m - 1
        with torch.cuda.device(0):
            actual = project_decode(x, w)
            assert torch.cuda.current_device() == 0
            weights, ids = fused_topk_bias_384_k6(
                actual, bias, is_padding=padding, logical_to_physical=mapping)
            assert torch.cuda.current_device() == 0
        assert actual.device == device and actual.dtype == torch.float32
        ref_weights, logical = fused_topk_bias_384_k6(actual, bias, is_padding=padding)
        expected = torch.where(padding[:, None], -1, mapping[logical.long()])
        torch.testing.assert_close(ids, expected, rtol=0, atol=0)
        torch.testing.assert_close(weights, ref_weights, rtol=0, atol=0)
        reference = torch.mm(x, w.T, out_dtype=torch.float32)
        torch.testing.assert_close(actual, reference, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize('m', [6, 12])
@torch.inference_mode()
def test_decode_gate_close_scores_graph_replay(m):
    from hcu_adapter.kernels.fused_topk_bias_384_triton import fused_topk_bias_384_k6

    _require_gfx938(torch.cuda.current_device() if torch.cuda.is_available() else 0)
    x = torch.zeros(m, 5120, device='cuda', dtype=torch.bfloat16)
    w = torch.zeros(384, 5120, device='cuda', dtype=torch.bfloat16)
    x[:, 0] = 1
    w[:5, 0] = torch.arange(5, 0, -1, device='cuda', dtype=torch.bfloat16)
    # The last K tile moves expert 5 across expert 6, including an exact tie.
    w[5:7, 0] = .5
    w[5, -1] = 2 ** -16
    bias = torch.zeros(384, device='cuda')

    def route():
        logits = project_decode(x, w)
        weights, ids = fused_topk_bias_384_k6(logits, bias, scoring_func='sqrtsoftplus')
        return logits, weights, ids

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        route()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = route()

    for sign in (1, -1, 0):
        x[:, -1] = sign
        graph.replay()
        reference = torch.mm(x, w.T, out_dtype=torch.float32)
        expected_weights, expected_ids = fused_topk_bias_384_k6(
            reference, bias, scoring_func='sqrtsoftplus')
        assert torch.all(expected_ids[:, -1] == (6 if sign < 0 else 5))
        for logits, weights, ids in (route(), captured):
            torch.testing.assert_close(logits, reference, atol=1e-6, rtol=0)
            assert torch.equal(ids, expected_ids)
            torch.testing.assert_close(weights, expected_weights, atol=1e-6, rtol=0)
