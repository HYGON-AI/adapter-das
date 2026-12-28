"""C4 device admission, ordered scores, independent outputs and Graph replay."""

import pytest
import torch


_HIP = torch.cuda.is_available() and torch.version.hip
pytestmark = pytest.mark.skipif(not _HIP, reason='requires an actual HIP device')


def _device_cases():
    if _HIP:
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
        if arch in ('gfx928', 'gfx92a', 'gfx936', 'gfx946'):
            return [pytest.param(None, None, id=f'{arch}-reject-native-fp8')]
        if arch != 'gfx938':
            raise ValueError(f'unknown HCU architecture: {arch}')
    return [(1, 17), (17, 129), (64, 513), (257, 1025)]


def inputs(rows, columns):
    query = (torch.randn(rows, 64, 128, device='cuda') * 0.25).to(torch.float8_e4m3fn)
    keys = (torch.randn(columns, 128, device='cuda') * 0.25).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 64, device='cuda') * 0.125
    scales = 0.125 + torch.rand(columns, 1, device='cuda')
    positions = torch.arange(rows, device='cuda')
    stride = columns // ((rows + 31) // 32)
    starts = (positions // 32 * stride).int()
    ends = torch.minimum(starts + (positions % 32 + 1) // 4, starts + stride).int()
    ends[-1] = columns
    return query, (keys, scales), weights, starts, ends


def expected(query, kv, weights, starts, ends):
    keys, scales = kv
    query, keys = query.cpu().double(), keys.cpu().double()
    scores = torch.einsum('mhd,nd->hmn', query, keys).relu()
    result = (scores * weights.cpu().double().T[:, :, None]).sum(0)
    result *= scales.cpu().double().reshape(1, -1)
    positions = torch.arange(keys.shape[0])[None]
    return result.masked_fill(
        (positions < starts.cpu()[:, None]) | (positions >= ends.cpu()[:, None]),
        float('-inf'),
    )


@pytest.mark.parametrize('rows,columns', _device_cases())
def test_c4_prefill_device_contract(rows, columns):
    from hcu_adapter.kernels.vllm_prefill_mqa_lightop import fp8_mqa_logits

    if rows is None:
        # Supply valid descriptors without converting FP8 values or launching LightOp.
        query = torch.empty((1, 64, 128), device='cuda', dtype=torch.float8_e4m3fn)
        keys = torch.empty((1, 128), device='cuda', dtype=query.dtype)
        scales = torch.ones(1, device='cuda', dtype=torch.float32)
        weights = torch.ones((1, 64), device='cuda', dtype=torch.float32)
        starts = torch.zeros(1, device='cuda', dtype=torch.int32)
        with pytest.raises(ValueError, match='qualified on gfx938 only'):
            fp8_mqa_logits(query, (keys, scales), weights, starts, starts + 1)
        return

    torch.manual_seed(330028)
    tensors = inputs(rows, columns)
    reference = expected(*tensors)
    actual = fp8_mqa_logits(*tensors)
    torch.testing.assert_close(actual.cpu().double(), reference, rtol=0.03, atol=0.001)
    saved = actual.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        warmed = fp8_mqa_logits(*tensors)
    torch.cuda.current_stream().wait_stream(side)
    assert warmed.untyped_storage().data_ptr() != actual.untyped_storage().data_ptr()
    torch.testing.assert_close(actual, saved, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fp8_mqa_logits(*tensors)
    pointer = captured.data_ptr()
    for replay in range(3):
        fresh = inputs(rows, columns)
        for target, source in zip(
            (tensors[0], *tensors[1], *tensors[2:]),
            (fresh[0], *fresh[1], *fresh[2:]),
        ):
            target.copy_(source)
        tensors[-1].copy_(torch.maximum(tensors[-2], tensors[-1] - replay))
        graph.replay()
        assert captured.data_ptr() == pointer
        torch.testing.assert_close(captured.cpu().double(), expected(*tensors),
                                   rtol=0.03, atol=0.001)
        torch.testing.assert_close(actual, saved, rtol=0, atol=0)
