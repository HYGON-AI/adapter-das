"""Ordered C4 numerical, independent-output and changing-input Graph contracts."""

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip,
    reason='requires an actual gfx938 HIP device',
)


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


@pytest.mark.parametrize('rows,columns', [(1, 17), (17, 129), (64, 513), (257, 1025)])
def test_ordered_c4_signed_math_owned_outputs_and_changed_graph(rows, columns):
    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx938':
        pytest.skip('native FP8 scorer is qualified on gfx938 only')
    from hcu_adapter.kernels.vllm_prefill_mqa_lightop import fp8_mqa_logits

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
