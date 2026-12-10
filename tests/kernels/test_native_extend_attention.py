# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Native extend versus FP32 reductions with upstream QDQ and fresh-input Graphs.

Run on gfx938 with the pinned SGLang source and adapter bootstrap:
pytest tests/kernels/test_native_extend_attention.py -v
"""

import inspect
from unittest.mock import patch

import pytest
import torch

from hcu_adapter import native_extend_launch


def _reference(q, k, v, cache_k, cache_v, indices, lengths, prefixes):
    # The public FP8-prefix kernel quantizes Q and unnormalized P. Express
    # those boundaries with Torch; the reductions and normalization use FP32.
    outputs = []
    offset = prefix_offset = 0
    for count, prefix in zip(lengths, prefixes):
        slots = indices[prefix_offset:prefix_offset + prefix].long()
        keys = torch.cat((cache_k.float()[slots] * 0.75,
                          k[offset:offset + count].float()))
        values = torch.cat((cache_v.float()[slots] * 1.25,
                            v[offset:offset + count].float()))
        keys = keys.repeat_interleave(16, dim=1).transpose(0, 1)
        values = values.repeat_interleave(16, dim=1).transpose(0, 1)
        queries = q[offset:offset + count].transpose(0, 1)
        prefix_scores = (queries.to(cache_k.dtype).float() @
                         keys[:, :prefix].transpose(-1, -2))
        extend_scores = queries.float() @ keys[:, prefix:].transpose(-1, -2)
        scores = torch.cat((prefix_scores, extend_scores), dim=-1) / (128 ** 0.5)
        keep = (torch.arange(prefix + count, device=q.device)[None, :] <=
                prefix + torch.arange(count, device=q.device)[:, None])
        scores.masked_fill_(~keep, float("-inf"))
        final_max = scores.amax(-1, keepdim=True)
        denominator = (scores - final_max).exp().sum(-1, keepdim=True)
        numerator = torch.zeros_like(queries, dtype=torch.float32)
        running_max = torch.full_like(final_max, float("-inf"))
        for start, stop, dtype in ((0, prefix, cache_v.dtype),
                                   (prefix, prefix + count, v.dtype)):
            for block in range(start, stop, 64):
                end = min(block + 64, stop)
                block_scores = scores[..., block:end]
                running_max = torch.maximum(running_max,
                                            block_scores.amax(-1, keepdim=True))
                weights = (block_scores - running_max).exp().to(dtype).float()
                numerator += (weights @ values[:, block:end]) * (
                    running_max - final_max).exp()
        outputs.append((numerator / denominator).transpose(0, 1))
        offset += count
        prefix_offset += prefix
    return torch.cat(outputs)


def _check(actual, expected):
    actual = actual.float()
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=5e-2)
    cosine = torch.nn.functional.cosine_similarity(
        actual.flatten(), expected.flatten(), dim=0
    )
    max_relative = ((actual - expected).abs().max() /
                    expected.abs().max().clamp_min(1e-6))
    assert cosine >= 0.9999
    assert max_relative <= 5e-2


@pytest.mark.parametrize("lengths,prefixes", [
    ((1,), (0,)),
    ((17,), (7,)),
    ((65,), (129,)),
    ((127, 1), (0, 65)),
])
def test_native_extend_fp8_prefix_and_fresh_input_graph(lengths, prefixes):
    if not torch.cuda.is_available():
        pytest.skip("requires an HCU device")
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    if not arch.startswith("gfx938"):
        pytest.skip("native extend candidate is limited to gfx938")
    official = pytest.importorskip("sglang.kernels.ops.attention.extend_attention")
    original = inspect.unwrap(official.extend_attention_fwd)
    original_flags = (original.__globals__["_is_hip"],
                      original.__globals__["_is_cuda"])
    device = torch.device("cuda", torch.cuda.current_device())
    count = sum(lengths)
    q = torch.empty(count, 64, 128, dtype=torch.bfloat16, device=device)
    k = torch.empty(count, 4, 128, dtype=torch.bfloat16, device=device)
    v = torch.empty_like(k)
    output = torch.empty_like(q)
    cache_k = torch.empty(512, 4, 128, dtype=torch.float8_e4m3fn, device=device)
    cache_v = torch.empty_like(cache_k)
    qo = [0]
    kv = [0]
    for length, prefix in zip(lengths, prefixes):
        qo.append(qo[-1] + length)
        kv.append(kv[-1] + prefix)
    qo_indptr = torch.tensor(qo, dtype=torch.int32, device=device)
    kv_indptr = torch.tensor(kv, dtype=torch.int32, device=device)
    indices = torch.empty(sum(prefixes), dtype=torch.int32, device=device)

    def change_inputs(wave):
        generator = torch.Generator(device=device).manual_seed(1800 + wave)
        for tensor in (q, k, v, cache_k, cache_v):
            tensor.copy_(torch.randn(tensor.shape, device=device, generator=generator) * 0.25)
        indices.copy_((torch.arange(indices.numel(), device=device) * 3 + wave * 11) % 512)

    kwargs = dict(
        q_extend=q, k_extend=k, v_extend=v, o_extend=output,
        k_buffer=cache_k, v_buffer=cache_v, qo_indptr=qo_indptr,
        kv_indptr=kv_indptr, kv_indices=indices, custom_mask=None,
        is_causal=True, mask_indptr=None, max_len_extend=max(lengths),
        k_scale=0.75, v_scale=1.25, page_size=64,
        extend_seq_lens_cpu=list(lengths),
    )
    change_inputs(0)
    with patch.object(native_extend_launch, "hip_launcher",
                      wraps=native_extend_launch.hip_launcher) as selected:
        for _ in range(3):
            native_extend_launch.around_extend(original, **kwargs)
        torch.cuda.synchronize()
        assert selected.called
        _check(output, _reference(q, k, v, cache_k, cache_v, indices, lengths, prefixes))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            native_extend_launch.around_extend(original, **kwargs)
        for wave in (1, 2, 3):
            change_inputs(wave)
            graph.replay()
            torch.cuda.synchronize()
            _check(output, _reference(q, k, v, cache_k, cache_v, indices, lengths, prefixes))
    assert (original.__globals__["_is_hip"],
            original.__globals__["_is_cuda"]) == original_flags
