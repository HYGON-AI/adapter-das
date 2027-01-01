# SPDX-License-Identifier: Apache-2.0
"""Check storage and paged decode through the Core Triton backend."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires HCU")
@torch.inference_mode()
def test_e5m2_cache_bytes_and_graph_replay():
    from vllm.v1.attention.backend import AttentionType
    from hcu_adapter.bridges.vllm_triton_e5m2 import HcuTritonAttentionImpl

    # Isolate the cache writer from model and workspace initialization.
    impl = object.__new__(HcuTritonAttentionImpl)
    impl.attn_type = AttentionType.DECODER
    impl.kv_cache_dtype = "fp8_e5m2"
    impl.fp8_dtype = torch.float8_e5m2
    impl.head_size = 128
    impl._is_per_token_head_quant = False
    impl._set_kv_ptr_range = False
    layer = SimpleNamespace(
        _k_scale=torch.tensor(0.5, device="cuda"), _v_scale=torch.tensor(2., device="cuda")
    )
    cache = torch.zeros((2, 2, 16, 256), device="cuda", dtype=torch.uint8)
    key = torch.full((3, 2, 128), 0.5, device="cuda", dtype=torch.bfloat16)
    value = torch.full_like(key, -8.)
    slots = torch.tensor([17, -1, 4], device="cuda")

    def write():
        impl.do_kv_cache_update(layer, key, value, cache, slots)

    def check(k, v):
        expected = torch.zeros_like(cache, dtype=torch.float32)
        for block, offset in ((1, 1), (0, 4)):
            expected[block, :, offset, :128] = k
            expected[block, :, offset, 128:] = v
        torch.testing.assert_close(cache.view(torch.float8_e5m2).float(), expected, rtol=0, atol=0)

    # +/-2 encode identically in E4M3 and E5M2, so use distinguishable bytes.
    write()
    check(1., -4.)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write()
    key.fill_(-0.25)
    value.fill_(16.)
    graph.replay()
    check(-0.5, 8.)


def _paged_impl(quantized, heads, kv_heads, width):
    from ci.vllm_kv_report import ARCHES
    from hcu_adapter.bridges.vllm_triton_e5m2 import HcuTritonAttentionBackend
    from vllm.v1.attention.backends import triton_attn

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    dtype = ARCHES[arch] if quantized else "auto"
    # Host L1 isolates the implementations from plugin discovery. The selector
    # contract lives in test_vllm_bridge.py.
    backend = (HcuTritonAttentionBackend if dtype == "fp8_e5m2"
               else triton_attn.TritonAttentionBackend)
    impl = backend.get_impl_cls()(
        num_heads=heads, head_size=width, scale=width**-0.5, num_kv_heads=kv_heads,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype=dtype,
    )
    if dtype == "fp8_e5m2":
        assert impl.fp8_dtype == torch.float8_e5m2 and not impl.supports_quant_query_input
    elif quantized:
        assert impl.fp8_dtype == torch.float8_e4m3fn
    ks, vs = (0.5, 2.) if quantized else (1., 1.)
    layer = SimpleNamespace(_k_scale=torch.tensor(ks, device="cuda"),
                            _v_scale=torch.tensor(vs, device="cuda"))
    return impl, layer, ks, vs


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires HCU")
@pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "arch-fp8"])
@torch.inference_mode()
def test_paged_decode_round_trip(quantized):
    from vllm.v1.attention.backends import triton_attn

    block, heads, width = 16, 4, 128
    impl, layer, ks, vs = _paged_impl(quantized, heads, 2, width)
    cache = torch.zeros((4, 2, block, 2 * width), device="cuda",
                        dtype=torch.uint8 if quantized else torch.bfloat16)
    # Two independent prefixes. Integer codes are exact in both FP8 formats.
    rng = torch.Generator().manual_seed(36)
    k, v = torch.randint(-4, 5, (2, 2, block + 1, 2, width), generator=rng).float()
    k *= ks
    v *= vs
    q = torch.randn(2, heads, width, generator=rng).bfloat16()
    keys, values = (x.to("cuda", torch.bfloat16) for x in (k, v))
    for i, page in enumerate((2, 1)):
        slots = torch.arange(block, device="cuda") + page * block
        impl.do_kv_cache_update(layer, keys[i, :-1], values[i, :-1], cache, slots)

    segments = triton_attn.NUM_PAR_SOFTMAX_SEGMENTS
    scratch = torch.empty((1, heads, segments), dtype=torch.float32, device="cuda")
    table = torch.tensor([[2, 0]], dtype=torch.int32, device="cuda")
    meta = triton_attn.TritonAttentionMetadata(
        num_actual_tokens=1, max_query_len=1, max_seq_len=block + 1, causal=True,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
        seq_lens=torch.tensor([block + 1], dtype=torch.int32, device="cuda"),
        block_table=table, seq_threshold_3D=1, num_par_softmax_segments=segments,
        softmax_segm_output=scratch.new_empty((*scratch.shape, width)),
        softmax_segm_max=scratch, softmax_segm_expsum=torch.empty_like(scratch),
    )
    slot = torch.zeros(1, dtype=torch.long, device="cuda")
    query = q[:1].cuda()
    key, value = keys[0, -1:].clone(), values[0, -1:].clone()
    output = torch.empty_like(query)

    def decode():
        impl.do_kv_cache_update(layer, key, value, cache, slot)
        impl.forward(layer, query, key, value, cache, meta, output)

    def check(i):
        # Independent CPU reference in logical order, never read the device cache.
        logits = torch.einsum("hd,thd->ht", q[i].float(), k[i].repeat_interleave(2, 1))
        probs = (logits * width**-0.5).softmax(-1)
        ref = torch.einsum("ht,thd->hd", probs, v[i].repeat_interleave(2, 1))
        torch.testing.assert_close(output[0].float().cpu(), ref, rtol=0.016, atol=0.02)

    decode()
    check(0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode()
    table.copy_(torch.tensor([[1, 3]], dtype=table.dtype, device="cuda"))
    slot.fill_(3 * block)
    query.copy_(q[1:])
    key.copy_(keys[1, -1:])
    value.copy_(values[1, -1:])
    output.fill_(torch.nan)
    graph.replay()
    check(1)


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires HCU")
@pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "arch-fp8"])
@torch.inference_mode()
def test_long_paged_prefill_suffix(quantized):
    """A 6:1 GQA suffix must attend to the same logical pages with either split."""
    from vllm.v1.attention.backends import triton_attn

    # Same final tokens after chunked prefill or a page-aligned prefix hit.
    length, block, heads, width = 120098, 16, 6, 128
    cold, hit = length % 2048, 2 * block + length % block
    impl, layer, _, _ = _paged_impl(quantized, heads, 1, width)
    # Reverse the physical pages. Pad the table to cover the last partial tile.
    pages = (length + 127) // 128 * (128 // block)
    table = torch.arange(pages - 1, -1, -1, device="cuda", dtype=torch.int32)
    pos = torch.arange(length, device="cuda")
    slots = table[pos // block].long() * block + pos % block
    cache = torch.zeros((pages, 1, block, 2 * width), device="cuda",
                        dtype=torch.uint8 if quantized else torch.bfloat16)
    # Each special key selects a different output channel. Every other key
    # contributes exp(0) to the normalizer and zero to the numerator.
    marks = torch.tensor([0, block - 1, length - cold - 1, length - cold,
                          length - hit - 1, length - hit, length - 2, length - 1])
    k = torch.zeros(length, 1, width, dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    k[marks, 0, 0] = 8
    v[marks, 0, torch.arange(len(marks))] = 2
    q = torch.zeros(cold, heads, width, dtype=torch.bfloat16)
    q[:, :, 0] = 14 + (torch.arange(cold)[:, None] + torch.arange(heads)) % 6
    key, value, query = k.cuda(), v.cuda(), q.cuda()

    def run(count):
        cache.zero_()
        for part in (slice(None, -count), slice(-count, None)):
            impl.do_kv_cache_update(layer, key[part], value[part], cache, slots[part])
        meta = triton_attn.TritonAttentionMetadata(
            num_actual_tokens=count, max_query_len=count, max_seq_len=length, causal=True,
            query_start_loc=torch.tensor([0, count], dtype=torch.int32, device="cuda"),
            seq_lens=torch.tensor([length], dtype=torch.int32, device="cuda"),
            block_table=table[None], seq_threshold_3D=1,
            num_par_softmax_segments=triton_attn.NUM_PAR_SOFTMAX_SEGMENTS,
            softmax_segm_output=None, softmax_segm_max=None, softmax_segm_expsum=None,
        )
        output = torch.full_like(query[-count:], torch.nan)
        impl.forward(layer, query[-count:], key[-count:], value[-count:], cache, meta, output)
        return output.float().cpu()

    # Closed-form causal reference for every row, independent of cache layout.
    row = torch.arange(length - cold, length)[:, None, None]
    visible = row >= marks
    scores = (q[:, :, :1].float() * (8 * width**-0.5)).exp() * visible
    denominator = row + 1 - visible.sum(-1, keepdim=True) + scores.sum(-1, keepdim=True)
    expected = torch.zeros_like(q, dtype=torch.float32)
    expected[:, :, :len(marks)] = 2 * scores / denominator
    for count in (cold, hit):
        torch.testing.assert_close(run(count), expected[-count:], rtol=0.016, atol=0.001)
