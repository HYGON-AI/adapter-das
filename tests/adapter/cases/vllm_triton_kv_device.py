# SPDX-License-Identifier: Apache-2.0
"""Device evidence for typed E5M2 storage on the Core Triton backend."""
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
