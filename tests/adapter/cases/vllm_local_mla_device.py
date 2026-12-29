# SPDX-License-Identifier: Apache-2.0
"""Numerical checks of installed DTK entry points without a model download."""

import pytest
import torch


@pytest.mark.parametrize("backend", ["FLASHMLA", "FLASHMLA_SPARSE"])
@torch.inference_mode()
def test_local_mla_numerics(backend):
    from hcu_adapter.bridges.vllm_sparse_flashmla import _native_provider
    from hcu_adapter.kernels.vllm_sparse_flashmla_dtk import sparse_entry

    vendor = _native_provider()
    torch.manual_seed(36)
    scale = 576 ** -0.5
    q = torch.randn(1, 64, 576, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(256, 1, 576, dtype=torch.bfloat16, device="cuda")
    if backend == "FLASHMLA_SPARSE":
        ids = torch.arange(0, 256, 2, dtype=torch.int32, device="cuda")
        out = torch.empty(1, 64, 512, dtype=q.dtype, device=q.device)
        actual, _, _ = sparse_entry(vendor.flash_mla_sparse_fwd)(
            q, kv, ids.view(1, 1, 128), scale, out=out
        )
        assert actual.data_ptr() == out.data_ptr()
        keys = kv[::2]
    else:
        metadata, _ = vendor.get_mla_metadata()
        actual, _ = vendor.flash_mla_with_kvcache(
            q=q.unsqueeze(1), k_cache=kv.view(4, 64, 1, 576),
            block_table=torch.arange(4, device="cuda", dtype=torch.int32)[None],
            cache_seqlens=torch.tensor([256], device="cuda", dtype=torch.int32),
            head_dim_v=512, tile_scheduler_metadata=metadata,
            softmax_scale=scale, causal=True, is_fp8_kvcache=False,
        )
        actual = actual.squeeze(1)
        keys = kv
    keys = keys[:, 0].float().cpu()
    weights = torch.softmax((q[0].float().cpu() @ keys.T) * scale, -1)
    expected = weights @ keys[:, :512]
    assert actual.shape == (1, 64, 512)
    diff = torch.linalg.vector_norm(actual[0].float().cpu() - expected)
    assert (diff / torch.linalg.vector_norm(expected)).item() < 0.02
