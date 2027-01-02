# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""High-risk sparse-MLA vendor stress, separate from ordinary MHA/FA matrices.
Run on an idle HCU: pytest tests/vendor/test_flashmla_prefill.py -v
Not executed during CPU-only adaptation; NOT evidence of vendor qualification.
"""
import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize('rows,heads,width,kv_rows', [
    (1,4,128,7), (3,8,256,129), (17,16,128,1023),
    (127,4,256,1024), (129,8,128,2051), (1,64,256,2051),
])
def test_stress_native_prefill(rows, heads, width, kv_rows):
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip('requires idle HCU; no CPU substitute for vendor stress')
    from hcu_adapter.kernels import mla_sparse_prefill_dtk as kernel
    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] not in kernel.SUPPORTED_ARCHES:
        pytest.skip('requires gfx936/gfx938')
    from flash_mla.flash_mla_interface import flash_mla_sparse_fwd
    path = Path(__file__).parents[1] / 'kernels' / 'test_mla_sparse_prefill.py'
    spec = importlib.util.spec_from_file_location('_mla_prefill_contracts', path)
    contracts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contracts)
    a = contracts.inputs(rows, heads, width, kv_rows, device='cuda')
    for wave in range(5):
        a['q'].add_(.03)
        a['kv'].mul_(-.7)
        a['indices'].add_(wave + 1).remainder_(kv_rows)
        a['topk_length'].copy_((torch.arange(rows, device='cuda') * 7 + wave * 11) % width)
        saved = a['indices'].clone()
        expected = contracts.reference(a)
        assert kernel.try_prefill(**a, provider=flash_mla_sparse_fwd)
        contracts.assert_numerics(a['output'], expected)
        assert torch.equal(a['indices'], saved)


def _core_bf16_probe(scale):
    """Exercise the actual installed BF16 provider, including Core head padding."""
    pytest.importorskip("vllm")
    from hcu_adapter.bridges import vllm_sparse_flashmla as bridge
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    if (torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx928"
            or bridge.hcu_env.vllm_custom_ops_allowed()):
        pytest.skip("requires gfx928 with custom ops off")
    assert bridge.install() and bridge.using_boltops()
    backend = AttentionBackendEnum.FLASHMLA_SPARSE.get_class()
    assert backend.supported_kv_cache_dtypes == ["auto", "bfloat16"]
    assert not backend.supports_hisparse() and not backend.supports_dcp()

    # Isolate the BF16 method. No engine, indexer or packed-cache reader here.
    probe = object.__new__(backend.get_impl_cls())
    probe.sinks = None
    probe._decode_rows = 0
    probe.prefill_padding = 64
    probe._sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    probe.softmax_scale = scale
    return probe._bf16_flash_mla_kernel


@pytest.mark.parametrize("core", [False, True], ids=["direct", "core-bf16"])
@pytest.mark.parametrize("rows,heads,dim,topk", [
    (1, 16, 576, 128), (8, 32, 512, 2048), (4, 16, 576, 2048),
])
def test_boltops_sparse_mla_replay(rows, heads, dim, topk, core):
    """Vendor and Core ABI checks only. Neither proves serving dispatch."""
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires an idle HCU")
    if importlib.util.find_spec("boltops") is None:
        pytest.skip("optional BoltOps package is absent")
    from boltops.mla import flash_mla_sparse_fwd

    gen = torch.Generator().manual_seed(3128)
    scale = dim ** -0.5
    core_kernel = _core_bf16_probe(scale) if core else None
    n = topk * 2 + 67

    def inputs():
        q = torch.randn(rows, heads, dim, generator=gen, dtype=torch.bfloat16)
        kv = torch.randn(n, 1, dim, generator=gen, dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(n, generator=gen)[:topk] for _ in range(rows)])
        ids[:, -2:] = -1
        lengths = topk - torch.arange(rows, dtype=torch.int32)
        return q, kv, ids[:, None].int(), lengths

    def reference(q, kv, ids, lengths):
        ids = ids[:, 0].long()
        selected = kv[:, 0].float()[ids.clamp_min(0)]
        valid = (ids >= 0) & (torch.arange(topk) < lengths[:, None])
        logits = (q.float() @ selected.transpose(1, 2)) * scale
        logits.masked_fill_(~valid[:, None], -torch.inf)
        output = logits.softmax(-1) @ selected[:, :, :512]
        if core:
            return output, logits.logsumexp(-1)
        return output, logits.amax(-1), logits.logsumexp(-1)

    buffers = tuple(t.cuda() for t in inputs())

    def run():
        q, kv, ids, lengths = buffers
        if core_kernel is not None:
            return core_kernel(q, kv, ids[:, 0], lengths)
        return flash_mla_sparse_fwd(q, kv, ids, scale, d_v=512, topk_length=lengths)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()

    for _ in range(2):
        batch = inputs()
        for dest, src in zip(buffers, batch, strict=True):
            dest.copy_(src)
        eager = tuple(t.clone() for t in run())
        graph.replay()
        for out, direct, ref in zip(captured, eager, reference(*batch), strict=True):
            torch.testing.assert_close(out, direct, atol=0, rtol=0)
            actual = out.cpu().float()
            torch.testing.assert_close(actual, ref, atol=0.025, rtol=0.025)
            assert (actual - ref).norm() < 0.02 * ref.norm()
