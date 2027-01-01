# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Real published reference base routing; device kernels tested separately."""
import sys
import os
from types import ModuleType, SimpleNamespace as NS

import torch
import pytest
from vllm.v1.attention.backend import MultipleOf

from hcu_adapter.features.dsv41 import v41_fp8_indexer as reference
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer


def make_layer():
    base = reference.build()['base']
    layer = object.__new__(base)
    torch.nn.Module.__init__(layer)
    layer._hcu_owned = False
    layer._hcu_fp4 = False
    return base, layer


def test_hy4_routes_before_native_gfx938_rejection(monkeypatch):
    base, layer = make_layer()
    layer._hcu_hy4 = True
    module = ModuleType('hcu_adapter.features.dsa.hy4_sparse_indexer')
    calls = []
    module.forward = lambda *args: calls.append(args) or 'owned'
    monkeypatch.setitem(sys.modules, module.__name__, module)
    import hcu_adapter.features.dsa as package
    monkeypatch.setattr(package, 'hy4_sparse_indexer', module, raising=False)
    args = tuple(object() for _ in range(4))
    assert base.forward_hip(layer, *args) == 'owned'
    assert calls == [(layer, *args)]


def test_non_hy4_retains_original_rocm_path(monkeypatch):
    base, layer = make_layer()
    layer._hcu_hy4 = False
    calls = []
    monkeypatch.setattr(SparseAttnIndexer, 'forward_hip',
        lambda *args: calls.append(args) or 'native')
    args = tuple(object() for _ in range(4))
    assert base.forward_hip(layer, *args) == 'native'
    assert calls == [(layer, *args)]


@pytest.mark.parametrize("override,expected", [
    ({}, True), ({"cache_layout": None}, False), ({"cache_layout": "SHUFFLE"}, False),
    ({"cache_layout": None, "shuffled": False}, True),
    ({"cache_layout": None, "shuffled": True}, False),
    ({"cache_layout": "SHUFFLE", "shuffled": False}, False),
    ({"cache_layout": "NORMAL", "shuffled": True}, False),
    ({"cache_layout": None, "shuffled": False, "sizes": [1, MultipleOf(16)],
      "block_size": 64}, True),
    ({"cache_layout": None, "shuffled": False, "sizes": [1, MultipleOf(16)],
      "block_size": 32}, False),
    ({"cache_layout": None, "shuffled": False, "sizes": [1, MultipleOf(16)],
      "block_size": 64, "custom_ops": False}, False),
    ({"cache_layout": None, "shuffled": False, "sizes": [1, MultipleOf(16)]}, False),
    ({"cache_layout": None, "shuffled": False, "sizes": [1, 32],
      "block_size": 64}, False),
    ({"use_fp4_cache": True}, False), ({"compress_ratio": 4}, False),
    ({"skip_k_cache_insert": True}, False), ({"use_pcp": True}, False),
    ({"dcp_world_size": 2}, False), ({"candidate_blocks": object()}, False),
    ({"candidate_write": True}, False), ({"head_dim": 64}, False),
    ({"quant_block_size": 32}, False), ({"scale_fmt": "mxfp8"}, False),
    ({"k_cache": NS(head_dim=128, dtype=torch.uint8)}, False),
    ({"sizes": [64, 32]}, False), ({"sizes": []}, False), ({"sizes": [128]}, True),
    ({"custom_ops": False}, False), ({"disabled": True}, False), ({"mx": True}, False),
])
def test_normal_indexer_matches_cache_contract_at_construction(monkeypatch, override, expected):
    from hcu_adapter.features.dsa import hy4_sparse_indexer as owner
    from hcu_adapter.infra import hcu_env
    from vllm.model_executor.layers import sparse_attn_indexer as native

    cfg = NS(model_config=NS(hf_config=NS(model_type="fixture")))
    monkeypatch.setattr(reference, "_resolvers",
        {"current_config": lambda: cfg, "enabled": lambda: False})
    monkeypatch.setattr(hcu_env, "vllm_custom_ops_allowed", lambda: override.get("custom_ops", True))
    monkeypatch.setattr(owner, "op_disabled", lambda op: override.get("disabled", False))
    monkeypatch.setattr(native, "mqa_logits_use_mx_scales", lambda: override.get("mx", False))
    monkeypatch.setattr(native, "current_platform", NS(fp8_dtype=lambda: torch.float8_e4m3fn))
    backend = NS(get_supported_kernel_block_sizes=lambda spec=None: override.get("sizes", [64]))
    cache = NS(head_dim=132, dtype=torch.uint8, get_attn_backend=lambda: backend)
    if "shuffled" in override:
        cache.uses_shuffled_layout = override["shuffled"]
    cache.cache_config = NS(block_size=override.get("block_size"))
    prepared = []
    monkeypatch.setattr(owner, "prepare", prepared.append)
    monkeypatch.setattr(owner, "forward", lambda *args: "normal")
    monkeypatch.setattr(SparseAttnIndexer, "forward_hip", lambda *args: "native")

    def init(layer):
        vars(layer).update(k_cache=cache, quant_block_size=128, scale_fmt="ue8m0",
            cache_layout="NORMAL", head_dim=128, use_pcp=False, dcp_world_size=1,
            skip_k_cache_insert=False, compress_ratio=1, use_fp4_cache=False,
            candidate_blocks=None, candidate_write=False)
        vars(layer).update(override)

    monkeypatch.setattr(SparseAttnIndexer, "__init__", init)
    base, layer = make_layer()
    base.__init__(layer)
    assert prepared == ([cfg] if expected else [])
    assert layer.forward_hip(None, None, None, None) == ("normal" if expected else "native")


def test_bound_page_checked_before_core_cache_write(monkeypatch):
    from hcu_adapter.features.dsa import hy4_sparse_indexer as owner

    calls = []
    monkeypatch.setattr(owner, "prepare", lambda: lambda *args: calls.append("write"))
    cache = NS(kv_cache=torch.empty((2, 32, 132), dtype=torch.uint8))
    layer = NS(k_cache=cache, _hcu_normal_fp8=True, use_fp4_cache=False,
               compress_ratio=1, dcp_world_size=1, candidate_blocks=None)
    with pytest.raises(ValueError, match="page"):
        owner.forward(layer, None, None, None, None)
    assert not calls
    cache.kv_cache = torch.empty((4, 64, 132), dtype=torch.uint8)[::2]
    owner.forward(layer, None, None, None, None)
    assert calls == ["write"]


def test_v4_c4_routes_before_native_gfx938_rejection(monkeypatch):
    from hcu_adapter.features.dsa import deepseek_v4_indexer

    base, layer = make_layer()
    layer._hcu_dsv4_c4 = True
    calls = []
    monkeypatch.setattr(deepseek_v4_indexer, 'forward',
        lambda *args: calls.append(args) or 'v4-c4')
    arguments = tuple(object() for _ in range(4))
    assert base.forward_hip(layer, *arguments) == 'v4-c4'
    assert calls == [(layer, *arguments)]


def test_native_constructor_marks_hy4_without_enabling_v41(monkeypatch):
    from hcu_adapter.features.dsa import hy4_sparse_indexer as owner
    calls = []
    monkeypatch.setattr(owner, 'prepare', lambda cfg: calls.append('prepared'), raising=False)
    cfg = NS(model_config=NS(hf_config=NS(model_type='hy_v4')))
    monkeypatch.setattr(reference, '_resolvers',
        {'current_config': lambda: cfg, 'enabled': lambda: False})
    base = reference.build()['base']
    monkeypatch.setattr(SparseAttnIndexer, '__init__', lambda self: None)
    layer = object.__new__(base)
    base.__init__(layer)
    assert layer._hcu_hy4 is True
    assert layer._hcu_owned is False
    assert calls == ['prepared']


def test_prefill_splits_bounded_vendor_results_and_preserves_request_columns():
    from hcu_adapter.features.dsa.hy4_sparse_indexer import make_prefill
    q = torch.ones((5, 2, 4), dtype=torch.float8_e4m3fn)
    keys = torch.arange(32).reshape(8, 4).to(torch.float8_e4m3fn)
    scale = torch.arange(1, 9).float()
    weights = torch.ones((5, 2))
    starts = torch.tensor([0, 2, 1, 0, 4], dtype=torch.int32)
    ends = torch.tensor([2, 6, 4, 1, 8], dtype=torch.int32)
    calls = []
    def provider(query, keys, sf, w, begin, end):
        calls.append(query.shape[0])
        return torch.einsum('mhd,nd->mhn', query.float(), keys.float()).relu().mul(
            w[..., None]).sum(1).mul(sf)
    def compact(scores, output, begin, end, offset):
        cols = torch.arange(output.shape[1])[None] + begin[:, None]
        copied = scores.gather(1, cols.long().clamp(max=scores.shape[1] - 1))
        output[offset:offset + scores.shape[0]] = copied.masked_fill(cols >= end[:, None], -float('inf'))
    function = make_prefill(provider, compact, 2 * 8 * 4)
    result = function((q, None), (keys, scale), weights, starts, ends, 4)
    assert calls == [2, 2, 1]
    raw = torch.einsum('mhd,nd->mhn', q.float(), keys.float()).relu().sum(1) * scale
    cols = torch.arange(4)[None] + starts[:, None]
    expected = raw.gather(1, cols.long()).masked_fill(cols >= ends[:, None], -float('inf'))
    torch.testing.assert_close(result, expected)


def test_mx_precision_and_excess_memory_fail_before_vendor_call():
    from hcu_adapter.features.dsa.hy4_sparse_indexer import make_prefill
    function = make_prefill(lambda *args: pytest.fail('vendor called'), None, 4)
    q = torch.empty((2, 2, 4), dtype=torch.float8_e4m3fn)
    kv = torch.empty((8, 4), dtype=q.dtype), torch.ones(8)
    with pytest.raises(ValueError, match='folded Q'):
        function((q, torch.ones(2)), kv, None, None, None, 4)
    with pytest.raises(ValueError, match='temporary memory'):
        function((q, None), kv, None, None, None, 4)


def test_paged_uses_native_normal_layout_and_rejects_varlen_indices():
    from hcu_adapter.features.dsa.hy4_sparse_indexer import make_paged
    calls = []
    function = make_paged(lambda *args, **kw: calls.append((args, kw)) or 'native')
    query, weights = NS(shape=(2, 2, 32, 128)), NS(shape=(4, 32))
    assert function((query, None), 'kv', weights, 'lengths', 'table', None, 128) == 'native'
    assert calls == [((query, 'kv', weights, 'lengths', 'table', 128), {'cache_layout': 'NORMAL'})]
    with pytest.raises(ValueError, match='varlen'):
        function(('q', None), 'kv', 'w', 'lengths', 'table', None, 128, indices='remapping')


def test_disabled_route_does_not_publish_and_owner_loss_is_latched(monkeypatch):
    from hcu_adapter.features.dsa import hy4_sparse_indexer as owner
    monkeypatch.setattr(owner, '_state', None)
    monkeypatch.setattr(owner, '_failure', None)
    monkeypatch.setattr(owner, 'op_disabled', lambda name: True)
    monkeypatch.setattr(owner, '_build', lambda: pytest.fail('publication'))
    with pytest.raises(RuntimeError, match='disabled'):
        owner.forward(None, None, None, None, None)
    monkeypatch.setattr(owner, 'op_disabled', lambda name: False)
    provider = object()
    module = NS(fp8_mqa_logits=object())
    monkeypatch.setattr(owner, '_state', (os.getpid(), None, None, module, provider))
    with pytest.raises(RuntimeError, match='owner'):
        owner._check()
    module.fp8_mqa_logits = provider
    with pytest.raises(RuntimeError, match='owner'):
        owner._check()


def test_compiled_forward_does_not_trace_activation_lock(monkeypatch):
    from hcu_adapter.features.dsa import hy4_sparse_indexer as owner
    layer = NS(use_fp4_cache=False, compress_ratio=1, dcp_world_size=1,
               candidate_blocks=None)
    monkeypatch.setattr(owner, '_state', None)
    monkeypatch.setattr(owner, '_failure', None)
    monkeypatch.setattr(owner, '_check', lambda: None)
    def route(layer, hidden_states, q, k, weights):
        return hidden_states + weights
    monkeypatch.setattr(owner, '_build', lambda: (os.getpid(), route, None, None, None))
    # The published layer constructor must prepare the op before model tracing.
    owner.prepare()
    def run(x, weights):
        return owner.forward(layer, x, x, x, weights)
    compiled = torch.compile(run, backend='eager', fullgraph=True)
    for value in (1.0, 3.0):
        x = torch.full((4,), value)
        torch.testing.assert_close(compiled(x, x), x + x)


def test_opaque_execution_retains_health_checks(monkeypatch):
    from hcu_adapter.features.dsa import hy4_sparse_indexer as owner
    calls = []
    def check():
        calls.append('checked')
    monkeypatch.setattr(owner, '_check', check)
    guarded = owner._guard_execution(lambda value: value + 1)
    assert guarded(2) == 3
    assert calls == ['checked']
    def fail():
        raise RuntimeError('publication changed owner')
    monkeypatch.setattr(owner, '_check', fail)
    with pytest.raises(RuntimeError, match='owner'):
        guarded(2)


def test_hy4_constructor_preserves_core_piecewise_partition_boundary(monkeypatch):
    from hcu_adapter.features.dsa import hy4_sparse_indexer as owner
    from vllm.config import CompilationMode, CUDAGraphMode
    compilation = NS(mode=CompilationMode.VLLM_COMPILE,
        use_inductor_graph_partition=False,
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        splitting_ops=['vllm::sparse_attn_indexer'])
    cfg = NS(model_config=NS(hf_config=NS(model_type='hy_v4')),
             compilation_config=compilation)
    monkeypatch.setattr(reference, '_resolvers',
        {'current_config': lambda: cfg, 'enabled': lambda: False})
    monkeypatch.setattr(owner, '_check', lambda: None)
    monkeypatch.setattr(owner, '_state', (os.getpid(), None, None, None, None))
    base = reference.build()['base']
    monkeypatch.setattr(SparseAttnIndexer, '__init__', lambda self: None)
    layer = object.__new__(base)
    base.__init__(layer)
    owner.prepare(cfg)
    assert compilation.splitting_ops == [
        'vllm::sparse_attn_indexer', 'vllm::' + owner.OP_NAME]
    assert reference.OP_NAME == 'vllm::hcu_v41_fp8_indexer_reference'


@pytest.mark.parametrize('partition,mode,expected', [
    (False, 'NONE', []), (False, 'FULL', []),
    (True, 'FULL_AND_PIECEWISE', []),
    (False, 'PIECEWISE', ['vllm::hcu_hy4_sparse_attn_indexer']),
])
def test_partition_registration_preserves_other_compile_modes(monkeypatch, partition, mode, expected):
    from hcu_adapter.features.dsa import hy4_sparse_indexer as owner
    from vllm.config import CompilationMode, CUDAGraphMode
    compilation = NS(mode=CompilationMode.VLLM_COMPILE,
        use_inductor_graph_partition=partition,
        cudagraph_mode=getattr(CUDAGraphMode, mode), splitting_ops=[])
    monkeypatch.setattr(owner, '_check', lambda: None)
    monkeypatch.setattr(owner, '_state', (os.getpid(), None, None, None, None))
    owner.prepare(NS(compilation_config=compilation))
    assert compilation.splitting_ops == expected


def test_paged_accepts_legacy_fixed_normal_layout_provider():
    from hcu_adapter.features.dsa.hy4_sparse_indexer import make_paged
    calls = []
    def provider(q, cache, weights, lengths, table, max_len):
        calls.append((q, cache, weights, lengths, table, max_len))
        return 'legacy'
    query, weights = NS(shape=(2, 2, 32, 128)), NS(shape=(4, 32))
    function = make_paged(provider)
    assert function((query, None), 'kv', weights, 'lengths', 'table', None, 128) == 'legacy'
    assert calls == [(query, 'kv', weights, 'lengths', 'table', 128)]


def test_paged_overrides_optional_layout_with_normal():
    from hcu_adapter.features.dsa.hy4_sparse_indexer import make_paged
    calls = []
    def provider(q, cache, weights, lengths, table, max_len, *, cache_layout='SHUFFLE'):
        calls.append(cache_layout)
        return 'modern'
    query, weights = NS(shape=(2, 2, 32, 128)), NS(shape=(4, 32))
    assert make_paged(provider)((query, None), 'kv', weights, 'lengths', 'table', None, 128) == 'modern'
    assert calls == ['NORMAL']


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_indexer_v036_decode_and_prefill_score_dtype(dtype):
    from hcu_adapter.features.dsa.hy4_sparse_indexer import make_paged, make_prefill

    scores = torch.tensor([[1.0, 0.312, -0.24]])
    query = torch.ones(1, 1, 4, dtype=torch.float8_e4m3fn)
    weights = torch.ones(1, 1)
    paged = make_paged(lambda *args: scores)
    decode = paged((query, None), None, weights, None, None, None, 3, logits_dtype=dtype)
    torch.testing.assert_close(decode, scores.to(dtype))
    keys = torch.ones(3, 4, dtype=query.dtype)

    def compact(source, output, starts, ends, offset):
        output[offset:].copy_(source)

    prefill = make_prefill(lambda *args: scores, compact, 256)
    result = prefill((query, None), (keys, torch.ones(3)), weights,
                     torch.tensor([0]), torch.tensor([3]), 3, logits_dtype=dtype)
    torch.testing.assert_close(result, scores.to(dtype))
    with pytest.raises(ValueError, match="logits dtype"):
        paged((query, None), None, weights, None, None, None, 3, logits_dtype=torch.int8)
