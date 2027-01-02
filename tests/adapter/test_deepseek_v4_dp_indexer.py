"""C4 owner admission and unchanged Core arguments; GPU numerics are separate."""

from types import SimpleNamespace as Namespace

import pytest
import torch

from hcu_adapter.features.dsa import deepseek_v4_dp_indexer as owner


@pytest.fixture(autouse=True)
def target_hardware(monkeypatch):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: Namespace(detected=True, architecture='gfx938'))


def config():
    return Namespace(
        cache_config=Namespace(cache_dtype='fp8_ds_mla'),
        model_config=Namespace(hf_config=Namespace(
            model_type='deepseek_v4', hidden_size=4096, index_n_heads=64,
            index_head_dim=128, index_topk=512,
        )),
        parallel_config=Namespace(
            tensor_parallel_size=1, data_parallel_size=8,
            enable_expert_parallel=True, prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )


def layer():
    return Namespace(
        compress_ratio=4, use_fp4_cache=False, skip_k_cache_insert=True,
        head_dim=128, topk_tokens=512, quant_block_size=128, scale_fmt='ue8m0',
        candidate_blocks=None, candidate_block_size=0, candidate_write=False,
        k_cache=Namespace(prefix='probe', kv_cache=torch.empty(0)),
        max_model_len=1048576, max_total_seq_len=8192,
        topk_indices_buffer=torch.empty((2, 512), dtype=torch.int32),
    )


@pytest.mark.parametrize('field,value', [
    ('model_type', 'deepseek_v41'), ('hidden_size', 5120),
    ('index_n_heads', 32), ('index_head_dim', 64), ('index_topk', 2048),
])
def test_foreign_profiles_are_not_admitted(field, value):
    candidate = config()
    assert owner.matches(candidate)
    setattr(candidate.model_config.hf_config, field, value)
    assert not owner.matches(candidate)


def test_prepare_preserves_configuration_and_publishes_only_native_op(monkeypatch):
    from hcu_adapter.bridges import vllm
    from vllm import envs

    monkeypatch.setattr(envs, 'environment_variables', dict(envs.environment_variables))
    monkeypatch.setattr(vllm, 'detect_hcu', lambda: Namespace(detected=True, architecture='gfx938'))
    calls = []
    monkeypatch.setattr(owner, 'ensure_native_operator', lambda: calls.append('register'))
    candidate = config()
    owner.prepare(layer(), candidate)
    assert calls == ['register']
    assert candidate.parallel_config.data_parallel_size == 8
    assert candidate.parallel_config.tensor_parallel_size == 1
    assert envs.compile_factors()[owner._FACTOR] == owner.implementation_identity()


@pytest.mark.parametrize('field,value', [
    ('tensor_parallel_size', 8), ('data_parallel_size', 4),
    ('enable_expert_parallel', False), ('prefill_context_parallel_size', 2),
    ('decode_context_parallel_size', 2),
])
def test_parallel_qualification_is_narrow(monkeypatch, field, value):
    from hcu_adapter.bridges import vllm

    monkeypatch.setattr(vllm, 'detect_hcu', lambda: Namespace(detected=True, architecture='gfx938'))
    candidate = config()
    setattr(candidate.parallel_config, field, value)
    with pytest.raises(ValueError, match='TP1/DP8/EP'):
        owner.prepare(layer(), candidate)


def test_forward_preserves_core_cache_and_output_ownership(monkeypatch):
    candidate = layer()
    calls = []
    monkeypatch.setattr(torch.ops.vllm, 'hcu_dsv4_c4_sparse_indexer',
                        lambda *args, **kwargs: calls.append((args, kwargs)) or candidate.topk_indices_buffer,
                        raising=False)
    query = torch.zeros((2, 64, 128), dtype=torch.float8_e4m3fn)
    weights = torch.ones((2, 64))
    hidden = torch.empty((2, 4096))
    result = owner.forward(candidate, hidden, query, None, weights)
    assert result is candidate.topk_indices_buffer
    arguments, keywords = calls[0]
    assert arguments[0] is hidden and arguments[2] is candidate.k_cache.kv_cache
    assert arguments[3] is query and arguments[4] is None and arguments[5] is weights
    assert arguments[10:12] == (1048576, 8192)
    assert arguments[12] is candidate.topk_indices_buffer
    assert keywords == {'skip_k_cache_insert': True, 'compress_ratio': 4}


def test_existing_core_native_operator_is_not_replaced(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(torch.ops.vllm, 'rocm_aiter_sparse_attn_indexer', sentinel, raising=False)
    owner.ensure_native_operator()
    assert torch.ops.vllm.rocm_aiter_sparse_attn_indexer is sentinel


def test_profile_workspace_reserves_reduced_logits_without_architecture_spoofing():
    calls = []
    manager = Namespace(get_simultaneous=lambda *requests: calls.append(requests))
    owner._C4Workspace(manager).get_simultaneous(((64, 8, 1048576), torch.float32))
    assert calls == [(((8, 1048576), torch.float32),)]
    owner._C4Workspace(manager).get_simultaneous(((8192, 128), torch.uint8))
    assert calls[-1] == (((8192, 128), torch.uint8),)


def test_private_operator_preserves_core_function_and_platform_flags():
    import inspect
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core

    original = core.rocm_aiter_sparse_attn_indexer
    flags = core._ON_GFX942, core._ON_GFX950
    implementation = inspect.unwrap(owner._native_operator())
    assert core.rocm_aiter_sparse_attn_indexer is original
    assert (core._ON_GFX942, core._ON_GFX950) == flags
    assert implementation.__code__ is inspect.unwrap(original).__code__
    assert implementation.__globals__ is not inspect.unwrap(original).__globals__
    private = implementation.__globals__['rocm_fp8_mqa_logits']
    assert private.__globals__['fp8_mqa_logits_torch'] is owner._bounded_prefill
    assert core.rocm_fp8_mqa_logits.__globals__['fp8_mqa_logits_torch'] is core.fp8_mqa_logits_torch


def test_tp_preserves_core_workspace_and_single_token_decode(monkeypatch):
    import inspect
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core

    monkeypatch.setattr(rocm_aiter_ops, 'is_enabled', lambda: True)
    monkeypatch.setattr(core, 'paged_mqa_logits_module', lambda: object())
    monkeypatch.setattr(core, '_USE_FUSED_PAGED_MQA_LOGITS', False)
    private = inspect.unwrap(owner._native_operator(tp=True)).__globals__
    scorer = private['rocm_fp8_paged_mqa_logits']
    assert not private['_USE_FUSED_PAGED_MQA_LOGITS']
    monkeypatch.setattr(core, 'rocm_fp8_paged_mqa_logits', lambda *args, **kwargs: 'core')
    cache = torch.empty(1, 64, 1, 132, dtype=torch.uint8)
    for tokens, ratio in ((1, 4), (2, 1), (4, 4)):
        q = torch.empty(1, tokens, 64, 128)
        assert scorer(q, cache, None, None, None, None, 64, compress_ratio=ratio) == 'core'
    monkeypatch.setattr(core, 'rocm_fp8_paged_mqa_logits_triton', lambda *args: 'flat')
    q = torch.empty(1, 2, 64, 128)
    assert scorer(q, cache, None, None, None, None, 64, compress_ratio=4) == 'flat'
    with pytest.raises(ValueError, match='64-aligned'):
        scorer(q, cache[:, :32], None, None, None, None, 64, compress_ratio=4)
    assert private['current_workspace_manager'] is core.current_workspace_manager


@pytest.mark.parametrize('tp,aiter', [(False, False), (True, False), (True, True)])
def test_c4_profile_reserves_only_the_selected_scorer_workspace(monkeypatch, tp, aiter):
    import inspect
    from vllm.model_executor.layers.indexer_topk import RADIX_TOPK_WORKSPACE_SIZE
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core

    calls = []

    def reserve(*requests):
        calls.append(requests)
        return [torch.empty(shape, dtype=dtype, device='meta') for shape, dtype in requests]

    monkeypatch.setattr(owner, '_has_aiter_paged_mqa', lambda _: aiter)
    monkeypatch.setattr(core, '_USE_FUSED_PAGED_MQA_LOGITS', False)
    monkeypatch.setattr(core, 'get_forward_context', lambda: Namespace(attn_metadata=None))
    monkeypatch.setattr(core, 'current_workspace_manager', lambda: Namespace(get_simultaneous=reserve))
    indexer = inspect.unwrap(owner._native_operator(tp=tp))
    rows, width = 1024, 1048576
    with torch.device('meta'):
        indexer(torch.empty(rows, 1), 'c4', None, torch.empty(rows, 64, 128),
                None, torch.empty(rows, 64), 128, 'ue8m0', 512, 128, width,
                8192, None, skip_k_cache_insert=True, compress_ratio=4)
    expected = (((64, rows, width), torch.float32),) if aiter else (
        ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8), ((rows, width), torch.float32))
    assert calls[-1] == expected
    assert core._USE_FUSED_PAGED_MQA_LOGITS is False


@pytest.mark.parametrize("heads,seqs,drafts,width", [(64, 256, 5, 262144), (16, 32, 3, 8192)])
def test_reference_profile_reduces_heads_before_reserving_logits(monkeypatch, heads, seqs, drafts, width):
    from vllm.model_executor.layers.indexer_topk import RADIX_TOPK_WORKSPACE_SIZE
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core
    from hcu_adapter.features.dsv41.v41_fp8_indexer import _decode_profile

    calls = []

    def reserve(*requests):
        calls.append(requests)
        return [torch.empty(shape, dtype=dtype, device="meta") for shape, dtype in requests]

    cfg = Namespace(scheduler_config=Namespace(max_num_seqs=seqs),
                    speculative_config=Namespace(num_speculative_tokens=drafts))
    monkeypatch.setattr(core, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(core, "_USE_FUSED_PAGED_MQA_LOGITS", False)
    monkeypatch.setattr(core, "get_forward_context", lambda: Namespace(attn_metadata=None))
    monkeypatch.setattr(core, "current_workspace_manager", lambda: Namespace(get_simultaneous=reserve))
    profile, allocate = _decode_profile(core.rocm_aiter_sparse_attn_indexer)
    rows = seqs * (1 + drafts)
    with torch.device("meta"):
        profile(torch.empty(4096, 1), "query", None, torch.empty(4096, heads, 128),
                None, torch.empty(4096, heads), 128, "ue8m0", 512, 128, width,
                8192, None, skip_k_cache_insert=True, compress_ratio=2)
    assert calls[-1] == (((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8), ((rows, width), torch.float32))
    assert allocate is core._decode_logits_workspace
    assert core._USE_FUSED_PAGED_MQA_LOGITS is False


def test_reference_reused_logits_clear_padding_and_reject_bad_workspace(monkeypatch):
    from hcu_adapter.features.dsv41 import v41_fp8_indexer_triton as impl

    # Leave the last two columns unwritten just like the live-length kernel.
    def launch(q, cache, scales, weights, requests, ends, tables, logits, *args, **kwargs):
        logits[:, :2] = 7

    monkeypatch.setattr(impl, "_paged_scores", {(2, 1): launch})
    ids = torch.zeros(2, dtype=torch.int32)
    inputs = (torch.zeros(2, 4, 128), torch.zeros(1, 16, 132), torch.ones(2, 4),
              ids + 2, ids[:, None], ids, 4)
    output = torch.ones(2, 4)
    assert impl.paged_logits(*inputs, workspace=lambda r, w: output) is output
    assert (output[:, :2] == 7).all() and torch.isneginf(output[:, 2:]).all()
    for bad in (output.T, output.half(), torch.ones(4, 2).T):
        with pytest.raises(RuntimeError, match="workspace layout"):
            impl.paged_logits(*inputs, workspace=lambda r, w: bad)


@pytest.mark.parametrize('enabled', [False, True])
def test_tp_without_paged_aiter_binds_reduced_profile_and_scorer(monkeypatch, enabled):
    import inspect
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core

    def missing():
        assert enabled
        raise ModuleNotFoundError(name='aiter.ops.triton')

    monkeypatch.setattr(rocm_aiter_ops, 'is_enabled', lambda: enabled)
    monkeypatch.setattr(rocm_aiter_ops, 'is_rdna_aiter_enabled', lambda: False)
    monkeypatch.setattr(core, 'paged_mqa_logits_module', missing)
    monkeypatch.setattr(core, 'rocm_fp8_paged_mqa_logits_triton', lambda *args: 'flat')
    monkeypatch.setattr(core, '_USE_FUSED_PAGED_MQA_LOGITS', False)
    private = inspect.unwrap(owner._native_operator(tp=True)).__globals__
    assert private['_USE_FUSED_PAGED_MQA_LOGITS'] is True
    assert core._USE_FUSED_PAGED_MQA_LOGITS is False
    assert private['_decode_logits_workspace'] is core._decode_logits_workspace
    scorer = private['rocm_fp8_paged_mqa_logits']
    # A late capability change must not switch to a per-head workspace.
    monkeypatch.setattr(owner, '_has_aiter_paged_mqa', lambda _: pytest.fail('re-probe'))
    cache = torch.empty(1, 64, 1, 132, dtype=torch.uint8)
    for tokens in (1, 2, 4, 6):
        q = torch.empty(6, tokens, 64, 128)
        assert scorer(q, cache, None, None, None, None, 64, compress_ratio=4) == 'flat'
    with pytest.raises(ValueError, match='64-aligned'):
        scorer(q, cache[:, :32], None, None, None, None, 64, compress_ratio=4)


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason='requires HCU')
@pytest.mark.parametrize('stride', [8448, 8640])
@pytest.mark.parametrize('batch,tokens,enabled', [
    (1, 2, False),
    (2, 4, False),
    # Ordinary decode and flattened DSpark3/5 with AITER disabled or unavailable.
    *[(rows, 1, enabled) for rows in (1, 4, 6) for enabled in (False, True)],
])
def test_tp_c4_graph(monkeypatch, stride, batch, tokens, enabled):
    import inspect
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core

    def unexpected(*args, **kwargs):
        pytest.fail('C4 without paged AITER must avoid the Core Torch fallback')

    monkeypatch.setattr(rocm_aiter_ops, 'is_enabled', lambda: enabled)
    monkeypatch.setattr(rocm_aiter_ops, 'is_rdna_aiter_enabled', lambda: False)
    monkeypatch.setattr(core, 'paged_mqa_logits_module', lambda: None)

    monkeypatch.setattr(core, 'rocm_fp8_paged_mqa_logits', unexpected)
    scorer = inspect.unwrap(owner._native_operator(tp=True)).__globals__['rocm_fp8_paged_mqa_logits']
    rows = batch * tokens
    # Core 0.36 reserves both radix TopK scratch and logits. Keep the real
    # manager alive across warmup, capture and changed-input replays.
    from vllm.v1.worker.workspace import WorkspaceManager

    manager = WorkspaceManager(torch.device('cuda', torch.cuda.current_device()))
    monkeypatch.setattr(core, 'current_workspace_manager', lambda: manager)
    raw = torch.zeros(40, stride, device='cuda', dtype=torch.uint8)
    cache = raw[:, :8448].view(40, 64, 1, 132)
    dtype = core.current_platform.fp8_dtype()
    raw[:, :8192].view(dtype).fill_(1)
    scales = raw[:, 8192:8448].view(torch.float32)
    scales.copy_(torch.arange(1, 2561, device='cuda').view(40, 64))
    q = torch.ones(batch, tokens, 64, 128, device='cuda').to(dtype)
    weights = torch.full((rows, 64), 1 / 8192, device='cuda')
    lengths = torch.empty((batch, tokens), dtype=torch.int32, device='cuda')
    tables = torch.arange(40, device='cuda', dtype=torch.int32).repeat(batch, 1)
    lengths.fill_(2048)

    def run():
        return scorer(q, cache, weights, lengths, tables, None, 2560, compress_ratio=4)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        logits = run()
    for end in (2048, 2560):
        sizes = range(end - rows + 1, end + 1)
        lengths.copy_(torch.tensor(list(sizes), device='cuda').view(batch, tokens))
        graph.replay()
        for row, length in enumerate(sizes):
            expected = scales.index_select(0, tables[row // tokens].long()).flatten()
            actual = logits[row, :length]
            torch.testing.assert_close(actual, expected[:length])
            for k in (512, 1024):
                assert torch.equal(actual.topk(k).indices, expected[:length].topk(k).indices)
        tables.copy_(tables.flip(1))


def test_compile_factor_tracks_lightop_source(monkeypatch):
    from pathlib import Path

    original = owner.implementation_identity()
    read = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda path: (
        b'changed provider' if path.name == 'vllm_prefill_mqa_lightop.py' else read(path)))
    assert owner.implementation_identity() != original


@pytest.mark.parametrize('tp', [True, False])
def test_64k_prefill_without_aiter_bounds_head_scores(monkeypatch, tp):
    import inspect
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core

    monkeypatch.setattr(rocm_aiter_ops, 'is_enabled', lambda: False)
    monkeypatch.setattr(rocm_aiter_ops, 'is_rdna_aiter_enabled', lambda: False)
    scorer = inspect.unwrap(owner._native_operator(tp=tp)).__globals__['rocm_fp8_mqa_logits']
    chunks = []

    def record(queries, kv, weights, starts, ends):
        chunks.append(len(queries))
        assert len(queries) == len(weights) == len(starts) == len(ends)
        return queries.new_empty((len(queries), len(kv[0])), dtype=torch.float32)

    monkeypatch.setattr(core, 'fp8_mqa_logits_torch', record)
    with torch.device('meta'):
        logits = scorer(torch.empty(8192, 64, 128), (torch.empty(16384, 128), torch.empty(16384)),
                        torch.empty(8192, 64), torch.empty(8192), torch.empty(8192))
    assert logits.shape == (8192, 16384)
    assert sum(chunks) == 8192 and max(chunks) * 64 * 16384 * 4 <= 32 * 1024**2


def test_prefill_chunk_tail_matches_core_topk(monkeypatch):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as core

    monkeypatch.setattr(owner, '_HEAD_SCORES_BYTES', 2 * 4 * 17 * 4)
    args = (torch.randn(5, 4, 8), (torch.randn(17, 8), torch.rand(17, 1)),
            torch.randn(5, 4), torch.arange(5), torch.arange(13, 18))
    expected = core.fp8_mqa_logits_torch(*args)
    actual = owner._bounded_prefill(*args)
    torch.testing.assert_close(actual, expected)
    assert torch.equal(actual.topk(4).indices, expected.topk(4).indices)
