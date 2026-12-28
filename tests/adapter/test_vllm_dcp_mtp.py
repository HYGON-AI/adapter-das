# SPDX-License-Identifier: Apache-2.0
"""Exercise the v0.36 metadata builder without creating an HCU process group."""

from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip("vllm", minversion="0.36.0")
from vllm.model_executor.layers.attention import mla_attention as mla
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.ops.dcp import mask_dcp_empty_shards_

from hcu_adapter.bridges import vllm_dcp_mtp as trial


@pytest.fixture(autouse=True)
def _enable_candidate(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")


def _builder(monkeypatch, rank=0, method="mtp", size=2, interleave=1, *,
             pcp=False, sharded=True, noncausal=False, native=False,
             asynchronous=True, full=False, native_varlen=False):
    monkeypatch.setattr(trial, "get_dcp_group", lambda: NS(rank_in_group=rank))
    monkeypatch.setattr(mla, "PIN_MEMORY", False)
    backend = trial.TritonMLABackend if native else trial.HcuTritonMLABackend
    cls = backend.get_builder_cls()
    b = cls.__new__(cls)
    b.vllm_config = NS(
        parallel_config=NS(decode_context_parallel_size=size,
                           prefill_context_parallel_size=2 if pcp else 1),
        scheduler_config=NS(async_scheduling=asynchronous, max_num_seqs=4,
                            max_num_batched_tokens=16),
        compilation_config=NS(cudagraph_mode=NS(has_full_cudagraphs=lambda: full)),
        speculative_config=NS(method=method, num_speculative_tokens=3,
                              max_num_new_slots_for_drafting=0) if method else None,
    )
    b.kv_cache_spec = NS(dcp_sharded=sharded)
    b.dcp_world_size = size if sharded else 1
    b.cp_kv_cache_interleave_size = b.dcp_local_block_size = interleave
    b.dcp_virtual_block_size = size * interleave
    b.use_pcp = pcp
    b.non_causal_multi_token_decode = noncausal
    b.device = torch.device("cpu")
    b.metadata_cls = mla.MLACommonMetadata
    b.model_config = NS(dtype=torch.bfloat16, get_head_size=lambda: 576)
    b.q_data_type = torch.bfloat16
    b._prefill_backend = NS(get_name=lambda: "TEST", prepare_metadata=lambda _: None)
    b.chunked_prefill_workspace = b.dcp_manager = None
    b.chunked_prefill_workspace_size = 4096
    b.page_size = 16
    b._init_reorder_batch_threshold(1, True, native_varlen)
    return b


def _batch(widths, exact, optimistic, rank=0, device="cpu"):
    boundaries = torch.tensor([0, *widths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    lens = torch.tensor(exact, dtype=torch.int32, device=device)
    return CommonAttentionMetadata(
        num_reqs=len(widths), num_actual_tokens=sum(widths),
        max_query_len=max(widths), max_seq_len=max(optimistic),
        query_start_loc=boundaries.to(device), query_start_loc_cpu=boundaries,
        seq_lens=lens, seq_lens_cpu_upper_bound=torch.tensor(optimistic, dtype=torch.int32),
        dcp_local_seq_lens=(lens + 1 - rank) // 2,
        block_table_tensor=torch.arange(2 * len(widths), dtype=torch.int32,
                                        device=device).view(-1, 2),
        slot_mapping=torch.arange(sum(widths), device=device),
    )


@pytest.mark.parametrize("rank,expected", [(0, [4, 5, 5, 6]), (1, [4, 4, 5, 5])])
def test_rejected_drafts_are_never_context(monkeypatch, rank, expected):
    seen = []
    monkeypatch.setattr(mla, "build_mla_chunked_context_metadata",
                        lambda **kw: seen.extend(kw["context_lens_cpu"].tolist()))
    batch = _batch([4], [11], [14], rank)
    old = _builder(monkeypatch, rank, native=True)
    assert old.reorder_batch_threshold == 1
    assert old.build(0, batch).num_prefills == 1
    assert seen == [10]  # 7 actual history tokens and 3 unaccepted placeholders.
    new = _builder(monkeypatch, rank)
    assert new.reorder_batch_threshold == 4
    for upper in (11, 12, 13, 14):
        batch.seq_lens_cpu_upper_bound.fill_(upper)
        result = new.build(0, batch)
        assert result.num_prefills == 0
        assert result.num_decode_tokens == result.num_decodes == result.num_reqs == 4
        assert result.decode.dcp_tot_seq_lens.tolist() == [8, 9, 10, 11]
        assert result.decode.seq_lens.tolist() == expected
        assert result.query_start_loc.tolist() == [0, 1, 2, 3, 4]
        assert result.slot_mapping is batch.slot_mapping
    assert seen == [10]
    assert batch.query_start_loc.tolist() == [0, 4]
    assert batch.seq_lens.tolist() == [11]


@pytest.mark.parametrize("interleave", [1, 2, 4])
def test_mixed_batch_retains_real_prefill_and_empty_rank_mask(monkeypatch, interleave):
    seen = []
    monkeypatch.setattr(mla, "build_mla_chunked_context_metadata",
                        lambda **kw: seen.extend(kw["context_lens_cpu"].tolist()))
    visible = [1, 2, 3, 4, 8, 9, 13]
    for rank in range(2):
        batch = _batch([4, 2, 1, 9], [4, 9, 13, 17], [7, 11, 14, 17], rank)
        result = _builder(monkeypatch, rank, interleave=interleave).build(0, batch)
        assert result.num_decodes == 7 and result.num_prefills == 1
        assert result.query_start_loc.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 16]
        assert result.prefill.query_start_loc.tolist() == [0, 9]
        assert result.prefill.block_table.tolist() == [[6, 7]]
        assert result.decode.block_table[:, 0].tolist() == [0, 0, 0, 0, 2, 2, 4]
        assert result.decode.dcp_tot_seq_lens.tolist() == visible
        expected = [sum(i // interleave % 2 == rank for i in range(n)) for n in visible]
        assert result.decode.seq_lens.tolist() == expected
        lse = torch.zeros(7, 2)
        mask_dcp_empty_shards_(lse, result.decode.seq_lens,
                               result.query_start_loc[:result.num_decodes + 1])
        assert torch.isneginf(lse[:, 0]).tolist() == [x == 0 for x in expected]
    assert seen == [8, 8]


@pytest.mark.parametrize("options", [
    dict(size=1), dict(method="eagle"), dict(noncausal=True),
    dict(sharded=False), dict(pcp=True), dict(method=None), dict(native_varlen=True),
])
def test_other_owners_keep_native_threshold(monkeypatch, options):
    old = _builder(monkeypatch, native=True, **options)
    new = _builder(monkeypatch, **options)
    assert not new._dcp_mtp
    assert new.reorder_batch_threshold == old.reorder_batch_threshold
    assert new.query_len_support == old.query_len_support
    assert trial.HcuTritonMLABackend.get_impl_cls() is trial.TritonMLABackend.get_impl_cls()


def test_cached_backend_checks_each_builder_config(monkeypatch):
    # All these runs share Core's selector key. Change only per-run inputs.
    for asynchronous, full, active in (
        (False, False, False),
        (True, False, True),
        (True, True, True),
        (False, True, False),
        (False, False, False),
        (True, False, True),
    ):
        builder = _builder(monkeypatch, asynchronous=asynchronous, full=full)
        assert builder._dcp_mtp is active
        assert builder.reorder_batch_threshold == (4 if active else 1)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    off = _builder(monkeypatch, full=True)
    assert not off._dcp_mtp
    assert off.reorder_batch_threshold == 1


@pytest.mark.parametrize("asynchronous,ops,sharded,single", [
    (True, True, True, False), (False, True, True, True),
    (True, False, True, True), (False, False, False, False),
])
def test_sharded_capability_matches_verification(monkeypatch, asynchronous, ops, sharded, single):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", str(int(ops)))
    builder = _builder(monkeypatch, asynchronous=asynchronous, sharded=sharded)
    support = builder.get_cudagraph_support(builder.vllm_config, builder.kv_cache_spec)
    expected = (trial.AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
                if single else trial.AttentionCGSupport.UNIFORM_BATCH)
    assert support == expected
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert _builder(monkeypatch)._dcp_mtp


def _row_fields(metadata):
    decode = metadata.decode
    return decode.block_table, decode.seq_lens, decode.dcp_tot_seq_lens, metadata.query_start_loc


def _pointers(metadata):
    return tuple(t.data_ptr() for t in _row_fields(metadata))


def _check_rank_one(fields, lengths, block_offset):
    blocks, local, total, starts = fields
    visible = [n for end in lengths for n in range(end - 3, end + 1)]
    assert total.tolist() == visible
    assert local.tolist() == [n // 2 for n in visible]
    assert starts.tolist() == list(range(len(visible) + 1))
    assert blocks.tolist() == [
        [block_offset + 2 * i, block_offset + 2 * i + 1]
        for i in range(len(lengths)) for _ in range(4)
    ]


def test_full_rows_keep_capture_addresses_across_bucket_switches(monkeypatch):
    builder = _builder(monkeypatch, rank=1, full=True)
    small = builder.build_for_cudagraph_capture(_batch([4], [11], [14], 1))
    _check_rank_one(_row_fields(small), [11], 0)
    large = builder.build_for_cudagraph_capture(_batch([4, 4], [12, 9], [15, 12], 1))
    assert _pointers(small) == _pointers(large)
    for lengths, offset in (([14], 20), ([4, 11], 40), ([9], 60)):
        batch = _batch([4] * len(lengths), lengths, [n + 3 for n in lengths], 1)
        batch.block_table_tensor.add_(offset)
        live = builder.build(0, batch)
        captured = small if len(lengths) == 1 else large
        assert _pointers(live) == _pointers(captured)
        # Read the original references retained by the captured forward.
        _check_rank_one(_row_fields(captured), lengths, offset)


def test_full_rows_clear_padded_request_in_same_bucket(monkeypatch):
    builder = _builder(monkeypatch, rank=1, full=True)
    captured = builder.build_for_cudagraph_capture(_batch([4, 4], [12, 9], [15, 12], 1))
    padded = _batch([4, 4], [11, 0], [14, 0], 1)
    padded.query_start_loc[-1] = padded.query_start_loc_cpu[-1] = 4
    live = builder.build(0, padded)
    assert _pointers(live) == _pointers(captured)
    assert captured.decode.dcp_tot_seq_lens.tolist() == [8, 9, 10, 11, 0, 0, 0, 0]
    assert captured.decode.seq_lens.tolist() == [4, 4, 5, 5, 0, 0, 0, 0]


@pytest.mark.parametrize("limit,value", [("max_num_seqs", 1), ("max_num_batched_tokens", 4)])
def test_full_rows_never_reallocate_a_captured_bucket(monkeypatch, limit, value):
    builder = _builder(monkeypatch, rank=1, full=True)
    setattr(builder.vllm_config.scheduler_config, limit, value)
    small = builder.build_for_cudagraph_capture(_batch([4], [11], [14], 1))
    with pytest.raises(RuntimeError, match="reserved graph shape"):
        builder.build(0, _batch([4, 4], [14, 4], [17, 7], 1))
    assert _pointers(builder.build(0, _batch([4], [14], [17], 1))) == _pointers(small)
    _check_rank_one(_row_fields(small), [14], 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a device")
def test_full_replay_reads_metadata_built_outside_the_graph(monkeypatch):
    builder = _builder(monkeypatch, rank=1, full=True)
    builder.device = torch.device("cuda")

    def consume(metadata):
        fields = _row_fields(metadata)
        lse = torch.zeros(metadata.num_decode_tokens, 2, device=builder.device)
        mask_dcp_empty_shards_(lse, metadata.decode.seq_lens, metadata.query_start_loc)
        return tuple(t.clone() for t in fields), lse

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    buckets = {}
    for size in (1, 2):
        with torch.cuda.stream(stream):
            batch = _batch([4] * size, [11] * size, [14] * size, 1, device="cuda")
            captured = builder.build_for_cudagraph_capture(batch)
            consume(captured)
        graph = torch.cuda.CUDAGraph()
        # MRV2 captures the consumer, not the builder that prepares its inputs.
        with torch.cuda.graph(graph, stream=stream):
            fields, lse = consume(captured)
        buckets[size] = graph, captured, fields, lse
    torch.cuda.current_stream().wait_stream(stream)

    for lengths, offset in (([14], 20), ([4, 11], 40), ([9], 60)):
        graph, captured, fields, lse = buckets[len(lengths)]
        batch = _batch([4] * len(lengths), lengths, [n + 3 for n in lengths], 1, device="cuda")
        batch.block_table_tensor.add_(offset)
        live = builder.build(0, batch)
        assert _pointers(live) == _pointers(captured)
        graph.replay()
        _check_rank_one(fields, lengths, offset)
        assert torch.isneginf(lse[:, 0]).tolist() == [n == 0 for n in fields[1].tolist()]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a device")
def test_changed_input_row_capture(monkeypatch):
    builder = _builder(monkeypatch, rank=1)
    builder.device = torch.device("cuda")
    batch = _batch([4], [11], [14], 1, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        metadata = builder.build(0, batch)
    torch.cuda.current_stream().wait_stream(stream)
    assert metadata.decode.seq_lens.tolist() == [4, 4, 5, 5]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = builder.build(0, batch)
    batch.seq_lens.fill_(14)
    batch.block_table_tensor.add_(20)
    graph.replay()
    assert result.decode.seq_lens.tolist() == [5, 6, 6, 7]
    assert result.decode.block_table.tolist() == [[20, 21]] * 4
