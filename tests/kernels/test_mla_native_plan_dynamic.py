# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fresh scheduling and attention agree with the installed native provider."""
import pytest
import torch
import random

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or getattr(torch.cuda.get_device_properties(0), 'gcnArchName', '').split(':')[0] != 'gfx938'
    or torch.cuda.get_device_properties(0).multi_processor_count != 64,
    reason='requires the native gfx938 H64 scheduling contract',
)


@pytest.fixture(scope='module')
def packed_caches():
    import vllm._custom_ops  # Registers the packed-cache writer.

    torch.manual_seed(42)
    positions = torch.arange(256, device='cuda')
    kv = torch.randn((256, 512), device='cuda', dtype=torch.bfloat16) * .1
    cos_sin = torch.zeros((256, 64), device='cuda')
    cos_sin[:, :32] = 1
    caches = {}
    for block in (32, 64):
        cache = torch.zeros((256 // block, block, 584), device='cuda', dtype=torch.uint8)
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            kv, cache, positions, positions, cos_sin, block, None, False)
        assert cache.count_nonzero().item() > 1000
        caches[block] = cache.unsqueeze(-2)
    return caches


def _arguments(rows, has_extra, caches):
    ids = (torch.arange(128, device='cuda', dtype=torch.int32) % 256).repeat(rows, 1, 1)
    extra_ids = ((torch.arange(2048, device='cuda', dtype=torch.int32) % 256).repeat(rows, 1, 1)
                 if has_extra else None)
    return dict(
        q=torch.randn((rows, 1, 64, 512), device='cuda', dtype=torch.bfloat16) * .2,
        k_cache=caches[64], block_table=None, cache_seqlens=None,
        head_dim_v=512, softmax_scale=512**-.5, causal=False, is_fp8_kvcache=True,
        indices=ids, topk_length=torch.zeros(rows, device='cuda', dtype=torch.int32),
        extra_k_cache=caches[32] if has_extra else None,
        extra_indices_in_kvcache=extra_ids,
        extra_topk_length=torch.zeros(rows, device='cuda', dtype=torch.int32) if has_extra else None,
    )


def _counts(args, pattern):
    for name, width in (('topk_length', 128), ('extra_topk_length', 2048)):
        counts = args[name]
        if counts is None:
            continue
        if pattern == 'zero':
            counts.zero_()
        elif pattern == 'short':
            counts.fill_(1)
        elif pattern == 'uniform':
            counts.fill_(width)
        else:
            counts.random_(0, width + 1)


def _exports_plan(metadata, rows):
    plan, splits = metadata.tile_scheduler_metadata, metadata.num_splits
    if plan is None and splits is None:
        return False
    assert isinstance(plan, torch.Tensor) and isinstance(splits, torch.Tensor)
    assert plan.dtype == splits.dtype == torch.int32
    assert plan.shape == (64, 8) and splits.shape == (rows + 1,)
    return True


def _prepare(args):
    from flash_mla import flash_mla_interface as native
    from hcu_adapter.kernels.mla_native_plan_triton import prepare_native_plan

    extra = args['extra_topk_length']
    return prepare_native_plan(
        args['topk_length'], extra, 64, 128, 2048 if extra is not None else 0,
        native.flash_mla_with_kvcache, native.get_mla_metadata,
        (64, 32 if extra is not None else 0))


def _check(args, metadata, actual=None):
    from flash_mla import flash_mla_interface as native

    oracle = native.get_mla_metadata()[0]
    expected, _ = native.flash_mla_with_kvcache(tile_scheduler_metadata=oracle, **args)
    rows = args['q'].shape[0]
    if _exports_plan(oracle, rows):
        assert _exports_plan(metadata, rows)
        plan, splits = metadata.tile_scheduler_metadata, metadata.num_splits
        active = oracle.tile_scheduler_metadata[:, 0] < rows
        assert torch.equal(plan[:, 0], oracle.tile_scheduler_metadata[:, 0])
        # The final padding field and inactive parts are not consumed by attention.
        assert torch.equal(plan[active, :7], oracle.tile_scheduler_metadata[active, :7])
        assert torch.equal(splits, oracle.num_splits)
    elif actual is None:
        # Internally scheduled shapes expose no native table. Still validate
        # every Triton plan against the independent greedy reference.
        blocks = (args['topk_length'].clamp_min(1) + 63) // 64
        if args['extra_topk_length'] is not None:
            blocks += (args['extra_topk_length'] + 63) // 64
        _check_schedule(metadata.tile_scheduler_metadata, metadata.num_splits, blocks.tolist())
        metadata = _prepare(args)
        assert not _exports_plan(metadata, rows)
    else:
        assert not _exports_plan(metadata, rows)
    if actual is None:
        actual, _ = native.flash_mla_with_kvcache(tile_scheduler_metadata=metadata, **args)
        assert _exports_plan(metadata, rows) == _exports_plan(oracle, rows)
    live = args['topk_length'] > 0
    if args['extra_topk_length'] is not None:
        live = live | (args['extra_topk_length'] > 0)
    assert torch.isfinite(expected[live]).all()
    assert torch.equal(actual[live].contiguous().view(torch.uint8),
                       expected[live].contiguous().view(torch.uint8))


@pytest.mark.parametrize('rows', [1, 7, 48, 64, 65, 72, 129, 257, 513])
@pytest.mark.parametrize('has_extra', [False, True])
@pytest.mark.parametrize('pattern', ['zero', 'short', 'uniform', 'mixed'])
@torch.inference_mode()
def test_dynamic_plan_matches_native(rows, has_extra, pattern, packed_caches):
    from flash_mla import flash_mla_interface as native
    from hcu_adapter.kernels.mla_native_plan_triton import _fresh_native_plan, _plan_lanes

    args = _arguments(rows, has_extra, packed_caches)
    _counts(args, pattern)
    metadata = native.get_mla_metadata()[0]
    metadata.tile_scheduler_metadata = torch.full((64, 8), -777, device='cuda', dtype=torch.int32)
    metadata.num_splits = torch.full((rows + 1,), -777, device='cuda', dtype=torch.int32)
    _fresh_native_plan[(1,)](args['topk_length'], args['extra_topk_length'],
                           metadata.tile_scheduler_metadata, metadata.num_splits,
                           rows, has_extra, *_plan_lanes(rows), num_warps=1)
    _check(args, metadata)


@pytest.fixture(scope='module')
@torch.inference_mode()
def external_plan(packed_caches):
    from flash_mla import flash_mla_interface as native
    from hcu_adapter.kernels.mla_native_plan_triton import qualify_native_plan

    # Admission is provider-wide. A mixed provider must use fresh native
    # scheduling even for shapes that still export both fields.
    exported = []
    for rows in (1, 8, 48, 64, 65, 129):
        args = _arguments(rows, True, packed_caches)
        _counts(args, 'uniform')
        oracle = native.get_mla_metadata()[0]
        native.flash_mla_with_kvcache(tile_scheduler_metadata=oracle, **args)
        exported.append(_exports_plan(oracle, rows))
    admitted = qualify_native_plan(torch.device('cuda', 0))
    assert admitted == all(exported)
    return admitted


@pytest.mark.parametrize('rows', [7, 72, 129])
@torch.inference_mode()
def test_captured_plan_and_attention_use_changed_counts(rows, packed_caches, external_plan):
    from flash_mla import flash_mla_interface as native

    args = _arguments(rows, True, packed_caches)

    def call():
        metadata = _prepare(args)
        assert _exports_plan(metadata, rows) == external_plan
        out, _ = native.flash_mla_with_kvcache(tile_scheduler_metadata=metadata, **args)
        return metadata, out

    _counts(args, 'mixed')
    for _ in range(3):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        metadata, actual = call()
    for pattern in ('uniform', 'zero', 'mixed', 'short'):
        _counts(args, pattern)
        args['q'].normal_(std=.2)
        graph.replay()
        _check(args, metadata, actual)


def _sequential_schedule(blocks):
    """Independent greedy reference: consume each row within each part budget."""
    rows = len(blocks)
    payload = (sum(b + 5 for b in blocks) + 63) // 64 + 5
    req = block = split = cumulative = 0
    splits, plan = [0], []
    for _ in range(64):
        first_req, first_block, first_split = req, block, split
        starts_split = block != 0
        available = payload
        while req < rows and available > 0:
            remaining = blocks[req] - block
            if available >= remaining + 5:
                cumulative += split + 1
                splits.append(cumulative)
                available -= remaining + 5
                req += 1
                block = split = 0
            else:
                if available > 5:
                    block += available - 5
                    split += 1
                available = 0
        end_req = req if block else req - 1
        end_block = block if block else blocks[max(req - 1, 0)]
        ends_split = end_block != blocks[max(end_req, 0)]
        if first_req == end_req:
            starts_split = ends_split = starts_split or ends_split
        plan.append([first_req, end_req, first_block, end_block,
                     first_split, int(starts_split), int(ends_split)])
    assert req == rows
    return plan, splits


def _check_schedule(plan, splits, blocks):
    expected, expected_splits = _sequential_schedule(blocks)
    assert splits.tolist() == expected_splits
    assert plan.shape == (len(expected), 8)
    for got, want in zip(plan.tolist(), expected):
        assert got[0] == want[0]
        if want[0] < len(blocks):
            assert got[:7] == want


@pytest.mark.parametrize('rows', [1, 7, 48, 64, 65, 72, 129, 257, 513, 1025, 2049])
@torch.inference_mode()
def test_all_uniform_block_counts_and_mixed_rows(rows):
    from hcu_adapter.kernels.mla_native_plan_triton import _fresh_native_plan, _plan_lanes

    rng = random.Random(rows)
    workloads = [[b] * rows for b in range(1, 65)]
    workloads += [[rng.randrange(1, 65) for _ in range(rows)] for _ in range(20)]
    for blocks in workloads:
        main = torch.tensor([min(b, 32) * 64 for b in blocks], device='cuda', dtype=torch.int32)
        extra = torch.tensor([max(b - 32, 0) * 64 for b in blocks], device='cuda', dtype=torch.int32)
        plan = torch.full((64, 8), -777, device='cuda', dtype=torch.int32)
        splits = torch.full((rows + 1,), -777, device='cuda', dtype=torch.int32)
        _fresh_native_plan[(1,)](main, extra, plan, splits, rows, True, *_plan_lanes(rows), num_warps=1)
        _check_schedule(plan, splits, blocks)
