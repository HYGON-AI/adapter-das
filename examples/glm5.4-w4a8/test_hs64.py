# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
import pytest
import torch
from hcu_adapter.features.glm54.hs_cache import Owners, PREFIX, TAIL, RING, SparseWave
from hcu_adapter.features.glm54.serving import native_widths


def test_leases():
    bank = Owners(8)
    def batch(n):
        return {str(i): (([123],), PREFIX) for i in range(n)}
    assert list(bank.update([], batch(8)).values()) == list(range(8))
    with pytest.raises(ValueError):
        bank.update([], batch(1))
    assert bank.update(['0', '3'], {'new': (([23],), PREFIX)}) == {'new': 0}
    assert bank.update([], {'next': (([11],), PREFIX)}) == {'next': 3}
    with pytest.raises(ValueError):
        bank.update(['3'], {'x': (([21],), PREFIX-1)})


def test_buckets():
    assert native_widths(8, True, True) == [4, 8, 12, 16, 32]
    with pytest.raises(ValueError):
        native_widths(8, True)


def test_reorder_verify_and_padding():
    s = NS(directory=torch.tensor([-1, 1, 0]), count=2, cols=torch.arange(-127, 1))
    table = torch.tensor([[1], [1], [1], [1], [2], [2], [0], [0]])
    pos = torch.tensor([PREFIX+i for i in range(4)] + [PREFIX+131, PREFIX+132, 0, 0])
    wave = SparseWave(s, table, pos > 0, pos)
    assert wave.owner.tolist() == [1,1,1,1,0,0,-1,-1]
    assert wave.first.tolist() == [True, False, False, False, True, False, False, False]
    assert wave.tail.tolist() == [TAIL, TAIL+1, TAIL+2, TAIL+3, 131, 132, 2*TAIL+6, 2*TAIL+7]
    assert wave.window[1:4].tolist() == [RING+(PREFIX+i)%RING for i in (1,2,3)]
    assert not set(wave.read[0].tolist()) & set(wave.window[1:4].tolist())
    pos[0] += 1
    assert SparseWave(s,table,pos>0,pos).tail[0] == wave.tail[1]


def test_real_prompt_boundary_and_window():
    s = NS(directory=torch.tensor([-1, 0]), count=1, cols=torch.arange(-127, 1),
           real=True, prefix=16)
    pos = torch.tensor([0, 15, 16, 17, 0])
    table = torch.tensor([[1], [1], [1], [1], [0]])
    wave = SparseWave(s, table, table[:, 0] > 0, pos)
    assert wave.tail.tolist() == [TAIL, TAIL + 1, 0, 1, TAIL + 4]
    assert wave.read[1, :18].tolist() == list(range(16)) + [15, 15]
    assert wave.first.tolist() == [True, False, False, False, False]


def test_lease_failure_is_atomic():
    bank = Owners(2)
    bank.update([], {"a": (([11],), PREFIX)})
    with pytest.raises(ValueError):
        bank.update(["a"], {"b": (([12],), PREFIX), "bad": (([],), PREFIX)})
    assert bank.live == {"a": 0}


def test_split_32_retains_order_and_masks():
    from hcu_adapter.features.glm54.native_dp import NativeDP
    seen = []

    def forward(x, pos, table, slots):
        seen.append((pos.clone(), table.clone(), slots.clone()))
        return x + 1

    bucket = NS(width=16, runner=NS(hs=object()), forward=forward)
    x = torch.arange(32)
    slots = x.masked_fill(x > 24, -1)
    rows = (x // 4)[:, None]
    y = NativeDP._run_bucket(bucket, x, x + PREFIX, rows, slots)
    assert torch.equal(y, x + 1)
    assert len(seen) == 2
    for parts, original in zip(zip(*seen), (x + PREFIX, rows, slots)):
        assert torch.equal(torch.cat(parts), original)
    bucket.runner.hs = None
    with pytest.raises(ValueError):
        NativeDP._run_bucket(bucket, x, x + PREFIX, rows, slots)


def test_post_capture_registration(monkeypatch):
    from hcu_adapter.features.glm54 import native_dp
    from vllm.config import CUDAGraphMode
    calls = []
    runner = object.__new__(native_dp.NativeDP)
    runner.dp = object()
    runner.widths = (4, 8, 12, 16, 32)
    runner.online_graph = NS(graphs={w: object() for w in runner.widths[:-1]})
    def register(model):
        calls.append(model)
        model.hs.main = True
    runner.hs = NS(main=None, register=register)
    ctx = NS(cudagraph_runtime_mode=CUDAGraphMode.NONE, attn_metadata=None)
    monkeypatch.setattr(native_dp.ops, "gather", lambda x, group: x.repeat(8, 1))
    x = torch.arange(8)
    runner.forward(x, x, ctx, 'main')
    assert not calls
    runner.online_graph.graphs[32] = object()
    runner.forward(x, x, ctx, 'main')
    runner.forward(x, x, ctx, 'main')
    assert calls == [runner]


def test_fast_requires_hisparse():
    from hcu_adapter.features.glm54.ifb_config import fast_hisparse
    assert not fast_hisparse(NS())
    assert not fast_hisparse(NS(additional_config={"glm54_hs_fast": True}))
    assert fast_hisparse(NS(additional_config={"glm54_hisparse": True, "glm54_hs_fast": True}))


def test_head_fallback_preserves_full_logits_and_ties():
    from hcu_adapter.features.glm54.hs_fast import head
    x = torch.tensor([[1., 2.], [-1., -2.]])
    w = torch.tensor([[1., 1.], [1., 1.], [-1., 1.]])
    assert torch.equal(head(x, w), x @ w.T)
    assert head(x, w, top=True).tolist() == [0, 2]


def test_host_lock_rejects_partial_pages():
    from hcu_adapter.features.glm54.hs_numa import lock_history
    host = NS(registered_bytes=4095, storage=torch.empty(4095, dtype=torch.uint8))
    with pytest.raises(ValueError, match="complete pages"):
        lock_history(NS(host=host))


def test_hip_history_preflight():
    from hcu_adapter.features.glm54.hs_numa import HipHistory
    from hcu_adapter.features.glm54.hs_cache import SparseStore
    for shape in [(1, 8, -128, 576), (1, 1, 1, 576), (1, 8, 128)]:
        with pytest.raises(ValueError):
            HipHistory(shape)
    with pytest.raises(ValueError, match="pinning mode"):
        SparseStore(None, 8, lock=True, hip=True)


def test_wide_one_wave_and_padded_tail():
    from hcu_adapter.features.glm54.native_dp import NativeDP
    from hcu_adapter.features.glm54.hs_ep import WideArena
    from hcu_adapter.features.glm54.hs_cache import SparseStore
    assert WideArena().bs64_ipc_bytes()==256+256*(6144*4+6212)
    with pytest.raises(ValueError, match="8 owners"):
        SparseStore(None,4,wide=True,fast=True)
    seen=[]
    def forward(x,pos,table,slots):
        seen.append(slots.clone())
        return x+1
    bucket=NS(width=32,runner=NS(hs=NS(wide=True)),forward=forward)
    x=torch.arange(32)
    for n in (17,30,32):
        slots=x.masked_fill(x>=n,-1)
        assert torch.equal(NativeDP._run_bucket(bucket,x,x+PREFIX,x[:,None]//4,slots),x+1)
        assert torch.equal(seen[-1],slots)
    assert len(seen)==3


def test_mtp5_config_and_arena():
    from hcu_adapter.features.glm54.hs_ep import WideArena
    from hcu_adapter.features.glm54.ifb_config import check_spec, DRAFT_ARCH
    spec = NS(method='mtp', num_speculative_tokens=5, draft_load_config=None,
              draft_model_config=NS(hf_config=NS(architectures=[DRAFT_ARCH])))
    cfg = NS(additional_config=dict(glm54_hisparse=True, glm54_hs_wide=True, glm54_hs_fast=True),
             scheduler_config=NS(max_num_seqs=8), load_config=NS(load_format='glm54_ipc'))
    check_spec(spec, cfg)
    assert native_widths(8, True, True, 5) == [6, 12, 24, 48]
    for width in (6, 24, 48):
        assert WideArena(width).bs64_ipc_bytes() == 256 + 8 * width * (6144 * 4 + 6212)
    with pytest.raises(ValueError):
        check_spec(spec)
    cfg.additional_config["glm54_hs_wide"] = False
    with pytest.raises(ValueError):
        check_spec(spec, cfg)
    with pytest.raises(ValueError):
        native_widths(4, True, True, 5)


def test_mtp5_wrap_rejection_and_padding():
    store = NS(directory=torch.tensor([-1, *range(8)]), count=8, cols=torch.arange(-127, 1),
               tail_size=1030, ring=134)
    table = torch.arange(8, 0, -1).repeat_interleave(6)[:, None]
    pos = torch.arange(6).repeat(8) + PREFIX + 1000
    first = SparseWave(store, table, pos > 0, pos)
    assert first.first.sum() == 8
    assert len(first.window.unique()) == len(first.tail.unique()) == 48
    for i in range(0, 48, 6):
        assert not set(first.read[i].tolist()) & set(first.window[i+1:i+6].tolist())
    retry = SparseWave(store, table, torch.arange(48) < 43, pos + 1)
    assert retry.tail[0] == first.tail[1] and retry.window[0] == first.window[1]
    assert retry.window[-1] == 8 * 134 + 47
    assert retry.tail[-1] == 8 * 1030 + 47


def test_radix_refuses_unsafe_input():
    from hcu_adapter.features.glm54.hs_radix import select_ids
    with pytest.raises(ValueError):
        select_ids(None, b=65536)
    with pytest.raises(AssertionError):
        select_ids(torch.empty((32, 2048), dtype=torch.float16))


@pytest.mark.parametrize("width", (32, 48, 64))
def test_paged_mtp_waves(width):
    from hcu_adapter.features.glm54.native_dp import NativeDP

    calls = []
    def forward(x, pos, table, slots):
        assert len(x) == 16
        calls.append((pos.clone(), table.clone(), slots.clone()))
        return x + 1

    bucket = NS(width=16, runner=NS(hs=None, mtp=True), forward=forward)
    x = torch.arange(width)
    rows = (x // 4)[:, None]
    for live in (0, width - 3, width):
        calls.clear()
        slots = x.masked_fill(x >= live, -1)
        y = NativeDP._run_bucket(bucket, x, x + PREFIX, rows, slots)
        assert torch.equal(y, x + 1)
        assert len(calls) == width // 16
        for parts, original in zip(zip(*calls), (x + PREFIX, rows, slots)):
            assert torch.equal(torch.cat(parts), original)
