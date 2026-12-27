# SPDX-License-Identifier: Apache-2.0
"""Synthetic eight-rank checks for 1, 2 and 3 full PCP8 suffixes."""

import datetime
import json
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hcu_vllm_das.parallel import glm54_c4 as c4
from hcu_vllm_das.parallel import glm54_hipc as hipc
from hcu_vllm_das.parallel import glm54_lt as lt
from hcu_vllm_das.parallel.glm54_placement import load, physical

from hcu_adapter.features.glm54.model import select_history
from hcu_adapter.features.glm54.pcp_forward import PCPForward

AG = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)


def log(**kw):
    if not dist.get_rank():
        print(json.dumps(kw), flush=True)


def barrier():
    dist.barrier(device_ids=[dist.get_rank()])
    torch.cuda.synchronize()


def ranks(values):
    x = torch.tensor(values, device="cuda", dtype=torch.float64)
    all_x = x.new_empty(8 * len(values))
    AG(all_x, x)
    return all_x.view(8, -1).cpu().tolist()


def setup(m):
    rank = dist.get_rank()

    def rand(*s):
        return torch.randn(s, device="cuda", dtype=torch.bfloat16)

    def pair(n, k):
        return (
            torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8),
            torch.rand(n, 1, device="cuda") * 0.0001,
        )

    qb = pair(16384, 2048)
    wk = pair(128, 6144)
    wq = pair(4096, 2048)
    bias, scale = rand(128).float(), rand(128).float()
    weights = rand(32, 6144).float() * 0.01
    a, qr = rand(m, 6144), rand(m, 2048)
    kv, kn = rand(m, 576), rand(512)
    cs = (rand(m, 1, 32), rand(m, 1, 32))
    store = c4.Resident(torch.zeros(182272, 320, device="cuda", dtype=torch.bfloat16))
    page = rand(182272, 128)
    order = (
        torch.randperm(2848, device="cuda")[:, None] * 64
        + torch.arange(64, device="cuda")
    ).flatten()
    rows = order[131072 : 131072 + 8 * m]
    parts = []
    pos = []

    def mapping(r):
        return torch.cat(
            [
                torch.arange(1024, device="cuda") + i * 16384 + c * 1024
                for i in range(m // 2048)
                for c in (r, 15 - r)
            ]
        )

    orderids = torch.cat([mapping(r) for r in range(8)])
    restore = orderids.argsort()
    dst = rows.index_select(0, orderids)
    for i in range(m // 2048):
        for chunk in (rank, 15 - rank):
            j = len(parts) * 1024
            t = (chunk + 1) * 1024
            read = torch.cat([order[:131072], rows[i * 16384 : i * 16384 + t]])
            parts.append((slice(j, j + 1024), read, len(read) - 1151))
            pos.append(torch.arange(131072 + t - 1024, 131072 + t, device="cuda"))
    plan = c4.Suffix(parts, rank)
    pos = torch.cat(pos)
    return dict(
        a=a,
        qr=qr,
        kv=kv,
        cs=cs,
        pos=pos,
        plan=plan,
        store=store,
        page=page,
        rows=rows,
        restore=restore,
        dst=dst,
        wq=wq,
        wk=wk,
        scale=scale,
        bias=bias,
        weights=weights,
        kn=kn,
        qb=qb,
        pair=pair,
    )


def check_attention(sizes):
    from hcu_vllm_das.parallel import glm54_c4_bmm as bmm

    enabled = bmm.prepare_value_bmm(torch.device("cuda", dist.get_rank()))
    assert enabled, "the EP8 check requires the gfx938 value kernel"

    def check_size(m):
        s = setup(m)
        ctx = PCPForward.__new__(PCPForward)
        ctx.c4 = c4
        ctx.ep = SimpleNamespace(mls=None)
        ctx.suffix = s["plan"]
        ctx.text = SimpleNamespace(tp=dist.group.WORLD)
        ctx.fp8 = True
        ctx.tiers = SimpleNamespace(layers={26: s["store"]}, value_bmm=False)
        ctx.index_pages = {26: s["page"]}
        ctx.write = s["rows"]
        ctx.restore = s["restore"]
        ctx.parts = ctx.suffix.parts
        ctx.index_dst = torch.empty_like(ctx.restore)
        ctx.index_dst.scatter_(0, ctx.restore, ctx.write)
        assert torch.equal(ctx.index_dst, s["dst"])
        ix = dict(
            wq=s["wq"],
            wk=s["wk"],
            ln_w=s["scale"],
            ln_b=s["bias"],
            weights=s["weights"],
        )
        layer = dict(
            knorm=s["kn"],
            index=ix,
            qb=s["qb"],
            kb=s["pair"](64 * 448, 512),
            out=s["pair"](6144, 16384),
        )
        a, qr, kv, cs, pos = [s[k] for k in ["a", "qr", "kv", "cs", "pos"]]

        def pick(early):
            if early:
                return ctx.stage_indexed(a, qr, kv, cs, pos, layer, 26)
            return select_history(
                a, qr, cs, pos, ix, ctx.index_cache, 26, ctx.select, c4.index_features
            ), None

        def attend(h, staged):
            return ctx.attention(qr, kv, cs, pos, layer, 26, h, staged=staged)

        def check():
            ref, _ = pick(False)
            # Compare the two projections on exactly the same selected positions.
            # Forward real launches and reject a silent fallback on the fast path.
            native = bmm._value_bmm
            with patch.object(bmm, "_value_bmm") as kernel:
                kernel.__getitem__.side_effect = native.__getitem__
                base = attend(ref, None)
                kernel.__getitem__.assert_not_called()
            assert torch.isfinite(base).all()
            key = s["page"].clone()
            expected = s["store"].page.clone()
            s["page"].index_fill_(0, s["rows"], 0)
            s["store"].page.zero_()
            ctx.suffix.replies.fill_(-1)
            got, staged = pick(True)
            same = all(
                torch.equal(i.sort(1).values, got[k].sort(1).values)
                for k, i in ref.items()
            )
            ctx.tiers.value_bmm = enabled
            with patch.object(bmm, "_value_bmm") as kernel:
                kernel.__getitem__.side_effect = native.__getitem__
                y = attend(ref, staged)
                kernel.__getitem__.assert_called_once()
            stats = ranks(
                [
                    same,
                    torch.equal(s["page"], key),
                    torch.equal(s["store"].page, expected),
                    torch.equal(y, base),
                ]
            )
            log(m=m, value_bmm=["torch", "triton"], checks=stats)
            assert stats == [[1] * 4] * 8
            actual = attend(*pick(True))
            err = (actual.float() - base.float()).norm() / base.float().norm()
            repeat = attend(*pick(False))
            old = (repeat.float() - base.float()).norm() / base.float().norm()
            rel = ranks([float(err), float(old)])
            log(m=m, rel=rel)
            # A different index order perturbs BF16 attention and downstream
            # INT8 rounding even across two calls of the baseline. Require
            # exact agreement with a shared order above and compare against
            # the observed repeat error here. Log the initial absolute test.
            log(m=m, absolute_005=[e < 0.005 and v < 0.005 for e, v in rel])
            assert all(e <= v + 0.001 for e, v in rel)

        check()

    for m in sizes:
        check_size(m)
    barrier()


def check_ep(cases):
    rank = dist.get_rank()
    layout = load(os.environ["GLM54_STATIC_MAP"])
    import deep_ep

    # DeepEP Config does not expose its constructor arguments in Python.
    config = deep_ep.Config
    configs = {}

    def record_config(*args):
        obj = config(*args)
        configs[id(obj)] = args
        return obj

    with patch.object(deep_ep, "Config", record_config):
        ep = hipc.NormalEP(
            dist.group.WORLD, layout, torch.device("cuda"), c4.dense, c4=True
        )
    assert ep.c4_schedule and ep.tuned_08 and ep.rank == rank
    scratch, replies = c4.buffers(torch.device("cuda"))
    suffix = SimpleNamespace(scratch=scratch, replies=replies, mark=lambda _: None)

    def weight(n, k):
        return (
            torch.randint(256, (33, n, k // 2), device="cuda", dtype=torch.uint8),
            (torch.rand(33, n, 1, device="cuda") * 0.03125).bfloat16(),
        )

    def dense(n, k):
        return torch.randint(
            -127, 128, (n, k), device="cuda", dtype=torch.int8
        ), torch.rand(n, 1, device="cuda") * 0.0001

    w1, s1 = weight(4096, 6144)
    w2, s2 = weight(6144, 2048)
    layer = dict(
        router=torch.randn(256, 6144, device="cuda") / 80,
        bias=torch.zeros(256, device="cuda"),
        gate_up=dense(4096, 6144),
        down=dense(6144, 2048),
        packed=hipc.prepack((w1, w2, s1, s2)),
    )

    def reference(ids, pos, i, tab):
        orig = physical(ids, pos, i, tab)
        if len(ids) == 2048:
            return orig
        a, b = tab[:, ids].unbind()
        mask = (1 << (a // 33)) * (a == b)
        for n in (4, 2, 1):
            mask = mask[:, :n] | mask[:, n:]
        mask = mask | (1 << rank)
        l, r = (mask >> (a // 33)) & 1, (mask >> (b // 33)) & 1
        return torch.where(l == r, orig, torch.where(l.bool(), a, b))

    def run_plan(tuned, m, h, pos):
        sizes = (1024, 1024) if m == 2048 else (2048,) * (m // 2048)
        if tuned and m == 6144:
            sizes = (1536, 2560, 2048)
        sms = 16 if m == 2048 or (tuned and m == 6144) else 12
        combine_chunk = 2 if tuned and m == 2048 else 4
        calls, returns = [], []
        dispatch, combine = ep.buf.dispatch, ep.buf.combine

        def send(pair, **kwargs):
            calls.append((len(pair[0]), configs[id(kwargs["config"])]))
            return dispatch(pair, **kwargs)

        def receive(*args, **kwargs):
            returns.append(configs[id(kwargs["config"])])
            return combine(*args, **kwargs)

        with (
            patch.object(ep, "c4_schedule", tuned),
            patch.object(ep, "tuned_08", tuned),
            patch.object(ep.buf, "dispatch", send),
            patch.object(ep.buf, "combine", receive),
        ):
            result = ep(h, layer, pos, m, aligned=True, suffix=suffix)
        assert calls == [(n, (sms, 6, 256, 6, 128)) for n in sizes], calls
        assert returns == [(sms, combine_chunk, 256, 6, 128)] * len(sizes), returns
        log(m=m, layer=layer["layer_id"], tuned=tuned, dispatch=calls, combine=returns)
        return result

    for m, i in cases:
        layer["layer_id"] = i
        pos = torch.cat(
            [
                torch.arange(1024, device="cuda") + 131072 + 1024 * j
                for j in (rank, 15 - rank)
            ]
        ).repeat(m // 2048)
        h = torch.randn(m, 6144, device="cuda", dtype=torch.bfloat16)
        ids = (
            torch.nn.functional.linear(h.float(), layer["router"])
            .sigmoid()
            .topk(8, -1)
            .indices
        )
        assert torch.equal(
            reference(ids, pos, i, ep.maps[i]),
            c4.select_route(ids, pos, ep.maps[i], i, rank),
        )
        with patch.object(hipc, "physical", reference):
            ref = run_plan(False, m, h, pos)
        y = run_plan(True, m, h, pos)
        ok = ranks([torch.equal(ref, y), torch.isfinite(y).all().item()])
        log(m=m, layer=i, checks=ok)
        assert ok == [[1, 1]] * 8
    barrier()


@torch.inference_mode()
def run():
    assert c4.SUFFIX_ROWS == (2048, 4096, 6144)
    device = torch.device("cuda", dist.get_rank())
    for m in c4.SUFFIX_ROWS:
        for n, k in (
            (2624, 6144),
            (16384, 2048),
            (6144, 16384),
            (4096, 6144),
            (6144, 2048),
        ):
            assert lt.solution(device, m, n, k) is not None, (m, n, k)
        order = torch.arange(8 * m, device=device).flip(0)
        tile = torch.arange(8 * m, device=device).bfloat16()
        x = tile.view(8, m)[dist.get_rank(), :, None].expand(m, 6144).contiguous()
        workspace = c4.buffers(device)
        y = c4.restore(x, order, dist.group.WORLD, workspace)
        assert y.shape == (8 * m, 6144)
        assert (y == tile[order, None]).all()
        del x, y, workspace
        log(rows=m, restore=True, lt=True)
    barrier()
    check_attention(c4.SUFFIX_ROWS)
    barrier()
    check_ep(((2048, 3), (4096, 26), (6144, 26), (4096, 77), (2048, 54), (6144, 77)))
    log(matrix_pass=True)


def launch(rank, store):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.manual_seed(72 + rank)
    dist.init_process_group(
        "nccl",
        init_method="file://" + store,
        rank=rank,
        world_size=8,
        timeout=datetime.timedelta(seconds=180),
    )
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            barrier()
            run()
            barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if not __debug__ or torch.cuda.device_count() != 8:
        raise RuntimeError(
            "Use Python with assertions enabled and exactly eight visible devices"
        )
    with tempfile.TemporaryDirectory() as td:
        mp.spawn(launch, args=(td + "/store",), nprocs=8)
