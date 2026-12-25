# SPDX-License-Identifier: Apache-2.0
import torch
from hcu_vllm_das.parallel.minimax31_hisparse import MappedHostStorage
from hcu_adapter.features.glm54.phase import PhaseRunner, ops
from hcu_vllm_das.parallel.glm54_decode import history, flashmla as mla


def scheduler():
    runner = PhaseRunner.__new__(PhaseRunner)
    for b in range(1, 129):
        starts = [0]
        for i in range(b):
            starts.append(starts[-1] + 1)
            if i == b // 2:
                starts.extend([starts[-1], starts[-1] + 3])
        original = torch.arange(starts[-1])
        seen = []

        def run(x, pos, table, write, rows, decode):
            if decode:
                assert len(x) == len(rows) <= 8
                assert x.tolist() == [starts[i] for i in rows]
                seen.extend(x.tolist())
            assert torch.equal(write, x + 123)
            return x + 1

        runner.text = object()
        runner.run = run
        out = runner(original, original, starts, None, original + 123)
        assert torch.equal(out, original + 1) and len(set(seen)) == b
        ids = torch.arange(b)
        assert torch.equal(
            torch.cat([ops.Phase(None, False, b, r).shard(ids) for r in range(8)])[:b],
            ids,
        )
    print("PASS global BS=1..128 mixed CP, empty rows, scatter, DP padding", flush=True)


@torch.inference_mode()
def unit():
    scheduler()
    torch.manual_seed(54)
    d = "cuda"
    from hcu_vllm_das.parallel.glm54_decode import dense
    from hcu_vllm_das.parallel import glm54_ops, glm54_lt

    for n, kdim in glm54_lt.PREFERRED:
        w = torch.randint(-127, 128, (n, kdim), device=d, dtype=torch.int8)
        scale = torch.rand(n, 1, device=d) * 0.01
        for m in range(1, 17):
            act = torch.randn(m, kdim, device=d, dtype=torch.bfloat16)
            ref = glm54_ops.project(act, (w, scale))
            assert torch.equal(dense.project(act, (w, scale)), ref), (m, n, kdim)
    print("PASS 8 dense shapes M=1..16", flush=True)
    torch.manual_seed(54)
    for b in range(1, 17):
        n = 4099 if b < 16 else 147457
        k = torch.randn(b, n + 7, 128, device=d, dtype=torch.bfloat16)
        q = torch.randn(b, 32, 128, device=d, dtype=torch.bfloat16)
        w = torch.randn(b, 32, device=d)
        sel = history.select(q, k, w, n)
        if b == 1:
            length = torch.tensor([n], device=d)
            frozen = history.select(q, k, w, length)
            assert torch.equal(sel.sort().values, frozen.sort().values)
            length.fill_(2048)
            assert history.select(q, k, w, length).max().item() == 2047
        for i in range(b):
            s = (q[i].float() @ k[i, :n].float().T).relu() * (128**-0.5)
            score = w[i] @ s
            # Different reduction trees may swap boundary ties.
            assert len(sel[i].unique()) == 2048
            assert score[sel[i]].amin() >= score.topk(2048).values[-1] - 1e-4
        owner = MappedHostStorage((b, 4096, 576), layer_bytes=4096 * 576, zero=True)
        host = owner.storage.random_(0, 256)
        tail = torch.randint(256, (b, 10, 576), device=d, dtype=torch.uint8)
        ids = torch.randint(4100, (b, 2048), device=d)
        ids[:, :3] = torch.tensor([0, 4095, 4099], device=d)
        got = history.read(host, tail, ids, 4)
        ref = torch.cat((host.cuda(), tail), 1)[torch.arange(b, device=d)[:, None], ids]
        assert torch.equal(got, ref)
    print(
        "PASS DSA independent Top2048, host FP8 + device tail, length 147457",
        flush=True,
    )
    wk = torch.randn(64, 192, 512, device=d, dtype=torch.bfloat16) * 0.01
    wv = torch.randn(64, 512, 256, device=d, dtype=torch.bfloat16) * 0.01
    worst = 0.0
    for b in range(1, 17):
        for n in (2048, 2176):
            x = torch.randn(b, 64, 256, device=d, dtype=torch.bfloat16)
            v = (
                torch.randn(b, n, 576, device=d)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
            )
            y = mla.independent(x, (wk, wv), v)
            assert torch.isfinite(y).all()
            for j in range(b):
                u = torch.cat(
                    (
                        torch.bmm(x[j, :, :192].unsqueeze(1), wk).squeeze(1),
                        x[j, :, 192:],
                    ),
                    -1,
                )
                u = u.to(torch.float8_e4m3fn).float()
                z = v[j].view(torch.float8_e4m3fn).float()
                r = ((u @ z.T / 16).softmax(-1) @ z[:, :512]).bfloat16()
                ref = torch.bmm(r.unsqueeze(1), wv).flatten()
                err = float((ref.float() - y[j].float()).norm() / ref.float().norm())
                worst = max(worst, err)
                assert err < 0.02, (b, n, j, err)
    print(
        "PASS independent FlashMLA per-rank M=1..16 including M=8 max_rel_l2",
        worst,
        flush=True,
    )
    bank = mla.DensePage(v[0].contiguous(), 1)
    for n in (1, 2, 63, 127, 128, 1023, 1024, 1151, 1152, 2048):
        rows = torch.arange(n, device=d)
        for window in (None, bank):
            y = mla.attention(x[:1], (wk, wv), bank, rows, window)
            assert torch.isfinite(y).all()
    print("PASS short/long boundaries", flush=True)


if __name__ == "__main__":
    unit()
