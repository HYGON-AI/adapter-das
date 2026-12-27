# SPDX-License-Identifier: Apache-2.0
"""Offline DP8 HIP Graph replay. No HTTP, model fallback or cache changes."""

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from buckets import DP, HISTORY, MAX_BATCH, STEPS, Bucket, groups

ROOT = Path(os.environ.get("BATCH_ROOT", os.getcwd())).resolve()


def plan():
    mode = os.environ["TRIAL"]
    raw = os.environ["BATCH_LIST"]
    if mode not in ("check", "long", "full"):
        raise ValueError("expected check, long or full")
    if raw == "sweep" and mode != "check":
        raise ValueError("sweep requires check mode")
    batches = (
        [b for b in range(DP, MAX_BATCH + 1, DP) if b != 64]
        if raw == "sweep"
        else list(map(int, raw.split(",")))
    )
    return {
        "mode": mode,
        "groups": groups(batches),
        "history": 4096 if mode == "check" else HISTORY,
        "steps": 32 if mode == "check" else STEPS,
    }


def make_runner(text):
    import masked
    from batch_pipeline import BatchReplay

    class Dynamic(BatchReplay):
        def index_cache(self, slot, key):
            if "kv_packed" not in self.features:
                return super().index_cache(slot, key)
            keys = self.keys[slot]
            masked.store_key(key, keys, self.position, self.local_live)
            return keys

        def select(self, q, keys, w, pos):
            if "kv_packed" not in self.features:
                return super().select(q, keys, w, pos)
            self.nidx += 1
            ids = masked.select(q, keys, w, self.position + 1, self.local_live)
            self.kv_frames.register(ids, self.nidx - 1)
            return ids

    return Dynamic(text)


def features(bucket):
    reference = {
        "gemm",
        "index",
        "rope",
        "kv",
        "kv_frames",
        "rope_io",
        "native_fp8_mla",
        "wire_ep",
        "fp32_exchange",
    }
    # Reference replay must gather all vocabulary shards and use argmax.
    fast = reference | {
        "greedy_reduce",
        "kv_packed",
        "kv_direct_match",
        "c4_index",
        "plans",
        "norm_aligned",
        "row_quant_tiled",
        "direct_wv",
        "fused_absorb_q",
        "fused_ep_packet",
        "serial_shared",
        "gate_schedule",
        "lt27220",
    }
    if bucket.ipc:
        fast = (fast - {"fp32_exchange"}) | {"ipc_merge"}
    return reference, fast


def packet_test(runner, torch):
    """Probe real scores and every local mask, including a fully inactive rank."""
    from routed_packet import packet

    layer = runner.layers[3]
    m = runner.bucket.width
    h = runner.text.emb[1000 : 1000 + m]
    ids, weights = runner.expert.route(h, layer)
    for live in range(m + 1):
        runner.local_live.fill_(live)
        data = packet(h, layer, local=runner.local_live, tile=runner.bucket.tile)
        actual = data.view(torch.int32)[:, 1537:1545]
        scores = data.view(torch.float32)[:, 1545:1553]
        assert torch.equal(actual[:live], ids[:live]) and torch.equal(scores[:live], weights[:live])
        assert (actual[live:] == -1).all() and (scores[live:] == 0).all()


def write_tokens(path, tokens, device, group):
    """Finish the same vote on every rank before validation or graph teardown."""
    import torch
    import torch.distributed as dist

    ok = torch.ones(1, dtype=torch.int32, device=device)
    error = None
    try:
        path.write_text(json.dumps(tokens.tolist()))
    except Exception as exc:  # noqa: BLE001 - even serialization errors must join the vote
        error = exc
        ok.zero_()
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    if not ok.item():
        raise RuntimeError("token output failed on at least one rank") from error


def capture_step(torch, stream, tick):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        tick()
    return graph


def execute(r, batches, mode, torch, dist):
    from bs64_pipeline import ProductOverride

    bucket, device, steps = r.bucket, r.device, r.steps
    group = r.text.tp
    stream = torch.cuda.current_stream()
    cap = bucket.size
    peak = max(batches)
    r.reference_size = peak
    r.local_live = torch.zeros(1, dtype=torch.int32, device=device)
    seq = torch.arange(cap, device=device)
    seed = seq + 1000
    ids = seed.clone()
    schedule = torch.empty(steps, dtype=torch.int32, device=device)
    cursor = torch.zeros(1, dtype=torch.long, device=device)
    out = torch.full((steps, cap), -1, dtype=torch.long, device=device)
    initial = [peak] * steps
    checks = 4
    packet_test(r, torch)
    result = {
        "rank": r.rank,
        "width": bucket.width,
        "physical": cap,
        "history": r.prefix,
        "host_bytes": r.host.registered_bytes,
        "expert_capacity": bucket.cap,
        "expected_m": bucket.expected_m,
        "packet_masks": bucket.width + 1,
        "rotary_rows": bucket.rotary_rows,
        "mode": mode,
        "tests": [],
    }
    assert r.host.registered_bytes == bucket.live_bytes(peak, r.rank, r.prefix)

    def reset(counts):
        bucket.validate_schedule(counts)
        if counts[0] > peak:
            raise ValueError("exceeds allocated live prefix")
        r.reset()
        cursor.zero_()
        r.step = cursor
        ids.copy_(seed)
        out.fill_(-1)
        schedule.copy_(torch.tensor(counts, device=device, dtype=torch.int32))

    def tick(inspect=False):
        idx = cursor.clone()
        n = schedule.index_select(0, idx)
        r.local_live.copy_((n - r.rank * bucket.width).clamp(0, bucket.width))
        mask = seq < n
        token = r.advance(torch.where(mask, ids, 0), inspect=inspect)
        ids.copy_(torch.where(mask, token, 0))
        out.index_copy_(0, idx, torch.where(mask, token, -1)[None])

    def sync():
        stream.synchronize()
        dist.barrier(group=group)
        stream.synchronize()

    def validate(ok, msg):
        flag = torch.tensor(int(ok), device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        if not flag.item():
            raise RuntimeError(msg)

    def replay(graph, counts, kind, measure=False):
        reset(counts + [counts[-1]] * (steps - len(counts)))
        sync()
        start = time.perf_counter()
        for i in range(len(counts)):
            graph.replay()
            if measure and (i + 1) % 128 == 0:
                stream.synchronize()
                if r.rank == 0:
                    print(
                        f"DP8 {kind} BS{counts[0]} {i + 1}/{len(counts)} {time.perf_counter() - start:.3f}s",
                        flush=True,
                    )
        stream.synchronize()
        local = time.perf_counter() - start
        wall = torch.tensor(local, dtype=torch.float64, device=device)
        dist.all_reduce(wall, op=dist.ReduceOp.MAX, group=group)
        data = out[: len(counts)].cpu()
        keep = torch.arange(cap)[None] < torch.tensor(counts)[:, None]
        committed = data[keep]
        ok = (
            cursor.item() == len(counts)
            and len(committed) == sum(counts)
            and int(committed.min()) >= 0
            and int(committed.max()) < 154880
            and (data[~keep] == -1).all().item()
        )
        validate(ok, "invalid token, padding or cursor")
        record = {
            "kind": kind,
            "batch": counts[0],
            "last": counts[-1],
            "steps": len(counts),
            "committed": len(committed),
            "sha256": hashlib.sha256(committed.numpy().tobytes()).hexdigest(),
        }
        if measure:
            elapsed = wall.item()
            record.update(
                seconds=elapsed,
                local_seconds=local,
                tok_s=len(committed) / elapsed,
                ms=elapsed * 1000 / len(counts),
            )
            path = ROOT / f"m{bucket.width}" / f"{kind}.bs{counts[0]}.rank{r.rank}.json"
            write_tokens(path, committed.view(len(counts), -1), device, group)
        result["tests"].append(record)
        return data, keep

    gold = []
    reference, fast = features(bucket)
    result["reference_features"] = sorted(reference)
    if r.rank == 0:
        print(f"DP8 M{bucket.width} start {batches} ipc={bucket.ipc} mode={mode}", flush=True)
    for label, flags in [("reference", reference), ("optimized", fast)]:
        r.prepare(flags)
        with ProductOverride(flags):
            reset(initial)
            for i in range(checks):
                tick(inspect=True)
                raw = r.logits[:peak].cpu()
                if not r.rank:
                    print(f"DP8 {label} M{bucket.width} verify {i + 1}", flush=True)
                r.logits = None
                if label == "reference":
                    gold.append(raw)
                else:
                    validate(torch.equal(raw, gold[i]), f"M{bucket.width} step {i} logits differ")
            if label == "reference" and mode == "check":
                baseline = out[:checks].cpu()
                continue
            reset(initial)
            for _ in range(2):
                tick()
            sync()
            graph = capture_step(torch, stream, tick)
            sync()
            try:
                reset(initial)
                for _ in range(4 if mode == "check" else 16):
                    graph.replay()
                if label == "reference":
                    n = steps if mode == "full" else 32
                    baseline, _ = replay(graph, initial[:n], label, True)
                    continue
                if r.ep_packet_calls != 103 or r.ipc_sites != 103 * bucket.ipc:
                    raise RuntimeError("incomplete dispatch")
                result.update(
                    features=sorted(flags), sites=[r.nidx, r.nmla, r.nwin, r.ep_packet_calls, r.ipc_sites]
                )
                for b in batches:
                    count = checks if mode == "check" else steps
                    sample, mask = replay(graph, [b] * count, label, mode != "check")
                    k = min(len(baseline), len(sample))
                    validate(
                        torch.equal(sample[:k][mask[:k]], baseline[:k][mask[:k]]),
                        f"BS{b} graph token mismatch",
                    )
                    result["tests"][-1]["compared"] = k * b
                # Keep live rows at the same addresses, even when entire ranks exit.
                if bucket.size == 40:
                    sample, mask = replay(graph, [36] * checks, "tail")
                    validate(torch.equal(sample[mask], baseline[:checks][mask]), "36-row tail mismatch")
                shrinking = [peak, max(1, peak - 1), max(1, peak // 2), 1]
                sample, mask = replay(graph, shrinking, "shrink")
                validate(torch.equal(sample[mask], baseline[:checks][mask]), "live prefix changed")
                sample, mask = replay(graph, [peak] * checks, "reset")
                validate(torch.equal(sample[mask], baseline[:checks][mask]), "stale rows after reset")
            finally:
                sync()
                graph.reset()
                del graph
    result["logits_checked"] = checks * peak
    result["lt"] = {str(k): v for k, v in r.solutions.items() if k[0] == bucket.width}
    result["free_after"] = torch.cuda.mem_get_info()[0]
    return result


class Worker:
    def dynamic_replay(self, width, batches, mode, history, steps):
        import ctypes

        import torch
        import torch.distributed as dist
        from hcu_adapter.features.glm54.preload import bind_weights

        torch.set_num_threads(2)
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(41, 1, 0, 0, 0) or libc.prctl(42, 0, 0, 0, 0) != 1:
            raise OSError(ctypes.get_errno(), "PR_SET_THP_DISABLE")
        bucket = Bucket(width)
        if list(groups(batches)) != [width]:
            raise ValueError("batch assigned to wrong graph")
        os.chdir(ROOT / f"m{width}")
        os.environ["BS64_IPC_LIB"] = str(ROOT / f"ep{width}.so")
        with torch.inference_mode():
            if not hasattr(self, "_dynamic"):
                text = self.get_model().text
                bind_weights(text)
                self._dynamic = make_runner(text)
            r = self._dynamic
            r.bucket = bucket
            torch.cuda.empty_cache()
            free = torch.tensor(torch.cuda.mem_get_info()[0], device=r.text.emb.device, dtype=torch.long)
            dist.all_reduce(free, op=dist.ReduceOp.MIN, group=r.text.tp)
            need = bucket.gpu_bytes(history, steps)
            if free.item() < need:
                raise RuntimeError(f"M{width} requires {need} bytes, min free {free.item()}")
            try:
                from history_storage import allocate

                allocate(r, max(batches), history, steps)
                stream = torch.cuda.Stream(device=r.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    result = execute(r, batches, mode, torch, dist)
                result.update(min_free=free.item(), need=need)
                return result
            finally:
                torch.cuda.synchronize()
                if r.ipc_transport is not None:
                    r.ipc_transport.close()
                    r.ipc_transport = None
                r.kv_frames = r.logits = r.read_stream = None
                r.keys = r.swa = r.main = r.tail = r.host = None
                gc.collect()
                torch.cuda.empty_cache()
                os.chdir(ROOT)


def capacity(peak, history):
    available = (
        int(
            next(
                line.split()[1]
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
        )
        * 1024
    )
    if available < peak * 78 * history * 576 + 160 * 2**30:
        raise RuntimeError("insufficient host memory for active histories and reserve")


def main():
    conf = plan()
    if not __debug__:
        raise RuntimeError("keep validation assertions enabled")
    if sys.argv[1:] == ["--plan"]:
        print(json.dumps(conf))
        return
    import bs64_bench as bench

    capacity(max(max(bs) for bs in conf["groups"].values()), conf["history"])
    llm = bench.create_llm("dynamic_driver.Worker")
    for m, batches in conf["groups"].items():
        path = ROOT / f"m{m}"
        path.mkdir()
        capacity(max(batches), conf["history"])
        print(f"DP8 M{m} allocate", flush=True)
        rows = llm.collective_rpc(
            "dynamic_replay", args=(m, batches, conf["mode"], conf["history"], conf["steps"]), timeout=3600
        )
        (path / "receipt.json").write_text(json.dumps(rows, indent=2))
        assert sorted(r["rank"] for r in rows) == list(range(8))
        for row in rows:
            assert row["sites"] == [21, 106, 28, 103, 103 * Bucket(m).ipc]
            assert len(row["tests"]) == len(rows[0]["tests"])
        for entries in zip(*(r["tests"] for r in rows), strict=True):
            first = entries[0]
            assert len({t["sha256"] for t in entries}) == 1
            if "seconds" in first:
                assert first["seconds"] == max(t["local_seconds"] for t in entries)
                print(f"DP8 {first['kind']} BS{first['batch']} {first['tok_s']:.2f} tok/s", flush=True)
        print(f"DP8 M{m} PASS {batches}", flush=True)


if __name__ == "__main__":
    main()
