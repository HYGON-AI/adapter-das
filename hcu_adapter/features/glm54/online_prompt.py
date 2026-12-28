# SPDX-License-Identifier: Apache-2.0
"""Process a wave of whole prompts. Each rank attends only to its own sequence."""

import copy

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl
from hcu_vllm_das.parallel import glm54_ops, glm54_parallel
from hcu_vllm_das.parallel.glm54_pcp_ops import cast_banks, expand

from .model import rotary
from .online_ops import PACKET, merge_wire, packet


class PromptWave:
    def __init__(self, runner, x, positions):
        r = self.runner = copy.copy(runner)
        self.n = len(x)
        if self.n != 1024:
            raise ValueError("prompt wave requires 1024 tokens per request")
        r.phase = glm54_parallel.Phase(r.cp, False, 8 * self.n, r.rank)
        r.capture_draft = r.fast_step = False
        r.project = glm54_parallel.project
        r.attention = self.attention
        r.mlp = self.mlp
        self.write = positions.new_empty(8 * self.n, dtype=torch.long)
        self.read = torch.empty_like(self.write[: self.n])
        self.x = torch.empty_like(x)
        self.positions = torch.empty_like(positions)
        self.graph = None
        self.calls = 0

    def mlp(self, h, layer):
        r = self.runner
        if "packed" not in layer:
            return r.project(r.project(h, layer["gate_up"]), layer["down"], swiglu=True)
        return wave_mlp(r, h, layer)

    def attention(self, qr, kv, cs, pos, layer, slot, selected):
        r = self.runner
        latent = F.rms_norm(kv[:, :512], (512,), layer["knorm"], 1.0e-5)
        rot = rotary(kv[:, None, 512:], *cs).squeeze(1)
        local = torch.cat((latent, rot), -1)
        page = r.pages[slot]
        scaled = local if page.scale == 1 else local.float() / page.scale
        torch._assert_async(scaled.abs().amax() <= 448, "dense KV exceeds E4M3 range")
        current = r.phase.collect(scaled.to(torch.float8_e4m3fn).view(torch.uint8))
        _write_pages[(len(current),)](current, self.write, page.data, r.capacity)
        q = r.project(qr, layer["qb"]).view(-1, 64, 256)
        q = torch.cat((q[..., :192], rotary(q[..., 192:], *cs)), -1)
        rows = self.read
        second = 54 <= slot < 82

        def bank(i):
            return expand(r.pages[i].index_select(0, rows), layer["kb"])

        history = bank(slot - 28 if second else slot)
        window = bank(slot) if second else None
        keys, values = cast_banks(history, window).unbind(0)
        del history, window
        k, v = keys.transpose(0, 1), values.transpose(0, 1)
        query = q.transpose(0, 1).float() * (1 / 16)
        del q
        parts = []
        for start in range(0, self.n, 128):
            end = start + 128
            timeline = torch.arange(end, device=query.device)
            mask = timeline[None, :] <= pos[start:end, None]
            kb, vb = k[:, :end], v[:, :end]
            if second:
                first = max(0, start - 127)
                offsets = pos[start:end, None] - timeline[None, first:]
                mask = torch.cat((mask, (offsets >= 0) & (offsets < 128)), -1)
                kb = torch.cat((kb, k[:, self.n + first : self.n + end]), 1)
                vb = torch.cat((vb, v[:, self.n + first : self.n + end]), 1)
            score = torch.bmm(query[:, start:end], kb.transpose(1, 2))
            score.masked_fill_(~mask, float("-inf"))
            y = torch.bmm(score.softmax(-1), vb)
            parts.append(y.transpose(0, 1).bfloat16().flatten(1))
            del kb, vb, score, y
        return r.project(torch.cat(parts), layer["out"])

    def _step(self):
        r = self.runner
        h = r.text(self.x, self.positions, None, None, phase=r)
        return r.phase.collect(h)

    def __call__(self, x, positions, mapping):
        r = self.runner
        if (
            not 1 <= len(x) // self.n <= 8
            or len(x) % self.n
            or len(positions) != len(x)
            or len(mapping) != len(x)
        ):
            raise ValueError("invalid prompt wave")
        # Inactive ranks repeat the final request for reads only. Their
        # negative write slots are skipped for every layer.
        owner = min(r.rank, len(x) // self.n - 1)
        self.x.copy_(x.view(-1, self.n, x.size(1))[owner])
        self.positions.copy_(positions.view(-1, self.n)[owner])
        self.read.copy_(mapping.view(-1, self.n)[owner])
        self.write.fill_(-1)
        self.write[: len(x)].copy_(mapping)
        torch._assert_async(((mapping >= 0) & (mapping < r.capacity)).all(), "invalid prompt write")
        if self.graph is None:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self._step()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            dist.barrier(group=r.cp)
            torch.cuda.empty_cache()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self._step()
        self.graph.replay()
        self.calls += 1
        if self.calls == 1 or self.calls % 8 == 0:
            print(
                f"rank={r.rank} GLM54 prompt wave live={len(x) // self.n} length={self.n} "
                f"replay={self.calls}",
                flush=True,
            )
        return self.output[: len(x)]


@triton.jit
def _write_pages(KV, Slots, Pages, capacity):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)
    if (slot >= 0) & (slot < capacity):
        cols = tl.arange(0, 1024)
        data = tl.load(KV + row * 576 + cols, cols < 576, 0)
        tl.store(Pages + slot * 576 + cols, data, cols < 576)


@triton.jit
def _allocate(Words, Counts, Rows, FIRST: tl.constexpr, E: tl.constexpr, STRIDE: tl.constexpr):
    pair = tl.program_id(0) * 128 + tl.arange(0, 128)
    meta = (pair // 8) * (STRIDE // 4) + 1537 + pair % 8
    e = tl.load(Words + meta) - FIRST
    live = (e >= 0) & (e < E)
    index = tl.atomic_add(Counts + e, 1, mask=live)
    tl.store(Rows + pair, index, live)


@triton.jit
def _scatter(
    Bytes,
    Words,
    Floats,
    Starts,
    Rows,
    A,
    S,
    Layout,
    FIRST: tl.constexpr,
    E: tl.constexpr,
    STRIDE: tl.constexpr,
):
    pair = tl.program_id(0)
    row = pair // 8
    meta = row * (STRIDE // 4) + 1536
    e = tl.load(Words + meta + 1 + pair % 8) - FIRST
    if (e >= 0) & (e < E):
        dest = tl.load(Starts + e) + tl.load(Rows + pair)
        tl.store(Rows + pair, dest)
        tl.store(Layout + dest, e)
        cols = tl.arange(0, 8192)
        x = tl.load(Bytes + row * STRIDE + cols, cols < 6144, 0)
        tl.store(A + dest * 6144 + cols, x, cols < 6144)
        tl.store(S + dest, tl.load(Floats + meta))


def wave_mlp(r, h, layer):
    import deepgemm as dg

    msg = packet(h, layer, local=None, permutations=None, tile=8192)
    total = 8 * len(h)
    gathered = msg.new_empty((total, PACKET))
    work = dist.all_gather_into_tensor(gathered, msg, group=r.expert.group, async_op=True)
    common = r.project(r.project(h, layer["gate_up"]), layer["down"], swiglu=True)
    work.wait()
    words, floats = gathered.view(torch.int32), gathered.view(torch.float32)
    e = r.expert.e
    first = e * r.rank
    indices = words.new_empty(total, 8)
    counts = words.new_zeros(e)
    _allocate[(total // 16,)](words, counts, indices, first, e, PACKET)
    spans = (counts + 127) // 128 * 128
    offsets = spans.cumsum(0, dtype=torch.int32) - spans
    # Worst case: every route lands on this rank. Reserve the alignment
    # tail for each expert as well, without a device-to-host count read.
    cap = total * 8 + e * 128
    # The first GEMM reads INT8 inputs and writes BF16 gate/up. Once
    # quantization has consumed gate/up, both regions are free for down.
    scratch = h.new_empty(cap * (6144 + 4096 * 2), dtype=torch.int8)
    a = scratch[: cap * 6144].view(cap, 6144)
    scale = floats.new_empty(cap, 1)
    layout = words.new_full((cap,), -1)
    _scatter[(total * 8,)](gathered, words, floats, offsets, indices, a, scale, layout, first, e, PACKET)
    w1, w2, s1, s2 = layer["packed"]

    def mm(x, step, w, s):
        out = scratch[-2 * cap * w.size(1) :].view(torch.bfloat16).view(cap, w.size(1))
        dg.m_grouped_w4a8_gemm_nt_contiguous_hipc((x, step), (w, s), out, layout, config={"MODE": 1006})
        return out

    up = mm(a, scale, w1, s1)
    del a
    q, sc = glm54_ops.quant(up.view(1, cap, -1), swiglu=True, counts=(offsets + spans)[-1:])
    del up
    down = mm(q[0], sc.view(-1, 1), w2, s2)
    partial = h.new_empty((total, 6144), dtype=torch.float32)
    routed = torch.empty_like(h, dtype=torch.float32)
    # Match the original CP reduce-scatter shape and destination rank
    # for each segment. A single larger reduction changes FP32 addition
    # order. Return the eight contiguous segments to the prompt owner.
    parts = torch.empty_like(routed)
    # Compute the next prompt's partial sums while RCCL reduces the
    # previous one. All input and output slices are disjoint until join.
    pending = []
    for i, (out, src) in enumerate(zip(parts.chunk(8), partial.chunk(8))):
        rows = slice(i * len(h), (i + 1) * len(h))
        merge_wire[(len(h), 24)](
            down,
            words[rows],
            floats[rows],
            indices[rows],
            src,
            first,
            e,
            0,
            6144,
            8,
            PACKET,
            enable_fp_fusion=False,
        )
        pending.append(dist.reduce_scatter_tensor(out, src, group=r.expert.group, async_op=True))
    for work in pending:
        work.wait()
    dist.all_to_all_single(routed, parts, group=r.expert.group)
    return (common.float() + routed).bfloat16()
