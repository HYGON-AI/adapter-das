# SPDX-License-Identifier: Apache-2.0
"""Native vLLM DP. Requests, cache blocks and logits stay on their owner."""
import copy
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from vllm.config import CUDAGraphMode

from hcu_vllm_das.parallel import glm54_parallel as ops

from . import dp_sparse
from .model import TOP_K, rotary
from .pcp_forward import PCPForward
from .online_graph import DecodeBucket
from .online_ops import prompt_mlp
from .phase import PhaseRunner, expand
from .serving import native_widths
from .ifb_config import check_spec, fake_decode, hisparse
from .ifb_pages import request_rows


def check(cfg):
    config = json.loads((Path(cfg.model_config.model) / "config.json").read_text())
    pc = cfg.parallel_config
    cc = cfg.compilation_config
    widths = tuple(cc.cudagraph_capture_sizes or ())
    check_spec(cfg.speculative_config, cfg)
    mtp = cfg.speculative_config is not None
    drafts = cfg.speculative_config.num_speculative_tokens if mtp else 3
    allowed = native_widths(cfg.scheduler_config.max_num_seqs, mtp, hisparse(cfg), drafts)
    if not (pc.data_parallel_size == 8 and pc.enable_expert_parallel
            and pc.tensor_parallel_size == pc.pipeline_parallel_size == 1
            and pc.prefill_context_parallel_size == pc.decode_context_parallel_size == 1
            and cfg.lora_config is None and not pc.enable_eplb
            and cfg.model_config.dtype == torch.bfloat16
            and cfg.cache_config.cache_dtype in ("auto", "bfloat16")
            and cfg.scheduler_config.max_num_seqs <= 16
            and cfg.model_config.max_model_len <= config["text_config"]["max_position_embeddings"]
            and os.getenv("GLM54_MLA_KV_SCALE", "1") == "1"):
        raise ValueError("GLM54 DP requires DP8+EP8 BF16, <=16 requests per worker")
    if (cc.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY or not widths
            or not set(widths).issubset(allowed) or (hisparse(cfg) and set(widths) != set(allowed))
            or max(widths) != cfg.scheduler_config.max_num_seqs * (drafts + 1 if mtp else 1)
            or cc.cudagraph_num_of_warmups < 1):
        raise ValueError("GLM54 DP requires FULL_DECODE_ONLY and matching warmed capture sizes")
    if mtp and cfg.model_config.max_model_len > TOP_K and not hisparse(cfg) and not fake_decode(cfg):
        # Resolve the exact RMSNorm library before binding weights or capturing graphs.
        from .runtime import load_kernel
        load_kernel("hs_exact")
    return widths


class LocalBucket(DecodeBucket):
    """vLLM owns capture, replay and padding. Never capture a nested graph."""

    def forward(self, x, positions, table, slots):
        live = slots >= 0
        self.hidden.copy_(x)
        self.position.copy_(torch.where(live, positions, 0))
        self.local_live.copy_(live.sum().reshape(1))
        self.write = torch.where(live, slots, self.padding[:self.width])
        torch._assert_async((self.position.ge(0) & self.position.lt(self.runner.limit)).all(),
                            "invalid DP position")
        block = self.runner.block
        logical = torch.arange(TOP_K, device=x.device).clamp_max(self.position[:, None])
        physical = table[:self.width].gather(1, logical // block).long() * block + logical % block
        self.rows.copy_(torch.where(live[:, None], physical, self.write[:, None]))
        torch._assert_async(((self.rows >= 0) & (self.rows < self.capacity + self.width)).all(),
                            "invalid DP page")
        # A DSA row can end after TOP_K. The final dense column then
        # represents position 2047, not the current token.
        last = table[:self.width].gather(1, (self.position // block)[:, None]).flatten()
        current = last.long() * block + self.position % block
        torch._assert_async((~live | ((current == slots) & (slots < self.capacity))).all(),
                            "DP slot and table disagree")
        if self.runner.sparse_dp:
            # Mask dummy tables before the DSA kernel reads even the first key.
            self.table = torch.where(live[:, None], table[:self.width], 0)
            base = (self.position - 127).clamp_min(0)
            tail = base[:, None] + torch.arange(128, device=x.device)
            tail = tail.clamp_max(self.position[:, None])
            physical = self.table.gather(1, tail // block).long() * block + tail % block
            self.window = torch.where(live[:, None], physical, self.write[:, None])
        if getattr(self.runner, "hs", None) is not None:
            self.wave = self.runner.hs.begin(self.table, live, self.position)
            out = self._step()
            self.wave.finish()
            return out
        return self._step()

    def read_kv(self, main, window, slot):
        if self.runner.hs is not None:
            return self.wave.gather(slot, self.kv.current[:, slot], self.selected)
        if self.runner.sparse_dp or self.runner.mtp:
            # Later verification rows read earlier proposals from the page.
            # Publish this layer before either causal gather, including SWA.
            page = self.runner.kv_page(slot)
            page.data.index_copy_(0, self.write, self.kv.current[:, slot])
        if not self.runner.sparse_dp:
            return super().read_kv(main, window, slot)
        return dp_sparse.read(main, window, self.selected, self.window, self.position)


class LocalPrompt(PCPForward):
    """Reuse the causal DSA and streamed SWA math with private FP8 pages."""
    # Leave room for the draft layer and graph pool. Wider histories use
    # the existing online softmax without materializing a full FP32 bank.
    history_tile = TOP_K

    def __init__(self, pages):
        self.pages = pages
        self.tiers = self.suffix = None

    def read(self, slot, rows):
        return self.pages[slot].index_select(0, rows)


class PromptLayout:
    """Restore the reference CP reduction destination for each prompt row.

    RCCL uses different FP32 sum orders for different destinations. Keep the
    destination independent of the worker that happens to own this request.
    """
    def __init__(self, segments, rank, device):
        counts = [sum(n for n, _ in group) for group in segments]
        self.width = max(counts)
        self.stride = sum((n + offset + 7) // 8 for group in segments for n, offset in group)
        base = 0
        live, dest = [], []
        for r, group in enumerate(segments):
            live.extend(range(r * self.width, r * self.width + counts[r]))
            for n, offset in group:
                # An unfinished block retains its CP lanes. Never redispatch
                # the cached rows or reduce a resumed last row on lane zero.
                tile = (n + offset + 7) // 8
                dest.extend((j // tile) * self.stride + base + j % tile for j in range(offset, offset + n))
                base += tile
        self.live = torch.tensor(live, device=device, dtype=torch.long)
        self.dest = torch.tensor(dest, device=device, dtype=torch.long)
        start = sum(counts[:rank])
        self.owned = self.dest[start:start + counts[rank]]


def verification_owners(groups):
    """Map each verification token to the originating request on its DP rank."""
    return [[i for i, (size, _) in enumerate(group) for _ in range(size)] for group in groups]


def prompt_waves(groups, block):
    """Keep the last cache block on the same path on cold and warm requests."""
    # Every worker sees the same groups, hence the same collective schedule.
    prefix, tail, single = [], [], []
    for group in groups:
        rows = [[], [], []]
        start = 0
        for i, (n, offset) in enumerate(group):
            # The scheduler can stop mid-block when another request takes
            # part of the step budget. Only split rows present in this step.
            tail_rows = min(n, (offset + n - 1) % block + 1)
            head = n - tail_rows
            # Finish a partial first block separately from the aligned body
            # so it cannot shift the CP tile boundaries of the next block.
            if head and offset:
                rows[0].append((i, start, start + block - offset, offset))
            aligned = start + (block - offset if offset else 0)
            if aligned < start + head:
                rows[0].append((i, aligned, start + head, 0))
            rows[2 if tail_rows == 1 else 1].append((i, start + head, start + n, 0 if head else offset))
            start += n
        prefix.append(rows[0])
        tail.append(rows[1])
        single.append(rows[2])
    return prefix, tail, single


def prompt_batches(groups, block):
    prefix, tail, decode = prompt_waves(groups, block)
    # Finish interrupted blocks first. A dense fragment up to TOP_K must
    # not keep its expanded history alive during a streamed DSA call.
    for partial in (True, False):
        wave = [[row for row in group if bool(row[3]) == partial] for group in prefix]
        if any(wave):
            yield False, wave
    # Keep the last block on the same dense projection plan irrespective
    # of DP concurrency. Never split a request across two tail batches.
    size = max(1, 128 // block)
    for start in range(0, max(map(len, tail)), size):
        yield False, [rows[start:start + size] for rows in tail]
    if any(decode):
        yield True, decode


def dense_part(q, pos, read, offset, main, second, layer):
    # Causal SDPA is sensitive to the key length, even if an extra
    # future column is masked. Match the complete tile for a chunk
    # ending between queries. Repeat a valid slot only in the read
    # view, never write padding or read the next unallocated slot.
    span = len(q)
    first = len(read) - span
    outputs = []
    tile = (span + offset + 7) // 8
    pad = -(offset + span) % tile
    if pad:
        read = torch.cat((read, read[-1:].expand(pad)))
    window = None
    if second is not None:
        win = max(0, first - offset % tile - 127)
        window = expand(second.index_select(0, read[win:]), layer)
    history = expand(main.index_select(0, read), layer)
    for begin in range(-(offset % tile), span, tile):
        start, end = max(0, begin), min(begin + tile, span)
        chunk = slice(start, end)
        stop = first + begin + tile
        tail = window[max(0, first + begin - 127) - win:stop - win] if window is not None else None
        query, at = q[chunk], pos[chunk]
        count = len(query)
        if count < tile:
            query = torch.cat((query, query[-1:].expand(tile - count, -1, -1)))
            at = torch.cat((at, at[-1:].expand(tile - count)))
        outputs.append(ops.attend(query, history[:stop], at, None, tail)[:count])
    return torch.cat(outputs)


class NativeDP(PhaseRunner):
    native_dp = True
    fast_step = False

    def __init__(self, text, pages, block, libs, widths, limit):
        super().__init__(text, pages, block, decode_profile=True, online_graph=True, graph_libs=libs)
        self.widths = widths
        self.hs = None
        self.limit = limit
        self.sparse_dp = limit > TOP_K
        self.prompt = LocalPrompt(self.pages)
        if self.sparse_dp:
            self.index_pages = {
                (i if i < 54 else i + 28): text.emb.new_empty((self.capacity + 128, 128))
                for i, layer in enumerate(self.layers) if "index" in layer
            }

    def kv_page(self, slot):
        # HiSparse obtains keys from its frame store. The registered page supplies
        # only the common FlashMLA descale and vLLM physical block namespace.
        if self.hs is not None:
            return self.pages[0]
        return super().kv_page(slot)

    def index_cache(self, slot, key):
        if self.graph_mla is None and not self.parts:
            return None
        page = self.index_pages[slot]
        if getattr(self.hs, "dsa10", False):
            # The joint kernel packs K with Q. Preserve the page object's identity for lookup.
            if self.graph_mla is None:
                raise RuntimeError("DSA10 target cannot use the prompt cache")
            return page, key
        page.index_copy_(0, self.write, key)
        if self.graph_mla is not None or any(len(read) > TOP_K for _, read, _ in self.parts):
            return page
        return None

    def select(self, q, page, weights, pos):
        if self.graph_mla is None:
            return self.prompt.select(q, page, weights, pos)
        bucket = self.graph_mla
        if self.hs is not None:
            if self.hs.real:
                from .ifb_pages import causal
                return bucket.wave.lookup(page, causal(pos, TOP_K))
            update = None
            if getattr(self.hs, "dsa10", False):
                page, key = page
                update = (key.contiguous(), self.write)
            ids = dp_sparse.select(q, page, weights, pos, bucket.table, self.block,
                                   bucket.rows, self.limit, logical=True, packed_update=update,
                                   owners=bucket.wave.owner if self.hs.fast else None,
                                   radix=getattr(self.hs, "radix", False),
                                   transpose=getattr(self.hs, "radix", False))
            return bucket.wave.lookup(page, ids)
        return dp_sparse.select(q, page, weights, pos, bucket.table, self.block,
                                bucket.rows, self.limit)

    def _query_table(self, meta, slots):
        if not self.mtp:
            return meta.block_table
        # Every verification row sees its owner's KV, with an independent
        # causal bound in LocalBucket and the DSA score kernel.
        return meta.block_table.index_select(0, request_rows(meta.query_start_loc, slots))

    def forward(self, x, positions, ctx, name):
        meta = ctx.attn_metadata[name] if ctx.attn_metadata else None
        slots = ctx.slot_mapping[name] if meta is not None else None
        buckets = self.online_graph.graphs
        if ctx.cudagraph_runtime_mode == CUDAGraphMode.FULL:
            if self.bench:
                # A device-side counter survives capture and advances on replay.
                self.replayed[len(x)].add_(1)
            if self.hs is not None and len(x) == self.hs.full_width:
                self.hs.full_count.add_((slots >= 0).all().long())
            return self._run_bucket(buckets[len(x)], x, positions, self._query_table(meta, slots), slots)

        # Rank-local prompts can have different lengths. Idle workers must
        # participate in every EP collective even when they own no KV slots.
        n = int((slots >= 0).sum()) if slots is not None else 0
        starts = meta.query_start_loc.tolist() if n else []
        lengths = [b - a for a, b in zip(starts, starts[1:]) if a < n]
        if sum(lengths) != n or any(length <= 0 for length in lengths) or len(lengths) > 16:
            raise ValueError("invalid native DP request lengths")
        ends = positions[:n].tolist()
        # Share the physical batch lengths and request-local block offsets
        # together. Idle workers must derive the same sequence of EP calls.
        descriptors = [(length, ends[start] % self.block)
                       for start, length in zip(starts, lengths)]
        sizes = positions.new_tensor(descriptors + [(0, 0)] * (16 - len(descriptors)))
        matrix = ops.gather(sizes, self.dp).view(8, 16, 2).tolist()
        groups = [[(count, offset) for count, offset in row if count] for row in matrix]
        if not any(groups):
            # V1 runs its sampler warmup with no attention metadata after
            # capturing every decode bucket. Map USERPTR only at that point
            # to keep registration out of IPC initialisation and JIT.
            if (getattr(self, "hs", None) is not None and meta is None and
                    set(self.widths) == set(buckets) and self.hs.main is None):
                self.hs.register(self)
            if meta is not None and len(x) in self.widths:
                if len(x) not in buckets:
                    width = len(x) if getattr(self.hs, "wide", False) else min(len(x), 16)
                    buckets[len(x)] = LocalBucket(self, width, x, positions)
                    if self.bench or self.mtp:
                        ipc = buckets[len(x)].transport is not None
                        print(f"GLM54 NativeDP rank={self.rank} width={len(x)} ipc={ipc} mtp={self.mtp}", flush=True)
                return self._run_bucket(buckets[len(x)], x, positions, self._query_table(meta, slots), slots)
            return torch.zeros_like(x)

        if getattr(self, "hs", None) is not None and self.hs.real:
            # Short answer smoke only. Run the entire real prompt in causal
            # tiles, with the same collectives (including idle peers) as decode.
            if any(len(g) > 1 for g in groups):
                raise ValueError("Use sequential requests for the real prompt smoke")
            if n and ends[0] == 0:
                if not self.hs.prefix <= n <= 128:
                    raise ValueError("Expected 16..128 real prompt tokens")
                first = meta.block_table[0, 0].item()
                self.hs.bind(0, first, meta.block_table[0, :1].long(), self.block)
                print(f"GLM54 real rank={self.rank} tokens={n} first={first}", flush=True)
            result = torch.zeros_like(x)
            owners = verification_owners(groups)
            for start in range(0, max(map(len, owners)), 16):
                ids = torch.arange(n, device=x.device)[start:start+16]
                rows = [g[start:start+16] for g in owners]
                output = self.single_step(x, positions, meta, slots, ids, rows)
                result.index_copy_(0, ids, output)
            self.replayed[0].add_(1)
            return result

        # Uneven first steps, shortened draft tails and idle ranks must
        # issue a single common sequence of EP calls, even outside graphs.
        if self.mtp and self.bench and max(sum(size for size, _ in g) for g in groups) <= max(self.widths):
            owners = verification_owners(groups)
            ids = torch.arange(n, device=x.device)
            output = self.single_step(x, positions, meta, slots, ids, owners)
            self.replayed[0].add_(1)
            return F.pad(output, (0, 0, 0, len(x) - n))

        if self.hs is not None:
            raise RuntimeError("HiSparse requires a scheduled DecodeBench batch")
        if self.rank == 0 and "prompt" not in self.logged:
            self.logged.add("prompt")
            counts = [sum(count for count, _ in group) for group in groups]
            print(f"GLM54 native DP prompt counts={counts}", flush=True)
        out = torch.zeros_like(x)
        for decode, plan in prompt_batches(groups, self.block):
            local = plan[self.rank]
            ids = positions.new_tensor([j for _, a, b, _ in local for j in range(a, b)], dtype=torch.long)
            if decode:
                owners = [[i for i, _, _, _ in group] for group in plan]
                result = self.single_step(x, positions, meta, slots, ids, owners)
            else:
                self.parts = []
                cursor = 0
                for i, a, b, offset in local:
                    if ends[b - 1] - ends[a] != b - a - 1:
                        raise ValueError("invalid DP request offsets")
                    logical = torch.arange(ends[b - 1] + 1, device=x.device)
                    read = meta.block_table[i, logical // self.block].long() * self.block + logical % self.block
                    # Include the SWA window of the whole logical query tile.
                    tile = (offset + b - a + 7) // 8
                    first = ends[a] - (offset % tile if len(read) <= TOP_K else 0)
                    self.parts.append((slice(cursor, cursor + b - a), read, max(0, first - 127)))
                    cursor += b - a
                self.prompt.parts = self.parts
                groups_wave = [[(b - a, offset) for _, a, b, offset in row] for row in plan]
                self.layout_dp = PromptLayout(groups_wave, self.rank, x.device)
                cache = self.index_cache if self.sparse_dp else None
                if local:
                    self.write = slots.index_select(0, ids).long()
                    result = self.text(x[ids], positions[ids], None, cache, phase=self)
                else:
                    # Participate in EP with no real tokens and no page updates.
                    self.text(x[:1], positions[:1], None, cache, phase=self)
                    continue
            out.index_copy_(0, ids, result)
        return out

    @staticmethod
    def _run_bucket(bucket, x, positions, table, slots):
        if len(x) <= 16 or (len(x) == bucket.width and len(x) in (24, 32, 48, 64) and getattr(bucket.runner.hs, "wide", False)):
            return bucket.forward(x, positions, table, slots)
        # All waves are recorded in the same vLLM FULL graph. They execute in
        # causal order, with a common EP schedule even when a DP rank is idle.
        # Ordinary paged KV retains real APC ownership across all waves.
        paged = bucket.runner.hs is None
        if (bucket.width != 16 or (paged and not getattr(bucket.runner, "mtp", False))
                or len(x) not in ((32, 48, 64) if paged else (32,))):
            raise ValueError("Invalid GLM54 verify width")
        return torch.cat([bucket.forward(x[i:i+16], positions[i:i+16], table[i:i+16], slots[i:i+16])
                          for i in range(0, len(x), 16)])

    def single_step(self, x, positions, meta, slots, ids, owners):
        # A one-token suffix after an APC hit goes through FlashMLA in a
        # uniform Decode graph. Use identical operations in a mixed batch.
        width = min(w for w in self.widths if w >= max(map(len, owners)))
        bucket = copy.copy(self.online_graph.graphs[width])
        bucket.runner = copy.copy(bucket.runner)
        bucket.runner.graph_mla = bucket
        rows = positions.new_tensor(owners[self.rank], dtype=torch.long)
        pad = width - len(ids)
        if len(ids):
            table = F.pad(meta.block_table.index_select(0, rows), (0, 0, 0, pad))
            write = F.pad(slots.index_select(0, ids), (0, pad), value=-1)
        else:
            # The DSA kernels specialize on table.stride(0). An idle rank
            # must reuse the stride compiled at graph warm-up, even in eager
            # mixed batches. Every position and slot remains masked.
            cols = 1
            if getattr(getattr(self, "hs", None), "radix", False):
                cols = (self.limit + self.block - 1) // self.block
            table = positions.new_zeros((width, cols), dtype=torch.int32)
            write = positions.new_full((width,), -1)
        try:
            return NativeDP._run_bucket(bucket, F.pad(x[ids], (0, 0, 0, pad)),
                                        F.pad(positions[ids], (0, pad)), table, write)[:len(ids)]
        finally:
            bucket.runner.graph_mla = None

    def attention(self, qr, kv, cs, pos, layer, slot, selected):
        if self.graph_mla is not None:
            self.graph_mla.selected = selected
            return super().attention(qr, kv, cs, pos, layer, slot, selected)
        if not self.parts:
            return qr.new_zeros((len(qr), 6144))
        latent = F.rms_norm(kv[:, :512], (512,), layer["knorm"], 1.e-5)
        rot = rotary(kv[:, None, 512:], *cs).squeeze(1)
        page = self.kv_page(slot)
        page.index_copy_(0, self.write, torch.cat((latent, rot), -1))
        q = self.project(qr, layer["qb"]).view(-1, 64, 256)
        q = torch.cat((q[..., :192], rotary(q[..., 192:], *cs)), -1)
        outputs = []
        for sl, read, win in self.parts:
            if len(read) > TOP_K:
                outputs.append(self.prompt.attend_part(q[sl], pos[sl], read, win, slot,
                                                       layer["kb"], selected[sl.start]))
                continue
            second = 54 <= slot < 82
            main = self.kv_page(slot - 28) if second else page
            offset = (len(read) - (sl.stop - sl.start)) % self.block
            outputs.append(dense_part(q[sl], pos[sl], read, offset, main,
                                      page if second else None, layer))
        return self.project(torch.cat(outputs), layer["out"])

    def mlp(self, h, layer):
        if self.graph_mla is not None:
            return self.graph_mla.mlp(h, layer)
        if "packed" not in layer:
            return self.project(self.project(h, layer["gate_up"]), layer["down"], swiglu=True)
        layout = self.layout_dp
        padded = F.pad(h, (0, 0, 0, layout.width - len(h)))
        out = prompt_mlp(self.expert, padded, layer, len(layout.live), self.project, layout)
        return out if len(out) else torch.zeros_like(h)
