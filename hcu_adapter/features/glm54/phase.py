# SPDX-License-Identifier: Apache-2.0
"""CP8 prefill and DP8 decode on the eight existing IPC workers."""
import os
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from hcu_vllm_das.parallel import glm54_parallel as ops
from .model import LIMIT, TOP_K, rotary


def expand(latent, layer):
    k, v = ops.project(latent[:, :512], layer["kb"]).view(-1, 64, 448).split((192, 256), -1)
    k = torch.cat((k, latent[:, None, 512:].expand(-1, 64, -1)), -1)
    return torch.stack((k, v), 1)


def prompt_count(starts, row):
    """Count adjacent requests eligible for one 8-rank whole-prompt replay."""
    stop = min(len(starts) - 1, row + 8)
    for i in range(row, stop):
        if starts[i + 1] - starts[i] != 1024:
            return i - row
    return stop - row


class GraphVerificationError(RuntimeError):
    """Every DP rank observed the same failed warm-up vote."""


class PhaseRunner:
    def project(self, x, pair, *, swiglu=False):
        if getattr(self, "fast_step", False):
            project = self.graph_mla.projection if self.graph_mla is not None else self.dense.project
            if not self.verify or (len(x), pair[0].shape) in self.verified:
                return project(x, pair, swiglu=swiglu)
            with self.verification("decode projection"):
                out = project(x, pair, swiglu=swiglu)
                ref = ops.project(x, pair, swiglu=swiglu)
                if not torch.equal(out, ref):
                    raise RuntimeError(f"decode projection mismatch {pair[0].shape}")
            self.verified.add((len(x), pair[0].shape))
            print(f"rank={self.rank} GLM54 projection verified {tuple(pair[0].shape)}", flush=True)
            return out
        if getattr(self, "online_graph", None) is not None and pair[0].size(0) == 6144:
            # Each hipBLASLt plan retains device memory outside the graph
            # pool. Bound the row counts across all CP request lengths.
            rows = len(x)
            width = 16 if rows <= 16 else 128 if rows <= 128 else 256
            if rows < width:
                padded = F.pad(x, (0, 0, 0, width - rows))
                return ops.project(padded, pair, swiglu=swiglu)[:rows]
        return ops.project(x, pair, swiglu=swiglu)

    def __init__(self, text, pages, block, *, decode_profile=False, online_graph=False, graph_libs=None):
        props = torch.cuda.get_device_properties(text.emb.device)
        if props.gcnArchName.split(":")[0] != "gfx938":
            raise ValueError("GLM54 phase operators require gfx938")
        self.text, self.rank, self.block = text, text.rank, block
        if dist.get_world_size() != 8 or dist.get_process_group_ranks(text.tp) != list(range(8)):
            raise ValueError("phase execution needs one aligned eight-worker group")
        # No simultaneous CP x DP Cartesian mesh. Both phases own all 8 ranks.
        self.cp = dist.new_group(list(range(8)), backend="nccl")
        self.dp = dist.new_group(list(range(8)), backend="nccl")
        self.layers = ops.replicas(text.layers, text.tp)
        # Replicate compressed latent + RoPE and DSA keys in the existing KV
        # arena. A request may change its DP rank after every scheduler step.
        self.pages, self.hot = [], []
        self.fp8 = None
        self.flashmla = None
        if decode_profile or os.getenv("GLM54_DECODE_FLASHMLA") == "1":
            if not decode_profile and any(os.getenv(k) != "1" for k in ("GLM54_DECODE_FAST", "GLM54_DECODE_FP8")):
                raise ValueError("FlashMLA requires fast FP8 decode")
            from hcu_vllm_das.parallel.glm54_decode import flashmla
            self.flashmla = flashmla
            self.kv_scale = float(os.getenv("GLM54_MLA_KV_SCALE", "1"))
            print(f"rank={self.rank} GLM54 FlashMLA E4M3FN dense=576 scale={self.kv_scale} index=BF16", flush=True)
        self.index_pages = []
        if decode_profile or os.getenv("GLM54_DECODE_FP8") == "1":
            from hcu_vllm_das.parallel.glm54_decode import fp8
            self.fp8 = fp8
            if not self.flashmla:
                print(f"rank={self.rank} GLM54 FP8 E4M3FN group=64 compressed=612 expanded={fp8.ROW} index=BF16", flush=True)
        for p in pages:
            if online_graph:
                # Only dense KV lives in this profile. Leave private slots for
                # padding without changing the capacity advertised to vLLM.
                n = len(p)
                if n * 640 < (n + 128) * 576:
                    raise ValueError("insufficient online KV reserve")
                raw = p.flatten()[:(n + 128) * 576].view(-1, 576)
                self.pages.append(self.flashmla.DensePage(raw, self.kv_scale))
                self.capacity = n
                continue
            if self.fp8:
                page, index, hot = self.fp8.split(p)
                if self.flashmla:
                    # Keep the index arena disjoint. CP and DP use one encoding
                    # from the first prompt write, even outside the MLA window.
                    raw = page.data.flatten()[:len(p)*576].view(len(p), 576)
                    page = self.flashmla.DensePage(raw, self.kv_scale)
                self.pages.append(page)
                self.index_pages.append(index)
                self.hot.append(hot)
                continue
            raw = p.view(-1)
            size = len(p) * 704
            self.pages.append(raw[:size].view(-1, 704))
            # Use the remainder of each native page arena as a private DP
            # expansion cache, never as the source of truth for migrations.
            slots = (raw.numel() - size) // (2 * 64 * 256)
            self.hot.append(raw[size:size + slots * 32768].view(slots, 2, 64, 256))
        from .preload import static_layout
        placement = static_layout()
        self.fast = decode_profile or os.getenv("GLM54_DECODE_FAST") == "1"
        self.expert = None
        if placement:
            from hcu_vllm_das.parallel.glm54_decode.moe import StaticEP
            self.expert = StaticEP(self.layers, placement, text.emb.device, text.ep, self.rank,
                                   self.fast and not online_graph and
                                   os.getenv("GLM54_DECODE_LL", "1" if decode_profile else "0") == "1")
        if self.fast:
            from hcu_vllm_das.parallel.glm54_decode import dense, direct, layout
            self.dense, self.direct, self.layout = dense, direct, layout
            self.works = {}
            self.verify = os.getenv("GLM54_DECODE_VERIFY", "0") == "1"
            self.verified = set()
            for layer in self.layers:
                if self.flashmla:
                    layer["absorbed_kb"] = self.flashmla.absorb(layer["kb"])
                else:
                    layer["prepacked_kb"] = layout.pack(layer["kb"][0], 1)
        self.graph_mla = None
        self.online_graph = None
        self.prompt_wave = None
        self.prompt_graph = None
        self.prompt_lengths = set()
        self.prompt_widths = set()
        if online_graph:
            from .online_graph import OnlineDecodeGraph
            self.graph_libs = graph_libs
            self.online_graph = OnlineDecodeGraph(self)
        self.previous = None
        self.logged = set()
        self.trace_dir = os.getenv("GLM54_TRACE_DIR")
        self.traced = set()
        torch.cuda.empty_cache()
        print(f"rank={self.rank} GLM54 phase replicas ready free_GiB="
              f"{torch.cuda.mem_get_info()[0]/2**30:.2f}", flush=True)

    def index_cache(self, slot, key):
        page = self.index_pages[slot] if self.fp8 else self.pages[slot][:, 576:704]
        page.index_copy_(0, self.write, self.phase.collect(key))
        if self.end > TOP_K:
            return page.index_select(0, self.read[:self.end])
        return None

    def release_prompt(self, name):
        capture = getattr(self, name, None)
        if capture is None:
            return
        if capture.graph is not None:
            torch.cuda.synchronize()
            capture.graph.reset()
            capture.graph = None
        # PromptWave's copied runner holds bound attention and MLP methods.
        capture.runner = None
        setattr(self, name, None)

    def kv_page(self, slot):
        return self.pages[slot] if self.fp8 else self.pages[slot][:, :576]

    @contextmanager
    def verification(self, label):
        if self.graph_mla is None:
            yield
            return

        # Allocate before running local kernels. MIN selects the first failed
        # DP rank. A failed vote itself must never authorize EP barriers.
        size = dist.get_world_size(self.dp)
        status = torch.full((1,), size, device=self.text.emb.device, dtype=torch.int32)
        error = None
        try:
            yield
        except Exception as exc:  # noqa: BLE001 - all local checks must join the vote
            error = exc
            status.fill_(dist.get_rank(self.dp))
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=self.dp)
        failed = status.item()
        if failed != size:
            detail = f": {error}" if error is not None else ""
            raise GraphVerificationError(f"{label} failed on DP rank {failed}{detail}") from error

    def check_mla(self, y, second):
        if not torch.isfinite(y).all().item():
            raise RuntimeError("nonfinite FlashMLA output")
        bucket = self.graph_mla
        if bucket is None:
            fields = f"context_length={len(self.read)}"
        else:
            live = int(bucket.local_live.item())
            lengths = (bucket.position[:live] + 1).tolist()
            fields = f"width={bucket.width} live_rows={live} context_lengths={lengths}"
        print(f"rank={self.rank} GLM54 FlashMLA output finite {second=} {fields}", flush=True)

    def attention(self, qr, kv, cs, pos, layer, slot, selected):
        if getattr(self, "hs_exact", False) or getattr(self, "hs_fused", False):
            if getattr(self, "hs_exact", False):
                from .hs_exact import graph_norm
            else:
                from .hs_norm import graph_norm
            latent = graph_norm(kv[:, :512], layer["knorm"])[1]
        else:
            latent = F.rms_norm(kv[:, :512], (512,), layer["knorm"], 1.e-5)
        if self.graph_mla is not None:
            self.graph_mla.kv.stage(slot, kv, latent, cs)
            q = self.project(qr, layer["qb"]).view(-1, 64, 256)
            second = 54 <= slot < 82
            main = self.kv_page(slot - 28 if second else slot)
            window = self.kv_page(slot) if second else None
            args = (q, layer["absorbed_kb"], main, window, slot, cs)
            if self.verify and ("mla", second) not in self.verified:
                with self.verification("FlashMLA"):
                    y = self.graph_mla.attention(*args)
                    self.check_mla(y, second)
                self.verified.add(("mla", second))
            else:
                y = self.graph_mla.attention(*args)
            self.mla_calls += 1
            self.mla_windows += int(second)
            if isinstance(y, tuple):
                return self.graph_mla.projection.output(*y, layer["out"])
            return self.project(y, layer["out"])
        rot = rotary(kv[:, None, 512:], *cs).squeeze(1)
        local = torch.cat((latent, rot), -1)
        if self.fast_step:
            buf = local.new_empty(8*len(local), 576)
            work = dist.all_gather_into_tensor(buf, local, group=self.phase.group, async_op=True)
        q = self.project(qr, layer["qb"]).view(-1, 64, 256)
        q = torch.cat((q[..., :192], rotary(q[..., 192:], *cs)), -1)
        if self.fast_step:
            work.wait()
            current = buf[:self.phase.size]
        else:
            current = self.phase.collect(local)
        page = self.kv_page(slot)
        page.index_copy_(0, self.write, current)
        if self.paged:
            if selected is not None and not self.flashmla:
                raise ValueError("unexpected sparse selection for short decode")
            if self.flashmla:
                second = 54 <= slot < 82
                main = self.kv_page(slot - 28) if second else page
                if self.capture_draft and len(q) == 8:
                    y = self.flashmla.verify8(q, layer["absorbed_kb"], main, self.read,
                                              page if second else None)
                else:
                    rows = self.read if selected is None else self.read[selected[0]]
                    y = self.flashmla.attention(q, layer["absorbed_kb"], main, rows,
                                                page if second else None, self.window)
                self.mla_calls += 1
                self.mla_windows += int(second)
                if self.verify and ("mla", second) not in self.verified:
                    self.check_mla(y, second)
                    self.verified.add(("mla", second))
            else:
                y = self.paged_attention(q, page, layer, slot)
            return self.project(y, layer["out"])
        window = None
        if self.use_hot:
            count = len(self.read)
            start = count - 1 if self.hit else 0
            history = self.hot[slot][:count]
            history[start:] = expand(page.index_select(0, self.read[start:]), layer)
            if 54 <= slot < 82:
                window = history[self.window_start:self.end]
                history = self.hot[slot - 28][:count]
            history = history[:self.end]
        elif 54 <= slot < 82:
            # Keep just the union of local causal windows in the second bank.
            window = expand(page.index_select(0, self.window), layer)
            page = self.kv_page(slot - 28)
        if not self.use_hot:
            history = expand(page.index_select(0, self.read[:self.end]), layer)
        y = ops.attend(q, history, pos, selected, window)
        return self.project(y, layer["out"])

    def paged_attention(self, q, page, layer, slot):
        # Second-cycle banks own only 128 SWA rows. Their remaining space
        # holds three disjoint tails for the 78 primary histories.
        second = 54 <= slot < 82
        i = slot if slot < 54 else slot - 28
        n = len(self.read)
        main = self.hot[slot - 28 if second else slot][:896]
        offset = 128 + (i % 3) * 256
        tail = self.hot[54 + i // 3][offset:offset + 256]
        win = None

        def fill(z, dst):
            out = z.new_empty(len(z),2,64,256) if self.fp8 else dst
            self.layout.apply(z, layer["prepacked_kb"], layer["kb"][1], out, (1, 0, 128, 64, 1))
            if self.fp8:
                self.fp8.pack(out, dst)

        if second:
            win = self.hot[slot][:128]
            fill(page.index_select(0, self.window), win)
        elif self.hit:
            z = page.index_select(0, self.read[-1:])
            dst = tail[n-897:n-896]
            out = z.new_empty(1,2,64,256) if self.fp8 else dst
            self.direct.append(z, layer["kb"], out)
            if self.fp8:
                self.fp8.pack(out, dst)
        else:
            z = page.index_select(0, self.read)
            fill(z[:896], main)
            fill(z[896:], tail[:n-896])
        backend = self.fp8 or self.direct
        out = backend.attention(self.works, q, main, tail, n, win)
        if self.verify and (second, self.hit) not in self.verified:
            src = self.kv_page(slot-28) if second else page
            history = expand(src.index_select(0, self.read), layer)
            window = expand(page.index_select(0, self.window), layer) if second else None
            if self.fp8:
                # Compare against a fresh projection with identical cache quantization.
                def roundtrip(x):
                    packet = x.new_empty((len(x), self.fp8.ROW), dtype=torch.uint8)
                    self.fp8.pack(x, packet)
                    return self.fp8.unpack(packet)
                history = roundtrip(history)
                if second:
                    window = roundtrip(window)
            ref = ops.attend(q, history, self.read.new_tensor([n-1]), None, window)
            if not torch.equal(out, ref):
                raise RuntimeError(f"decode attention mismatch {n=} {slot=}")
            self.verified.add((second, self.hit))
            print(f"rank={self.rank} GLM54 attention verified {second=} hit={self.hit}", flush=True)
        return out

    def mlp(self, h, layer):
        if getattr(self, "graph_mla", None) is not None:
            return self.graph_mla.mlp(h, layer)
        if getattr(self, "expert", None) is not None:
            if (getattr(self, "online_graph", None) is not None and not self.fast_step
                    and self.phase.size > 512 and "packed" in layer):
                from .online_ops import prompt_mlp
                return prompt_mlp(self.expert, h, layer, self.phase.size, self.project)
            return self.expert(h, layer, self.phase.size, self.project, self.fast_step)
        return ops.mlp(h, layer, self.text.ep, self.rank, self.phase.size)

    def run(self, x, positions, table, write, rows, decode):
        width = len(x)//len(rows) if decode else 1
        verify = decode and width == 8 and hasattr(self.text, "dflash")
        phase = self.phase = ops.Phase(self.dp if decode else self.cp, decode and not verify, len(x), self.rank)
        if verify:
            phase.width = 8
            phase.begin = 8*min(self.rank,len(rows)-1)
            phase.decode = True
        if not decode and getattr(self, "online_graph", None) is not None:
            # New CP widths can allocate hipBLASLt plans outside the PyTorch
            # pool. Return unused warm-up blocks before the first such call.
            if phase.width not in self.prompt_widths:
                torch.cuda.empty_cache()
                self.prompt_widths.add(phase.width)
        self.capture_draft = hasattr(self.text,"dflash")
        self.draft_taps = []
        self.write = write.long()
        owner = rows[min(self.rank, len(rows) - 1)] if decode else rows[0]
        local_pos = phase.shard(positions)
        total = int(local_pos[-1] if decode else positions[-1]) + 1
        if total > LIMIT or total < (1 if decode else len(x)):
            raise ValueError("unsupported GLM54 sequence length")
        logical = torch.arange(total, device=x.device)
        self.read = table[owner, logical // self.block].long() * self.block + logical % self.block
        first = total - width if decode else total - len(x) + min(phase.begin, len(x) - 1)
        self.end = total if decode else min(first + phase.width, total)
        self.window_start = max(0, first - 127)
        self.window = self.read[self.window_start:self.end]
        # A CP write, scheduler reorder, or a changed prefix invalidates all
        # 106 expanded banks. Never identify the request by row number alone.
        self.fast_step = decode and getattr(self, "fast", False)
        last_paged = getattr(self, "paged", False)
        self.paged = self.fast_step and 1024 <= total <= 1151 and len(self.hot[0]) >= 896
        if self.fast_step and getattr(self, "flashmla", None) is not None:
            self.paged = total >= 135 if verify else True
        mla_step = self.paged and getattr(self, "flashmla", None) is not None
        self.mla_calls = self.mla_windows = 0
        self.use_hot = (self.paged and not mla_step) or (not getattr(self, "fp8", None) and total <= len(self.hot[0]))
        current = self.read.tolist() if self.use_hot else None
        self.hit = (decode and self.use_hot and total > 1 and last_paged == self.paged
                    and self.previous == current[:-1])
        self.previous = current
        kind = "DP8" if decode else "CP8"
        key = (kind, len(x) == 8, total > TOP_K, phase.width > 96, self.hit, self.paged, self.paged and 1095 <= total <= 1115)
        if key not in self.logged:
            self.logged.add(key)
            print(f"rank={self.rank} GLM54 {kind}+EP8 rows={len(x)} width={phase.width} "
                  f"begin={phase.begin} context={total} hot_hit={self.hit} paged={self.paged}", flush=True)

        if (not decode and getattr(self, "online_graph", None) is not None
                and self.prompt_wave is None and len(x) == total and 512 <= total <= TOP_K
                and not self.trace_dir):
            if self.prompt_graph is None and total in self.prompt_lengths:
                from .online_graph import PromptGraph
                self.prompt_graph = PromptGraph(self, x, local_pos)
            self.prompt_lengths.add(total)
            if self.prompt_graph is not None and self.prompt_graph.n == total:
                return self.prompt_graph(self, x, local_pos)

        def step():
            # This profile never reads DSA keys. It admits at most TOP_K
            # positions and cannot switch to long Decode within a request.
            index_cache = None if getattr(self, "online_graph", None) is not None else self.index_cache
            out = self.text(phase.shard(x), local_pos, None, index_cache, phase=self)
            if self.capture_draft:
                self.text.dflash.store(self, self.draft_taps, positions)
                self.draft_taps.clear()
            if mla_step:
                if (self.mla_calls, self.mla_windows) != (106, 28):
                    raise RuntimeError("incomplete FlashMLA layer coverage")
                marker = ("mla", len(x), getattr(self, "wave", 0), total >= 1150, width)
                if marker not in self.logged:
                    self.logged.add(marker)
                    print(f"rank={self.rank} FlashMLA calls=106 swa=28 rows={len(x)} "
                          f"wave={marker[2]} context={total} width={width}", flush=True)
            return phase.collect(out)

        if (self.trace_dir and kind not in self.traced
                and (len(x) == 8 if decode else phase.width > 96)):
            self.traced.add(kind)
            path = Path(self.trace_dir) / f"{kind}-rank{self.rank}-rows{len(x)}.json.gz"
            with torch.profiler.profile(record_shapes=True) as prof:
                with torch.profiler.record_function(f"GLM54_{kind}_rows{len(x)}"):
                    result = step()
            prof.export_chrome_trace(str(path))
            return result
        return step()

    def __call__(self, x, positions, starts, table, mapping):
        if hasattr(self.text, "dflash"):
            self.text.dflash.table = table
            result = torch.empty_like(x)
            batches = {1: [], 8: []}
            for row,(start,end) in enumerate(zip(starts,starts[1:])):
                size = end-start
                if size in batches:
                    batches[size].append(row)
                elif size:
                    result[start:end] = self.run(x[start:end],positions[start:end],table,
                                                 mapping[start:end],[row],False)
            for width,batch in batches.items():
                for offset in range(0,len(batch),8):
                    self.wave = offset//8
                    group = batch[offset:offset+8]
                    idx = positions.new_tensor([starts[i]+j for i in group for j in range(width)],
                                               dtype=torch.long)
                    out = self.run(x[idx],positions[idx],table,mapping[idx],group,True)
                    result.index_copy_(0,idx,out)
            return result
        decode, indices = [], []
        result = torch.empty_like(x)
        skip = 0
        for row, (begin, end) in enumerate(zip(starts, starts[1:])):
            if row < skip:
                continue
            wave = 0
            if (getattr(self, "online_graph", None) is not None and end - begin == 1024
                    and not self.trace_dir):
                wave = prompt_count(starts, row)
            # Below three prompts, CP8 costs less than padding an entire wave.
            if wave >= 3 and not positions[begin:starts[row + wave]:1024].any():
                if self.prompt_wave is None:
                    from .online_prompt import PromptWave
                    # Only one prompt pool may coexist with the Decode buckets.
                    # Drain any previous CP replay before releasing its storage.
                    self.release_prompt("prompt_graph")
                    torch.cuda.empty_cache()
                    self.prompt_wave = PromptWave(self, x[begin:end], positions[begin:end])
                sl = slice(begin, starts[row + wave])
                result[sl] = self.prompt_wave(x[sl], positions[sl], mapping[sl])
                skip = row + wave
            elif end - begin == 1:
                decode.append(row)
                indices.append(begin)
            elif end > begin:
                result[begin:end] = self.run(x[begin:end], positions[begin:end], table,
                                             mapping[begin:end], [row], False)
        # Keep scheduler row identities even when CP rows separate queries.
        # A graph packs the full batch. Eager keeps one query per DP rank.
        if decode and getattr(self, "online_graph", None) is not None:
            idx = torch.tensor(indices, device=x.device)
            out = self.online_graph(x[idx], positions[idx], table, mapping[idx], decode)
            result.index_copy_(0, idx, out)
            return result
        for offset in range(0, len(decode), 8):
            self.wave = offset // 8
            group = decode[offset:offset + 8]
            idx = torch.tensor(indices[offset:offset + 8], device=x.device)
            out = self.run(x[idx], positions[idx], table, mapping[idx], group, True)
            result.index_copy_(0, idx, out)
        return result
