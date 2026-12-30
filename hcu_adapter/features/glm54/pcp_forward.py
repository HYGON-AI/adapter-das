# SPDX-License-Identifier: Apache-2.0
"""Local DualChunkSwap queries with globally ordered compressed KV writes."""
import os
from pathlib import Path
import torch
import torch.nn.functional as F

from hcu_vllm_das.parallel import glm54_parallel as ops
from hcu_vllm_das.parallel.glm54_pcp_ops import expand, cast_banks
from hcu_vllm_das.parallel.glm54_lt import project
from hcu_vllm_das.parallel.glm54_wire import encode, decode
from hcu_vllm_das.parallel.glm54_tier import StreamedBanks
from hcu_vllm_das.parallel.glm54_stream_attn import StreamAttention, tile_mask
from .model import index_key, index_query, rotary, TOP_K


class PCPForward:
    history_tile = 4096

    def project(self, x, pair, *, swiglu=False):
        if self.suffix is not None and len(pair[0]) != 24576 and (not swiglu or x.size(1) == 4096):
            return self.c4.dense(x,pair,swiglu)
        return project(x,pair,swiglu=swiglu)

    def __init__(self, text, slots, block):
        self.text, self.block = text, block
        self.layers = ops.replicas(text.layers, text.tp)
        tiered = os.getenv("GLM54_HOST_KV", "1") == "1"
        self.fp8 = os.getenv("GLM54_FP8_WIRE", "1") == "1"
        self.suffix = self.c4 = None
        width = 128 if tiered else 768
        if os.getenv("GLM54_C4", "1") == "1":
            from hcu_vllm_das.parallel import glm54_c4
            if not (tiered and self.fp8):
                raise ValueError("C4 requires FP8 packet cache")
            self.c4 = glm54_c4
            width = 320
        shape = (1, block, width) if tiered else (3, block, 256)
        self.pages = []
        for layer in slots:
            raw = layer.kv_cache
            if raw.dtype != torch.bfloat16 or raw.shape[1:] != shape:
                raise ValueError(f"GLM54 PCP page ABI {raw.shape} {raw.stride()}")
            page = raw.transpose(1, 2)
            if not page.is_contiguous():
                raise ValueError(f"Non-contiguous PCP page slab {page.stride()}")
            self.pages.append(page.view(-1, width))
        index_slots = {i if i < 54 else i+28 for i, kind in enumerate(text.indexers) if kind == "full"}
        self.seen = set()
        from .preload import static_layout
        self.ep = None
        layout = static_layout()
        if layout is not None:
            from hcu_vllm_das.parallel.glm54_hipc import NormalEP
            self.ep = NormalEP(text.ep, layout, text.emb.device, self.project, c4=self.c4 is not None)
            from hcu_vllm_das.parallel.glm54_lt import prepare
            prepare(text.emb.device,self.ep.shared,c4=self.c4 is not None)
            torch.cuda.empty_cache()
        if self.c4:
            if self.ep is None:
                raise RuntimeError("C4 requires the static prepacked owner")
            self.tiers = self.c4.Banks(self.pages)
            self.index_pages = {i:self.pages[i].new_empty((len(self.pages[i]),128)) for i in index_slots}
            torch.cuda.empty_cache()
            print(f"GLM54_C4 RESIDENT rank={text.rank} free={torch.cuda.mem_get_info()[0]}",flush=True)
        else:
            self.tiers = StreamedBanks(self.pages, index_slots, self.fp8) if tiered else None
        if text.rank == 0:
            print(f"GLM54 PCP host={tiered and not self.c4} slots={len(self.pages[0])} index={len(index_slots)} "
                  f"fp8_kv={self.fp8} prefetch={tiered and not self.c4}", flush=True)
        self.calibration = os.getenv("GLM54_ROUTE_CAPTURE")
        if self.calibration:
            self.counts = torch.zeros((78,256),device=text.emb.device,dtype=torch.int64)
        for i, layer in enumerate(self.layers):
            layer["layer_id"] = i

    def collect(self, x):
        return ops.gather(x, self.text.tp).index_select(0, self.restore)

    def _full_suffix(self, batch, segments, rows):
        # Decide eligibility from the global batch. A cold prompt or an
        # intermediate chunk can have exactly the same shape as a suffix.
        c4 = self.c4
        if not c4 or not batch.has_prefill:
            return False
        scheduled = batch.num_scheduled_tokens
        expected = len(scheduled) * 2 * c4.PART
        if (expected not in c4.SUFFIX_ROWS or batch.num_tokens != expected * 8
                or (expected == 4096 and self.ep.mls is not None)
                or not all(batch.is_prefilling_np)
                or not all(n == 16384 for n in scheduled)
                or not all(n == c4.PREFIX for n in batch.num_computed_tokens_np)):
            return False
        # Each rank must cover both chunks of every request, in order.
        # Thus self.common >= PREFIX tests the same physical pages on all
        # ranks, even though the portion after PREFIX varies by rank.
        if (rows != expected or self.real != expected or len(segments) != 2 * len(scheduled)
                or any(seg.global_batch_req_idx != i // 2 or seg.num_tokens != c4.PART
                       for i, seg in enumerate(segments))):
            raise RuntimeError("unexpected PCP8 suffix partition")
        return self.common >= c4.PREFIX

    def __call__(self, x, positions, manager):
        g = manager.global_batch
        self.restore = manager._hidden_restore_idx
        if len(self.restore) != g.num_tokens or manager.pcp_rank != self.text.rank:
            raise ValueError("unexpected PCP rank/restore layout")
        # The model runner has already computed the global slots before building
        # rank-major padded mappings. Only real, unique global tokens are written.
        if self.c4 and g.num_tokens == 65536:
            # Trim short-input fragments once, outside timed suffix steps.
            if getattr(self, "_last_large", None) != g.num_tokens:
                torch.cuda.empty_cache()
                self._last_large = g.num_tokens
        self.write = manager._global_batch_slot_mappings[0, :g.num_tokens].long()
        table = manager._block_tables.block_tables[0].gpu
        segments = manager._get_rank_segments(manager.pcp_rank, g.num_scheduled_tokens,
                                              g.is_prefilling_np, g.query_start_loc_np)
        self.suffix = None
        self.index_dst = None
        self.parts = []
        ends = [s.rank_local_batch_slice.stop - 1 for s in segments]
        lengths = (positions[ends]+1).tolist() if ends else []
        for seg, end in zip(segments, lengths):
            row = int(g.idx_mapping_np[seg.global_batch_req_idx])
            sl = seg.rank_local_batch_slice
            logical = torch.arange(end, device=x.device)
            read = table[row, logical // self.block].long()*self.block + logical % self.block
            self.parts.append((sl, read, max(0, end-seg.num_tokens-127)))
        self.real = sum(s.num_tokens for s in segments)
        # Plan this once per batch. Reuse only a physically identical prefix,
        # including for the two non-contiguous chunks of one request.
        self.common = 0
        if (self.tiers and len(self.parts) > 1 and g.has_prefill
                and min(sl.stop-sl.start for sl,_,_ in self.parts) >= 128):
            width = min(len(r) for _,r,_ in self.parts)
            if width >= 4096:
                base = self.parts[0][1][:width]
                same = torch.stack([r[:width] == base for _,r,_ in self.parts[1:]]).all(0)
                self.common = int(same.int().cumprod(0).sum().item())
        if self._full_suffix(g, segments, len(x)):
            if not hasattr(self, "workspace"):
                mls = self.ep.mls
                self.workspace = (mls.workspace() if mls is not None and mls.compact
                                  else self.c4.buffers(x.device))
            self.suffix = self.c4.Suffix(self.parts,self.text.rank,self.workspace)
            self.restore = self.restore.long().contiguous()
            if os.getenv("GLM54_C4_EARLY_AG", "1") == "1":
                # Full suffix only. restore[global] gives a unique rank-major row.
                self.index_dst = torch.empty_like(self.restore)
                self.index_dst.scatter_(0, self.restore, self.write)
        key = (bool(g.has_prefill), self.real > 0)
        if key not in self.seen:
            print(f"GLM54_NATIVE_PCP rank={self.text.rank} global={g.num_tokens} "
                  f"prefill={g.has_prefill} segments={[(s.global_batch_slice.start,s.global_batch_slice.stop) for s in segments]} "
                  f"rows={self.real}/{len(x)}", flush=True)
            self.seen.add(key)
        self.positions = positions
        self.prefill = bool(g.has_prefill)
        if self.suffix is not None and os.getenv("GLM54_C4_TRACE"):
            from hcu_vllm_das.parallel.glm54_profile import capture
            with capture(self.text.rank, len(x)):
                out = self.text(x, positions, None, self.index_cache, phase=self)
        else:
            out = self.text(x, positions, None, self.index_cache, phase=self)
        if self.suffix is not None:
            self.suffix.report(self.text.rank,len(x))
            if self.ep.mls is not None:
                self.ep.mls.report(len(x))
            manager.glm_restore = (self.restore,self.text.tp,self.workspace)
            ep_path = getattr(self.ep, "last_path", "unknown")
            print(f"GLM54_C4 DONE rank={self.text.rank} rows={len(x)} "
                  f"mqa=bf16:1024 mla=2048+128 ep={ep_path} lt=full",flush=True)
        if self.calibration and self.prefill and self.text.rank == 0:
            import json
            path = Path(self.calibration)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.counts.tolist()))
            tmp.replace(path)
        return out

    def index_cache(self, slot, key):
        page = (self.index_pages[slot] if self.c4 else
                self.pages[slot] if self.tiers else self.pages[slot][:,576:704])
        page.index_copy_(0, self.write, self.collect(key))
        return page if any(len(r)>TOP_K for _,r,_ in self.parts) else None

    def select(self, q, keys, w, pos):
        if self.suffix is not None:
            return self.suffix.select(q,keys,w,pos)
        from lightop.gemmopt import mqa_logits
        from lightop.fuse_topk_transform import topk_transform_ragged_v2
        result = {}
        for sl, read, _ in self.parts:
            if len(read) <= TOP_K:
                continue
            k = keys.index_select(0, read)
            chunks = []
            # Bound the FP32 score matrix even for the 144K reference prompts.
            for j in range(sl.start, sl.stop, 256):
                part = slice(j, min(j + 256, sl.stop))
                end = (pos[part] + 1).int()
                start = torch.zeros_like(end)
                score = mqa_logits(q[part].contiguous(), k, w[part]*(128**-.5), start, end)
                if len(end) == 1 or len(read) - (sl.stop - j) + 1 < TOP_K:
                    ids = score.topk(TOP_K, dim=-1, sorted=False).indices
                else:
                    if score.stride(0) % 4:
                        score = F.pad(score, (0, -score.size(1) % 4), value=-torch.inf)
                    ids = torch.empty((len(end), TOP_K), dtype=torch.int32, device=q.device)
                    topk_transform_ragged_v2(score, end, out_offsets=start, out_indices=ids)
                chunks.append(ids.int())
            result[sl.start] = torch.cat(chunks)
        return result

    def read(self, slot, rows):
        if self.tiers:
            data = self.tiers.layers[slot].read(rows)
            return decode(data) if self.fp8 else data
        return self.pages[slot][:,:576].index_select(0, rows)

    def attend_part(self, q, p, read, win, slot, kb, index):
        second = 54 <= slot < 82
        source = slot - 28 if second else slot
        if len(read) > TOP_K and index is None:
            raise ValueError("missing sparse history")
        if index is not None:
            index = index.long()
        single = index is not None and len(p) == 1
        if single:
            subset = read.index_select(0, index[0])
        else:
            subset = read
        if len(subset) <= self.history_tile and len(q) <= 128:
            # Keep the fused cast/SWA path for small segments.
            history = expand(self.read(source, subset), kb)
            mask = index <= p[:, None] if single else tile_mask(p, 0, len(read), index)
            window = None
            if second:
                window = expand(self.read(slot, read[win:]), kb)
                mask = torch.cat((mask, tile_mask(p, win, len(window), sliding=True)), -1)
            k, v = cast_banks(history, window).unbind(0)
            out = F.scaled_dot_product_attention(q.transpose(0,1).float(), k.transpose(0,1),
                                                v.transpose(0,1), attn_mask=mask, scale=1/16)
            return out.bfloat16().transpose(0,1).flatten(1)

        # Stream history and the second-cycle window into ONE softmax.
        # For short query runs, compact the union before reading host slots.
        acc = StreamAttention(q)
        compact = index is not None and len(p)*TOP_K < len(read)
        if compact:
            timeline, index = torch.unique(index, sorted=True, return_inverse=True)
            subset = read.index_select(0, timeline)
        def consume(bank, rows, base, sliding):
            parts = rows.split(self.history_tile)
            tiles = (self.tiers.tiles(bank, parts) if self.tiers else
                     (self.read(bank, part) for part in parts))
            for x in tiles:
                if compact and not sliding:
                    owned = torch.zeros((len(p),len(x)+1), dtype=torch.bool, device=p.device)
                    local = index - base
                    owned.scatter_(1, torch.where((local>=0)&(local<len(x)), local, len(x)), True)
                    mask = owned[:,:-1] & (timeline[base:base+len(x)] <= p[:,None])
                else:
                    mask = tile_mask(p, base, len(x), None if sliding else index, sliding)
                if self.tiers and self.fp8:
                    x = decode(x)
                acc.update(expand(x, kb), mask)
                base += len(x)
        consume(source, subset, 0, False)
        if second:
            consume(slot, read[win:], win, True)
        return acc.finish()

    def shared_history(self, q, pos, slot, kb, selected, y):
        second = 54 <= slot < 82
        source = slot - 28 if second else slot
        segments = []
        for sl, read, win in self.parts:
            ids = selected.get(sl.start) if selected is not None else None
            if ids is None:
                raise ValueError("shared prefix requires selection on each query")
            segments.append((sl, read, win, ids.long(), StreamAttention(q[sl])))

        def consume(bank, rows, start, group, sliding=False):
            if not len(rows):
                return
            for x in self.tiers.tiles(bank, rows.split(2048 if self.c4 else 4096)):
                # Decode and expand the common tile only once. Each query
                # group has its own running maximum and softmax denominator.
                expanded = expand(decode(x) if self.fp8 else x, kb)
                for sl, _, _, ids, state in group:
                    mask = tile_mask(pos[sl],start,len(x),None if sliding else ids,sliding)
                    state.update(expanded, mask)
                start += len(x)
                del expanded

        consume(source, segments[0][1][:self.common], 0, segments)
        for segment in segments:
            sl, read, win, _, state = segment
            consume(source, read[self.common:], self.common, [segment])
            if second:
                consume(slot, read[win:], win, [segment], True)
            y[sl] = state.finish()

    @staticmethod
    def _kv_states(kv, cs, layer):
        latent = F.rms_norm(kv[:,:512], (512,),layer["knorm"],1.e-5)
        rot = rotary(kv[:,None,512:],*cs).squeeze(1)
        return torch.cat((latent,rot),-1)

    def _gather_async(self, out, src):
        dist = torch.distributed
        gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        return gather(out, src, group=self.text.tp, async_op=True)

    def _stage_kv(self, kv, cs, layer):
        packet = self.c4.wire(self._kv_states(kv,cs,layer))
        arena = self.suffix.replies.view(torch.uint8).flatten()
        gathered = arena[:packet.numel()*8].view(-1,612)
        return self._gather_async(gathered,packet), packet, gathered

    def stage_indexed(self, a, qr, kv, cs, pos, layer, slot):
        # No outstanding EP replies on entry. KV and index data use disjoint
        # ranges here. The MQA score tiles use the separate scratch buffer.
        ix = layer["index"]
        key = index_key(a,cs,ix,self.c4.index_features)
        n = len(key)*8
        arena = self.suffix.replies.view(torch.uint8).flatten()
        buf = arena[n*612:n*868].view(torch.bfloat16).view(n,128)
        ready = self._gather_async(buf,key)
        staged = self._stage_kv(kv,cs,layer)
        q, weights = index_query(a,qr,cs,ix,self.c4.index_features)
        ready.wait()
        page = self.index_pages[slot]
        page.index_copy_(0,self.index_dst,buf)
        return self.select(q,page,weights,pos), staged

    def attention(self, qr, kv, cs, pos, layer, slot, selected, *, staged=None):
        if self.suffix is not None:
            self.suffix.mark("norm_qkv")
            mls = self.ep.mls
            if mls is not None and mls.compact and layer["layer_id"] >= 3:
                mls.stage(layer["packed"], self.ep.shared)
            if staged is None:
                staged = self._stage_kv(kv,cs,layer)
            kv_ready, packet, gathered = staged
        else:
            x = self._kv_states(kv,cs,layer)
            wire = self.fp8 and (self.tiers is not None or self.prefill)
            current = self.collect(encode(x) if wire else x)
            if self.tiers:
                self.tiers.layers[slot].commit(self.write,current)
            else:
                self.pages[slot][:,:576].index_copy_(0,self.write,decode(current) if wire else current)
        q = self.project(qr, layer["qb"]).view(-1,64,256)
        if self.suffix is not None:
            kv_ready.wait()
            self.tiers.layers[slot].commit_gathered(self.write,gathered,self.restore)
            del packet, gathered
            self.suffix.mark("kv_qb")
            y = self.suffix.attention(q,self.tiers,slot,selected,self.c4.absorb(layer["kb"]),cs)
            return self.project(y,layer["out"])
        q = torch.cat((q[...,:192],rotary(q[...,192:],*cs)), -1)
        y = q.new_zeros((len(q),16384))
        if self.common >= 4096:
            self.shared_history(q, pos, slot, layer["kb"], selected, y)
            return self.project(y,layer["out"])
        for sl,read,win in self.parts:
            index = selected.get(sl.start) if selected is not None else None
            y[sl] = self.attend_part(q[sl],pos[sl],read,win,slot,layer["kb"],index)
        return self.project(y,layer["out"])

    def mlp(self,h,layer):
        if self.suffix is not None:
            self.suffix.mark("output_post")
            result = self.ep(h,layer,self.positions,self.real,aligned=True,suffix=self.suffix)
            self.suffix.mark("moe_sum")
            return result
        if self.ep is not None:
            # All ranks split the same padded length. Bound worst-case expert
            # capacity even if a long prompt chooses just eight experts.
            if len(h) <= 1024:
                return self.ep(h,layer,self.positions,self.real)
            return torch.cat([self.ep(h[j:j+1024],layer,self.positions[j:j+1024],
                                      min(1024,max(0,self.real-j)),aligned=self.c4 is not None)
                              for j in range(0,len(h),1024)])
        def record(ids):
            valid = ids.index_select(0,self.restore).reshape(-1)
            self.counts[layer["layer_id"]].scatter_add_(0,valid,torch.ones_like(valid))
        capture = record if self.calibration and self.prefill and self.text.rank == 0 else None
        return ops.mlp(h,layer,self.text.ep,self.text.rank,len(h)*8, capture=capture)
