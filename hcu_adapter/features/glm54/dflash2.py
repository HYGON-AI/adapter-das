# SPDX-License-Identifier: Apache-2.0
"""GLM Loop DFlash2 for vLLM 0.33 V1 custom_class, synchronous scheduling.

Use all 12 draft KV heads locally. The request-to-rank assignment may change
between steps, so all workers maintain context by the verifier's physical slots.
"""
from copy import copy
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file
from vllm.model_executor.models.qwen3_dflash2 import _grouped_conv, _score_edges

TAPS = (82, 88, 94, 100, 106)


def norm(x, weight):
    return F.rms_norm(x, (weight.numel(),), weight, 1.e-5)


class Proposer:
    def __init__(self, vllm_config):
        if (vllm_config.speculative_config.num_speculative_tokens != 7
                or vllm_config.scheduler_config.async_scheduling
                or vllm_config.model_config.max_model_len > 2048):
            raise ValueError("DFlash2 expects seven proposals, sync scheduler and <=2048 context")
        # vLLM custom_class aliases its placeholder config to the target.
        # IPC uses object identity for routing. Keep a distinct vocabulary
        # descriptor for the draft, whose actual BF16 weights we load here.
        spec = vllm_config.speculative_config
        if spec.draft_model_config is vllm_config.model_config:
            spec.draft_model_config = copy(vllm_config.model_config)
        self.path = Path(os.environ["GLM54_DFLASH2"])
        cfg = json.loads((self.path/"config.json").read_text())
        t = cfg["transformer_layer_config"]
        if (cfg["architectures"] != ["DFlash2DraftModel"] or cfg["sample_from_anchor"]
                or tuple(cfg["aux_hidden_state_layer_ids"]) != TAPS
                or not cfg["sliding_window_non_causal"] or cfg["block_size"] != 8
                or (cfg["selector_rank"], cfg["selector_top_k"], cfg["conv_kernel_size"],
                    cfg["conv_group_size"]) != (256,16,2,16)
                or (t["hidden_size"], t["num_hidden_layers"], t["num_attention_heads"],
                    t["num_key_value_heads"], t["head_dim"], t["sliding_window"],
                    t["rope_parameters"]["rope_theta"]) != (6144,5,96,12,64,2048,8000000)):
            raise ValueError("incompatible DFlash2 checkpoint")
        self.mask = cfg["mask_token_id"]
        self.seen = set()

    def load_model(self, target_model):
        self.text = target_model.text
        self.block = target_model.block_size
        self.rank = self.text.rank
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.w = load_file(str(self.path/"model.safetensors"), device=str(self.device))
        if not all(x.dtype == torch.bfloat16 for x in self.w.values()):
            raise ValueError("expected BF16 DFlash2")
        self.text.dflash = self
        self.layers = [{k[len(prefix):]:v for k,v in self.w.items() if k.startswith(prefix)}
                       for prefix in (f"layers.{i}." for i in range(5))]
        self.kv_proj = torch.cat([layer[f"self_attn.{kind}_proj.weight"]
                                  for layer in self.layers for kind in ("k", "v")])
        self.knorm = torch.stack([layer["self_attn.k_norm.weight"] for layer in self.layers])
        pos = torch.arange(2064, device=self.device)
        self.pos = pos
        theta = pos.float()[:,None,None] * 8000000.**(-pos[:32].float()/32)
        self.cs = theta.cos(), theta.sin()
        self.context = None
        print(f"rank={self.rank} DFlash2 loaded BF16 DP8 heads=96/12 tensors={len(self.w)} taps={TAPS}", flush=True)

    def rope(self, x, pos):
        a,b = x.float().chunk(2, -1)
        c,s = (t.index_select(0,pos) for t in self.cs)
        if x.ndim == 4:
            c,s = c[:,None],s[:,None]
        return torch.cat((a*c-b*s,b*c+a*s),-1).bfloat16()

    def store(self, runner, taps, positions):
        if self.context is None:
            self.context = self.kv_proj.new_empty((len(runner.pages[0]),5,2,12,64))
        # Keep the context of all valid prompt chunks. Rejected target rows
        # are outside the accepted prefix and are overwritten on the next step.
        h = F.linear(torch.cat(taps, -1), self.w['fc.weight'])
        h = runner.phase.collect(h)
        kv = F.linear(norm(h,self.w["hidden_norm.weight"]), self.kv_proj).view(-1,5,2,12,64)
        k = F.rms_norm(kv[:,:,0], (64,), eps=1.e-5) * self.knorm[:,None,:]
        kv[:,:,0] = self.rope(k, positions.long())
        self.context.index_copy_(0, runner.write, kv)

    @staticmethod
    def convolve(layer, name, h, op):
        base = layer[name+".base_kernel"]
        d = F.linear(h,layer[name+".kernel_projection.weight"]).view(8,2,2,384)
        y = _grouped_conv(h,d[:,0],base[0],8,384,16,2)
        return _grouped_conv(op(y),d[:,1],base[1],8,384,16,2)

    def draft(self, row, n, anchor):
        ids = self.pos[:n]
        slots = self.table[row,ids//self.block].long()*self.block + ids%self.block
        past = self.context.index_select(0,slots)
        tokens = ids.new_tensor([anchor]+[self.mask]*7)
        x = self.text.emb[tokens]
        pos = self.pos[n:n+8]
        for i,layer in enumerate(self.layers):
            def attention(z):
                def proj(kind):
                    y = F.linear(z, layer[f"self_attn.{kind}_proj.weight"]).view(8,-1,64)
                    if kind == "v":
                        return y
                    return self.rope(norm(y,layer[f"self_attn.{kind}_norm.weight"]), pos)
                q = proj("q").transpose(0,1).reshape(12,64,64)
                k,v = (torch.cat((past[:,i,j],proj(kind))).transpose(0,1)
                       for j,kind in enumerate(("k","v")))
                # Bidirectional 8-row query block. Eight Q heads share one KV head.
                y = F.scaled_dot_product_attention(q,k,v)
                return F.linear(y.view(96,8,64).transpose(0,1).reshape(8,6144),
                                layer["self_attn.o_proj.weight"])

            def mlp(z):
                gate = F.silu(F.linear(z,layer["mlp.gate_proj.weight"]))
                return F.linear(gate*F.linear(z,layer["mlp.up_proj.weight"]),layer["mlp.down_proj.weight"])

            x = x+self.convolve(layer,"attention_conv",norm(x,layer["input_layernorm.weight"]),attention)
            x = x+self.convolve(layer,"mlp_conv",norm(x,layer["post_attention_layernorm.weight"]),mlp)
        return norm(x[1:], self.w["norm.weight"])

    def select(self, hidden, anchors):
        logits = self.text.logits(hidden.flatten(0,1)).view(len(hidden),7,-1)
        scores, ids = logits.topk(16, dim=-1)
        root = 'candidate_selector.'
        edges = _score_edges(self.w[root+'predecessor_codebook'], self.w[root+'successor_codebook'],
                             ids, scores, F.linear(hidden,self.w[root+'hidden_projection.weight']),
                             anchors, 16)
        best = edges.argmax(-1)
        prior = torch.zeros(len(hidden),1,dtype=torch.long,device=self.device)
        result = []
        for j in range(7):
            prior = best[:,j].gather(1,prior)
            result.append(ids[:,j].gather(1,prior))
        return torch.cat(result,1)

    @torch.inference_mode()
    def propose(self, sampled, counts, token_ids_cpu, *, slot_mappings=None):
        result = [[] for _ in sampled]
        active = [i for i,t in enumerate(sampled) if t and 1 < counts[i] <= 2041]
        for offset in range(0,len(active),8):
            group = active[offset:offset+8]
            i = group[min(self.rank,len(group)-1)]
            n = int(counts[i])-1
            x = self.draft(i,n,sampled[i][-1]).contiguous()
            states = x.new_empty(56,6144)
            dist.all_gather_into_tensor(states,x,group=self.text.tp)
            anchors = self.pos.new_tensor([sampled[j][-1] for j in group])
            proposals = self.select(states.view(8,7,6144)[:len(group)],anchors)
            if len(group) not in self.seen:
                if not torch.isfinite(states).all():
                    raise RuntimeError("nonfinite DFlash2 features")
                self.seen.add(len(group))
                print(f"rank={self.rank} DFlash2 proposals=7 topk=16 batch={len(group)} context={n}",flush=True)
            for j,t in zip(group,proposals.tolist()):
                result[j] = t
        return result
