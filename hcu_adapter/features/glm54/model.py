# SPDX-License-Identifier: Apache-2.0
"""Eager GLM Loop text adapter for the channel-wise CT W4A8 checkpoint."""
import json
import os
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from hcu_adapter.kernels.w4a8_int8_native_triton import w4a8_int8_native_masked_experts

from .preload import checkpoint_id, publish_layer, static_layout

HIDDEN, HEADS, LOCAL, TOP_K, LIMIT = 6144, 8, 32, 2048, 8192


def check_config(c):
    t = c["text_config"]
    expected = dict(hidden_size=6144, num_hidden_layers=78, num_attention_heads=64,
                    loop_prelude_layers=26, loop_layers=28, loop_cycles=2,
                    loop_coda_layers=24, loop_swa_window=128, index_topk=TOP_K,
                    index_n_heads=32, index_head_dim=128, indexer_rope_interleave=True,
                    n_routed_experts=256, num_experts_per_tok=8, first_k_dense_replace=3,
                    n_shared_experts=1, moe_intermediate_size=2048, intermediate_size=12288,
                    routed_scaling_factor=2.5, scoring_func="sigmoid", norm_topk_prob=True,
                    q_lora_rank=2048, kv_lora_rank=512, qk_rope_head_dim=64,
                    qk_nope_head_dim=192, v_head_dim=256, rope_interleave=True,
                    hidden_act="silu", rms_norm_eps=1e-5, vocab_size=154880)
    if c["architectures"] != ["GlmLoopForConditionalGeneration"] or c["model_type"] != "glm_loop":
        raise ValueError("expected GLM Loop checkpoint")
    for key, value in expected.items():
        if t.get(key) != value:
            raise ValueError(f"unsupported {key}={t.get(key)}")
    if (len(t["indexer_types"]) != 78 or t["indexer_types"][0] != "full"
            or t["indexer_types"][26] != "full" or set(t["indexer_types"]) != {"full", "shared"}):
        raise ValueError("unsupported indexer sharing")
    if t["rope_parameters"]["rope_theta"] != 8000000:
        raise ValueError("unsupported RoPE")
    q = c["quantization_config"]
    if q["quant_method"] != "compressed-tensors" or q["format"] != "pack-quantized":
        raise ValueError("expected packed compressed-tensors")
    for name, bits in (("group_int4", 4), ("W8A8", 8)):
        group = q["config_groups"][name]
        w, a = group["weights"], group["input_activations"]
        if not (w["strategy"] == "channel" and w["num_bits"] == bits and w["symmetric"]
                and a["num_bits"] == 8 and a["strategy"] == "token" and a["dynamic"]
                and a["symmetric"] and w["type"] == a["type"] == "int"):
            raise ValueError(f"unsupported CT scheme {name}")


def w8(x, pair):
    weight, scale = pair
    # HCU _int_mm requires an aligned M even when decoding one token.
    m = len(x)
    xf = x.float()
    step = (xf.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12)
    codes = (xf / step).round().clamp_(-127, 127).to(torch.int8)
    codes = F.pad(codes, (0, 0, 0, max(32, (m + 15) // 16 * 16) - m))
    out = torch._int_mm(codes, weight.t())[:m]
    return (out.float() * step * scale.t()).bfloat16()


def rotary(x, cos, sin):
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2)


def index_features(v, cs):
    # The indexer rotates the first 64 channels. Its Hadamard transform
    # consumes the two rotary halves in deinterleaved order.
    rot = rotary(v[..., :64], *cs)
    u = torch.cat((rot[..., ::2], rot[..., 1::2], v[..., 64:]), -1).float()
    for stride in (1, 2, 4, 8, 16, 32, 64):
        left, right = u.view(*v.shape[:-1], -1, 2, stride).unbind(-2)
        u = torch.stack((left + right, left - right), -2).view_as(v)
    return (u * (128 ** -0.5)).to(v.dtype)


def index_key(a, cs, layer, features, project=w8):
    key = F.layer_norm(project(a, layer["wk"]).float(), (128,), layer["ln_w"], layer["ln_b"], 1e-6)
    return features(key.bfloat16()[:, None], cs).squeeze(1)


def index_query(a, qr, cs, layer, features, project=w8):
    q = features(project(qr, layer["wq"]).view(-1, 32, 128), cs)
    weights = F.linear(a.float(), layer["weights"]) * (32 ** -0.5)
    return q, weights


def select_history(a, qr, cs, pos, layer, index_cache, slot, selector=None, features=index_features, project=w8):
    keys = index_cache(slot, index_key(a, cs, layer, features, project))
    if keys is None or (selector is None and len(keys) <= TOP_K):
        return None
    q, weights = index_query(a, qr, cs, layer, features, project)
    if selector is not None:
        return selector(q,keys,weights,pos)
    score = (q.float() @ keys.float().T).relu_().mul_(128 ** -0.5)
    score = torch.bmm(weights[:, None], score).squeeze(1)
    score.masked_fill_(torch.arange(len(keys), device=a.device) > pos[:, None], -torch.inf)
    return score.topk(TOP_K, dim=-1, sorted=False).indices


def attention(q, banks, positions, selected=None):
    # Below index_topk, DSA selects every causal token. The second cycle
    # appends a separate window, including repeated positions, before softmax.
    key, value = torch.cat(banks, dim=0).unbind(1)
    total = len(banks[0])
    offset = positions[:, None] - torch.arange(total, device=q.device)
    causal = offset >= 0
    mask = causal
    if total > TOP_K:
        if selected is None:
            raise ValueError("DSA history missing for long context")
        mask = causal & torch.zeros_like(causal).scatter_(1, selected, True)
    if len(banks) == 2:
        mask = torch.cat((mask, causal & (offset < 128)), -1)
    score = (q.transpose(0, 1) @ key.permute(1, 2, 0)).float() / 16
    prob = score.masked_fill_(~mask, -torch.inf).softmax(-1).to(q.dtype)
    return (prob @ value.transpose(0, 1)).transpose(0, 1).reshape(len(q), -1)


def routed(x, layer, rank):
    score = F.linear(x.float(), layer["router"]).sigmoid()
    ids = (score + layer["bias"]).topk(8, dim=-1).indices
    weights = score.gather(1, ids)
    weights = weights * (2.5 / weights.sum(1, keepdim=True).clamp_min(1e-20))
    local = ids - rank * LOCAL
    valid = (local >= 0) & (local < LOCAL)
    weights = weights.masked_fill(~valid, 0)
    # Fixed-size dispatch with inactive rows excluded by the per-expert counts.
    result = []
    for start in range(0, len(x), 32):
        part = x[start:start + 32]
        n = len(part)
        idx = local[start:start + n]
        hits = (idx[:, :, None] == torch.arange(LOCAL, device=x.device)).any(1).T
        order = (~hits).int().argsort(dim=1, stable=True)
        inv = order.argsort(1)
        counts = hits.sum(1, dtype=torch.int32)
        slots = idx.clamp(0, LOCAL - 1)
        values = w4a8_int8_native_masked_experts(
            part[order].contiguous(), *layer["packed"], counts)
        rows = inv[slots, torch.arange(n, device=x.device)[:, None]]
        y = values[slots, rows].masked_fill(~valid[start:start+n, :, None], 0)
        result.append((y.float() * weights[start:start+n, :, None]).sum(1))
    return torch.cat(result)


class Reader:
    """Read only this rank's expert shards. All tensors remain in CT layout."""

    def __init__(self, root, stack, rank):
        self.root, self.stack, self.rank = root, stack, rank
        self.index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.opened = {}
        self.loaded = set()
        self.indexers = json.loads((root / "config.json").read_text())["text_config"]["indexer_types"]

    def cpu(self, key):
        filename = self.index[key]
        if Path(filename).name != filename:
            raise ValueError(filename)
        if filename not in self.opened:
            self.opened[filename] = self.stack.enter_context(
                safe_open(str(self.root / filename), framework="pt", device="cpu"))
        self.loaded.add(key)
        return self.opened[filename].get_tensor(key)

    def get(self, key, axis=None):
        t = self.cpu(key)
        if axis is not None:
            if t.size(axis) % 8:
                raise ValueError(key)
            t = t.chunk(8, dim=axis)[self.rank]
        return t.contiguous().cuda()

    def linear(self, key, axis=None):
        w = self.get(key + ".weight", axis)
        s = self.get(key + ".weight_scale", 0 if axis == 0 else None)
        if w.dtype != torch.int8 or s.shape != (len(w), 1):
            raise ValueError(key)
        return w, s.float()

    def experts(self, base, layer_id, *, draft=False):
        layout = static_layout()
        order = list(range(256)) if layout is None else layout[0 if draft else layer_id-3]
        local = len(order)//8
        tensors = []
        for projs, n, k in [(("gate_proj", "up_proj"), 2048, 6144), (("down_proj",), 6144, 2048)]:
            w = torch.empty((local, n * len(projs), k // 2), dtype=torch.uint8, device="cuda")
            s = torch.empty((local, n * len(projs), 1), dtype=torch.bfloat16, device="cuda")
            for i in range(local):
                for j, proj in enumerate(projs):
                    key = f"{base}.{order[self.rank * local + i]}.{proj}."
                    words = self.cpu(key + "weight_packed")
                    scales = self.cpu(key + "weight_scale")
                    if (self.cpu(key + "weight_shape").tolist() != [n, k]
                            or words.dtype != torch.int32 or words.shape != (n, k // 8)
                            or scales.shape != (n, 1) or scales.dtype != torch.bfloat16):
                        raise ValueError("invalid packed expert " + key)
                    w[i, j*n:(j+1)*n].copy_(words.view(torch.uint8))
                    s[i, j*n:(j+1)*n].copy_(scales)
            tensors.append((w, s))
        packed = tensors[0][0], tensors[1][0], tensors[0][1], tensors[1][1]
        if layout is not None:
            from hcu_vllm_das.parallel.glm54_hipc import prepack
            return prepack(packed)
        return packed

    def layer(self, i, *, draft=False):
        base = f"model.language_model.layers.{i}."
        attn = base + "self_attn."
        mlp = base + "mlp."
        layer = dict(
            pre=self.get(base + "input_layernorm.weight"),
            post=self.get(base + "post_attention_layernorm.weight"),
            qnorm=self.get(attn + "q_a_layernorm.weight"),
            knorm=self.get(attn + "kv_a_layernorm.weight"),
            qa=self.linear(attn + "q_a_proj"), qb=self.linear(attn + "q_b_proj", 0),
            ka=self.linear(attn + "kv_a_proj_with_mqa"), kb=self.linear(attn + "kv_b_proj", 0),
            out=self.linear(attn + "o_proj", 1))
        if draft or self.indexers[i] == "full":
            ix = attn + "indexer."
            layer["index"] = dict(wq=self.linear(ix + "wq_b"), wk=self.linear(ix + "wk"),
                                  ln_w=self.get(ix + "k_norm.weight").float(),
                                  ln_b=self.get(ix + "k_norm.bias").float(),
                                  weights=self.get(ix + "weights_proj.weight").float())
        if i >= 3:
            layer["router"] = self.get(mlp + "gate.weight").float()
            layer["bias"] = self.get(mlp + "gate.e_score_correction_bias")
            layer["packed"] = self.experts(mlp + "experts", i, draft=draft)
            mlp += "shared_experts."
        layer.update(gate=self.linear(mlp + "gate_proj", 0),
                     up=self.linear(mlp + "up_proj", 0), down=self.linear(mlp + "down_proj", 1))
        return layer


class LoopText(nn.Module):
    def __init__(self, path, tp, ep, *, ipc_only=False):
        super().__init__()
        self.path = Path(path)
        config = json.loads((self.path / "config.json").read_text())
        check_config(config)
        self.indexers = config["text_config"]["indexer_types"]
        self.tp, self.ep = tp, ep
        self.ipc_only = ipc_only
        self.rank = dist.get_rank(tp)
        if dist.get_world_size(tp) != 8 or dist.get_world_size(ep) != 8 or self.rank != dist.get_rank(ep):
            raise ValueError("requires aligned TP8 and EP8 groups")
        self.layers = []

    def read(self):
        if self.ipc_only or self.layers or os.environ.get("GLM54_IPC_ONLY") == "1":
            raise RuntimeError("Checkpoint reload disabled for an IPC consumer or loaded model")
        stamp = checkpoint_id(self.path, self.rank)
        with ExitStack() as stack:
            r = Reader(self.path, stack, self.rank)
            self.register_buffer("emb", r.get("model.language_model.embed_tokens.weight"))
            self.register_buffer("norm", r.get("model.language_model.norm.weight"))
            self.register_buffer("head", r.get("lm_head.weight", 0))
            self.gates = []
            for i in range(2):
                w = r.get(f"loop_region_gate_1_{i}.weight")
                b = r.get(f"loop_region_gate_1_{i}.bias")
                self.register_buffer(f"gate_w{i}", w)
                self.register_buffer(f"gate_b{i}", b)
                self.gates.append((w, b))
            for i in range(78):
                self.layers.append(publish_layer(self, i, r.layer(i)))
                if i % 10 == 0 and self.rank == 0:
                    print("loaded physical layer", i, flush=True)
            placement = "static-hipc" if static_layout() else "linear-ct"
            print(f"rank={self.rank} placement={placement} "
                  f"loaded={len(r.loaded)} allocated={torch.cuda.memory_allocated()/2**30:.2f}GiB", flush=True)
        inv = 8000000.0 ** (-torch.arange(32, device="cuda", dtype=torch.float32) / 32)
        self.register_buffer("inv", inv)
        if checkpoint_id(self.path, self.rank) != stamp:
            raise RuntimeError("Checkpoint changed during preload")
        self.register_buffer("cache_" + stamp, torch.tensor([self.rank], device="cuda"))
        print(f"rank={self.rank} GLM54 published={len(self._buffers)} "
              f"bytes={sum(t.nbytes for t in self.buffers())} id={stamp[:12]}", flush=True)
        dist.barrier(group=self.tp)

    def logits(self, x):
        partial = F.linear(x, self.head).contiguous()
        shards = [torch.empty_like(partial) for _ in range(8)]
        dist.all_gather(shards, partial, group=self.tp)
        return torch.cat(shards, -1).float()

    def forward(self, x, pos, cache, index_cache=None, *, phase=None):
        angle = pos.float()[:, None, None] * self.inv
        cs = angle.cos().bfloat16(), angle.sin().bfloat16()
        exact = getattr(phase, "hs_exact", False)
        fused = exact or getattr(phase, "hs_fused", False)
        paired = getattr(phase, "hs_paired", fused)
        if paired:
            from .hs_index import paired_history
            if exact:
                from .hs_exact import graph_norm
            else:
                from .hs_norm import graph_norm
        shared_indices, first = None, {}
        for slot in range(106):
            if slot in (26, 54):
                before = x
                gate = self.gates[int(slot == 54)]
                beta = F.linear(F.rms_norm(x, (HIDDEN,)), *gate).sigmoid()
            i = slot if slot < 54 else slot - 28
            layer = self.layers[i] if phase is None else phase.layers[i]
            a = (graph_norm(x, layer["pre"])[1] if fused else
                 F.rms_norm(x, (HIDDEN,), layer["pre"], 1e-5))
            if phase is None:
                qa = w8(a, layer["qa"])
            else:
                qa, kv = phase.project(a, layer["qkv"]).split((2048, 576), -1)
            q = (graph_norm(qa, layer["qnorm"])[1] if fused else
                 F.rms_norm(qa, (2048,), layer["qnorm"], 1e-5))
            staged = None
            if 54 <= slot < 82:
                selected = first.pop(i)
            else:
                if "index" in layer and index_cache is not None:
                    suffix = getattr(phase, "suffix", None)
                    if suffix is not None and phase.index_dst is not None:
                        shared_indices, staged = phase.stage_indexed(a, q, kv, cs, pos, layer, slot)
                    else:
                        extra = {"selector": phase.select} if hasattr(phase, "select") else {}
                        if getattr(phase, "fast_step", False):
                            extra["project"] = phase.project
                        if suffix is not None:
                            extra["features"] = phase.c4.index_features
                        select_fn = paired_history if paired else select_history
                        shared_indices = select_fn(a, q, cs, pos, layer["index"], index_cache, slot, **extra)
                selected = shared_indices
                if 26 <= slot < 54:
                    first[i] = selected
            if phase is not None:
                kwargs = {} if staged is None else {"staged": staged}
                delta = phase.attention(q, kv, cs, pos, layer, slot, selected, **kwargs)
                del staged, kwargs
                if fused:
                    x, h = graph_norm(x, layer["post"], delta)
                else:
                    x = x + delta
                    h = F.rms_norm(x, (HIDDEN,), layer["post"], 1e-5)
                del delta
                x = x + phase.mlp(h, layer)
            else:
                q = w8(q, layer["qb"]).view(-1, HEADS, 256)
                q = torch.cat((q[..., :192], rotary(q[..., 192:], *cs)), -1)
                kv = w8(a, layer["ka"])
                lat = F.rms_norm(kv[:, :512], (512,), layer["knorm"], 1e-5)
                k, v = w8(lat, layer["kb"]).view(-1, HEADS, 448).split((192, 256), -1)
                rot = rotary(kv[:, None, 512:], *cs)
                k = torch.cat((k, rot.expand(-1, HEADS, -1)), -1)
                banks = cache(slot, torch.stack((k, v), 1))
                y = w8(attention(q, banks, pos, selected), layer["out"])
                dist.all_reduce(y, group=self.tp)
                x = x + y
                h = F.rms_norm(x, (HIDDEN,), layer["post"], 1e-5)
                intermediate = (F.silu(w8(h, layer["gate"]).float()) * w8(h, layer["up"]).float()).bfloat16()
                y = w8(intermediate, layer["down"]).float()
                if i >= 3:
                    y += routed(h, layer, self.rank)
                # With DP=PP=1 the two groups have identical rank order. Sum the
                # TP-sharded shared expert and disjoint whole experts in one collective.
                dist.all_reduce(y, group=self.ep if i >= 3 else self.tp)
                x = x + y.bfloat16()
            if slot in (53, 81):
                x = before + beta * (x - before)
            if getattr(phase, "capture_draft", False) and slot+1 in (82,88,94,100,106):
                phase.draft_taps.append(x)
        return F.rms_norm(x, (HIDDEN,), self.norm, 1e-5)
