# SPDX-License-Identifier: Apache-2.0
"""Global token order within one DP rank. No whole-model prefill sub-batches."""
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.model_executor.layers.attention import Attention
from hcu_vllm_das.parallel.glm54_decode import flashmla
from hcu_vllm_das.parallel.glm54_decode.moe import StaticEP
from hcu_vllm_das.parallel.glm54_parallel import gather, replicas
from . import ifb_attention  # noqa: F401 - register graph boundaries
from .ifb_config import SLOTS, WINDOW
from .model import HIDDEN, TOP_K
from .preload import bind_weights, static_layout


def new_slot(config, name, window=False):
    return Attention(1, 160, 1 / 16, num_kv_heads=1,
                     per_layer_sliding_window=WINDOW if window else None,
                     cache_config=config.cache_config, prefix=name)


def attach(slot, source, w, inv, expert, block, limit, *, slot_id=None):
    if "absorbed_kb" not in w:
        w["absorbed_kb"] = flashmla.absorb(w["kb"])
    slot.ifb = SimpleNamespace(slot=slot_id, source=source, block=block, limit=limit, weights=w,
                               index=None, inv=inv, expert=expert)


def make_slots(config, plan):
    return nn.ModuleList(
        new_slot(config, f"model.layers.{i}.self_attn.attn", source != i)
        for i, (_, source, _) in enumerate(plan))


@support_torch_compile(dynamic_arg_dims={"x": 0, "positions": 0})
class IFBStack(nn.Module):
    def __init__(self, *, vllm_config, plan, names, prefix=""):
        super().__init__()
        self.plan = plan
        self.block = vllm_config.cache_config.block_size
        self.limit = vllm_config.model_config.max_model_len
        self.names = names

    def bind(self, text, slots):
        layers = replicas(text.layers, text.tp)
        expert = StaticEP(layers, static_layout(), text.emb.device, text.ep, text.rank, False)
        for slot, (weight, source, _) in enumerate(self.plan):
            attach(slots[slot], self.names[source], layers[weight],
                   text.inv, expert, self.block, self.limit, slot_id=slot)
        self.embed_tokens = nn.Embedding.from_pretrained(text.emb)
        self.gates = text.gates
        self.norm = text.norm

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        empty = positions.new_full((x.shape[0], TOP_K), -1, dtype=torch.long)
        saved = {}
        for i in range(SLOTS):
            if i in (26, 54):
                before = x
                gate = self.gates[int(i == 54)]
                beta = F.linear(F.rms_norm(x, (HIDDEN,)), *gate).sigmoid()
            owner = self.plan[i][2]
            selected = empty if owner == i else saved[owner]
            out = torch.empty_like(x)
            rows = torch.empty_like(empty) if owner == i else None
            torch.ops.vllm.glm54_ifb_attention(x, positions, selected, self.names[i], out, rows)
            if owner == i:
                saved[i] = rows
            x = torch.ops.vllm.glm54_ifb_experts(out, self.names[i])
            if i in (53, 81):
                x = before + beta * (x - before)
        return F.rms_norm(x, (HIDDEN,), self.norm, 1e-5)


def bind(model):
    bind_weights(model.text)
    model.model.bind(model.text, model.slots)
    model.lm_head = nn.Linear(HIDDEN, model.text.head.size(0) * 8, bias=False, device="meta")
    model.lm_head.weight = nn.Parameter(gather(model.text.head, model.text.tp), requires_grad=False)
    print(f"GLM54 IFB ready rank={model.text.rank} slots={SLOTS} SWA={WINDOW}", flush=True)
