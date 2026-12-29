# SPDX-License-Identifier: Apache-2.0
"""Single physical GLM prediction layer reused by vLLM's native MTP proposer."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed import get_dp_group, get_ep_group
from vllm.models.deepseek_v32.common.kernels import fused_eh_norm
from hcu_vllm_das.parallel.glm54_decode.moe import StaticEP
from hcu_vllm_das.parallel.glm54_parallel import replicas
from hcu_vllm_das.parallel.glm54_placement import tables
from .ifb import attach, new_slot
from .ifb_config import DRAFT, fast_hisparse
from .model import HIDDEN, TOP_K, Reader
from .preload import static_layout


class Glm54MTPModel(nn.Module):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        self.model = nn.Module()  # vLLM shares target.embed_tokens and lm_head
        self.slot = new_slot(vllm_config, f"draft.layers.{DRAFT}.self_attn.attn")
        self.config = vllm_config.speculative_config.draft_model_config.hf_config

    def read_prediction_layer(self, cfg, path):
        dp = get_dp_group()
        with ExitStack() as stack:
            reader = Reader(Path(path), stack, dp.rank_in_group)
            base = f"model.language_model.layers.{DRAFT}."
            self.enorm, self.hnorm, self.proj, self.norm = (
                reader.get(base + name + ".weight")
                for name in ("enorm", "hnorm", "eh_proj", "shared_head.norm"))
            w = reader.layer(DRAFT, draft=True)
            if any(not key.startswith(base) for key in reader.loaded):
                raise RuntimeError("Unexpected target read in GLM54 MTP")
        w, = replicas([w], dp.device_group)
        placement = static_layout()[0]
        device = self.norm.device
        w["physical"] = tables(placement, device)[0]
        expert = SimpleNamespace(group=get_ep_group().device_group, rank=dp.rank_in_group,
                                 e=len(placement) // 8, route=StaticEP.route)
        inv = 8000000.0 ** (-torch.arange(32, device=device, dtype=torch.float32) / 32)
        attach(self.slot, self.slot.layer_name, w, inv, expert,
               cfg.cache_config.block_size, cfg.model_config.max_model_len)
        self.slot.ifb.fast = fast_hisparse(cfg)
        self.slot.ifb.radix = self.slot.ifb.fast and bool(cfg.additional_config.get("glm54_hs_radix"))
        if self.slot.ifb.fast:
            import os
            # Both are opt-in. All EP peers must use the same expert graph policy.
            self.slot.ifb.pieces_on = os.getenv("GLM54_MTP_ATTN_GRAPH") == "1"
            self.slot.ifb.expert_graph = os.getenv("GLM54_MTP_EXPERT_GRAPH") == "1"
            print(f"GLM54 fast draft rank={dp.rank_in_group} split_k=2,1,1", flush=True)
        print(f"GLM54 MTP rank={dp.rank_in_group} layer={DRAFT} tensors={len(reader.loaded)}", flush=True)

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids.long())

    def forward(self, input_ids, positions, hidden_states, intermediate_tensors=None,
                inputs_embeds=None, spec_step_idx=0):
        tokens = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        eh = fused_eh_norm(positions, tokens, hidden_states, self.enorm, self.hnorm, 1e-5)
        x = F.linear(eh, self.proj)
        empty = positions.new_full((len(x), TOP_K), -1, dtype=torch.long)
        name = self.slot.layer_name
        out = torch.empty_like(x)
        torch.ops.vllm.glm54_ifb_attention(x, positions, empty, name, out, torch.empty_like(empty))
        x = torch.ops.vllm.glm54_ifb_experts(out, name)
        return F.rms_norm(x, (HIDDEN,), self.norm, 1e-5)

    def get_top_tokens(self, hidden_states):
        # Called only by the vLLM greedy, non-tree draft path.
        if getattr(self.slot.ifb, "fast", False):
            from .hs_fast import head
            if hasattr(self.lm_head, "project_words"):
                return self.lm_head.project_words(hidden_states, top=True)
            return head(hidden_states, self.lm_head.weight, top=True)
        return self.compute_logits(hidden_states).argmax(-1)

    def compute_logits(self, hidden_states, spec_step_idx=0):
        return self.lm_head(hidden_states).float()
