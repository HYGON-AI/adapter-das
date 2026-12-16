"""M3 W16A16 candidate using the 028 public aiter.moe API, raw Triton layout."""
import logging
import os
import torch

_OP = None
_SCOPE_PID = None
_SCOPE_M3 = False

def configure(config):
    global _SCOPE_PID, _SCOPE_M3
    hf = getattr(getattr(config, "model_config", None), "hf_config", None)
    _SCOPE_PID = os.getpid()
    _SCOPE_M3 = (getattr(hf, "model_type", None) == "minimax_m3_vl"
                 and getattr(hf, "architectures", None) == ["MiniMaxM3SparseForConditionalGeneration"])

def scoped():
    return _SCOPE_PID == os.getpid() and _SCOPE_M3


def matches(m):
    return str(getattr(m.activation, "value", m.activation)) == "swigluoai_uninterleave"

def support(m):
    from vllm.config import get_current_vllm_config_or_none
    c = get_current_vllm_config_or_none()
    hf = getattr(getattr(c, "model_config", None), "hf_config", None)
    if not scoped() and getattr(hf, "model_type", None) != "minimax_m3_vl":
        return False, "M3 AITER candidate is model-scoped"
    if (m.moe_backend != "aiter" or m.in_dtype != torch.bfloat16
            or m.swiglu_alpha != 1.702 or m.swiglu_beta != 1.0
            or m.swiglu_limit != 7.0 or m.has_bias or m.is_lora_enabled):
        return False, "M3 AITER candidate requires BF16 OAI alpha=1.702 beta=1 limit=7 without bias/LoRA"
    q = m.moe_parallel_config
    if q.enable_eplb or q.dp_size != 1 or q.pcp_size != 1:
        return False, "M3 AITER candidate excludes EPLB/DP/PCP"
    if (m.hidden_dim_unpadded != m.hidden_dim
            or m.intermediate_size_per_partition_unpadded != m.intermediate_size_per_partition
            or m.tp_shard_with_padding or m.aiter_fmoe_shared_expert_enabled):
        return False, "M3 AITER requires unpadded independent experts"
    return True, None

def convert(w1, w2):
    # Core stores [all gates, all ups]; vendor OAI consumes alternating lanes.
    e, twice_n, k = w1.shape
    return w1.reshape(e, 2, twice_n // 2, k).transpose(1, 2).contiguous().reshape_as(w1), w2

def prepare():
    global _OP
    if _OP is not None:
        return
    from aiter.moe import aiter_moe, get_aiter_moe_config
    @torch.library.custom_op("hcu_adapter::m3_aiter_moe", mutates_args=(), device_types="cuda")
    def execute(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
                weights: torch.Tensor, ids: torch.Tensor, expert_map: torch.Tensor | None,
                global_experts: int) -> torch.Tensor:
        valid = ids >= 0
        local_ids = ids
        if expert_map is not None:
            if expert_map.ndim != 1:
                raise ValueError("M3 AITER expert map must be one-dimensional")
            mapping = expert_map
            if mapping.numel() == global_experts + 1:
                # Core may append a padding sentinel to the canonical map.
                # Local slot zero is valid; never reinterpret it as a mask.
                mapping = mapping[:-1]
            elif mapping.numel() != global_experts:
                raise ValueError("M3 AITER global/local expert-map size mismatch")
            valid = valid & (ids < mapping.numel())
            local_ids = mapping[ids.clamp(0, mapping.numel() - 1).long()]
        elif global_experts not in (-1, w1.shape[0]):
            raise ValueError("M3 AITER EP requires an explicit expert map")
        valid = valid & (local_ids >= 0) & (local_ids < w1.shape[0])
        local_experts = w1.shape[0]
        topk = ids.shape[1]
        inactive_ids = local_experts + torch.arange(topk, device=ids.device)
        ids = torch.where(valid, local_ids, inactive_ids).int()
        weights = torch.where(valid, weights, 0).float()
        x = torch.where(valid.any(dim=1, keepdim=True), x, 0)
        expert_map = torch.cat((
            torch.arange(local_experts, device=ids.device, dtype=torch.int32),
            torch.full((topk,), -1, device=ids.device, dtype=torch.int32),
        ))
        global_experts = local_experts + topk
        # Explicit raw Triton solution avoids silently mixing ASM shuffled weights.
        ok, cfg = get_aiter_moe_config(x.shape[0], w1.shape[0], w1.shape[1],
            w2.shape[1], w1.shape[2], ids.shape[1], 0, x.dtype, "w16a16",
            activation="swigluoai", spec_sol_type="triton", use_shuffle=0)
        if not ok or cfg.solution_type != "triton" or cfg.need_shuffle:
            raise RuntimeError("AITER has no matching raw M3 Triton solution")
        return aiter_moe(x, w1, w2, weights, ids, cfg, activation="swigluoai",
            global_num_experts=global_experts, expert_map=expert_map,
            use_weight_shuffle=False, output_dtype=x.dtype,
            gemm1_alpha=1.702, gemm1_limit=7.0)
    @execute.register_fake
    def fake(x, w1, w2, weights, ids, expert_map, global_experts):
        return torch.empty_like(x)
    _OP = execute
    logging.getLogger("hcu.adapter").info("M3 AITER candidate: aiter.moe raw Triton solution, OAI alpha=1.702 beta=1 limit=7")

def apply(m, output, x, w1, w2, weights, ids, expert_map, global_experts):
    if _OP is None:
        raise RuntimeError("M3 AITER op not prepared")
    if x.dtype != torch.bfloat16 or w1.dtype != x.dtype or w2.dtype != x.dtype:
        raise ValueError("M3 AITER input/weight dtype mismatch")
    result = _OP(x, w1, w2, weights.float(), ids.int(), expert_map, global_experts)
    output.copy_(result)
    return output
