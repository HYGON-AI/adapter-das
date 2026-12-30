# SPDX-License-Identifier: Apache-2.0
"""vLLM 0.33 defaults for the GLM-5.4 W4A8 eight-card services."""
import os

from .ifb_config import DIRECT, PHASE_FORMATS, hisparse

from vllm.config import CompilationMode, CUDAGraphMode

# An IPC consumer cannot size its KV cache from the local weight footprint.
# These are per-rank budgets for the 96 GiB 08 layout, excluding DSA and graphs.
# PCP stores 106 compact 640-byte rows per token, including spare slots.
_PCP_KV_BYTES = (131072 + 3 * 16384 + 2048) * 106 * 640
_DECODE_KV_BYTES = 10752 << 20
_IFB_KV_BYTES = 8 << 30
_PAGED_MTP_MAX_LEN = 148480
# 106 target slots and one draft slot share the 16-token block namespace.
_PAGED_MTP_KV_BYTES = (_PAGED_MTP_MAX_LEN + 1024) * 107 * 640
_PAGED_MTP_MAX_STEP_TOKENS = 512
DECODE_WIDTHS = (1, 2, 4, 8, 12, 16)


def native_widths(requests, mtp, host=False, drafts=3):
    # The graph bucket counts query rows, including the anchor token.
    if mtp and drafts == 5 and host and requests == 8:
        return [6, 12, 24, 48]
    if mtp and drafts != 3:
        raise ValueError("Unsupported GLM54 MTP depth or batch")
    step = 4 if mtp else 1
    if host and mtp and requests == 12:
        return [4, 8, 12, 16, 32, 48]
    if mtp and requests == 16:
        # Paged verification reuses a 16-row wave. Capturing every intermediate
        # width pins extra graph memory needed by real 512-token prompt chunks.
        return [4, 8, 12, 16, 32, 48, 64] if host else [4, 8, 16, 32, 64]
    if host and mtp and requests == 8:
        return [4, 8, 12, 16, 32]
    if mtp and requests > 4:
        raise ValueError("Unsupported GLM54 MTP3 sequences per DP rank")
    return [n for n in DECODE_WIDTHS if n % step == 0 and n <= requests * step]


def configure_decode_mtp(cfg):
    """Enable standard MTP verification within the paged DP8 memory budget."""
    if (cfg.load_config.load_format not in PHASE_FORMATS
            or getattr(cfg, "speculative_config", None) is not None
            or getattr(cfg, "kv_transfer_config", None) is not None
            or hisparse(cfg)
            or getattr(cfg.cache_config, "enable_prefix_caching", None) is not True
            or getattr(cfg.parallel_config, "use_ubatching", False)
            or getattr(cfg, "lora_config", None) is not None):
        return

    sched = cfg.scheduler_config
    requests = sched.max_num_seqs
    step_tokens = getattr(sched, "max_num_batched_tokens", None)
    limit = cfg.model_config.max_model_len
    if cfg.load_config.load_format == DIRECT:
        # Paged MTP has full graph coverage for 1–4 or 16 sequences per rank.
        # Stay within the original prompt scratch limit and allow four rows
        # per sequence (one target token plus three speculative tokens).
        if (requests not in (1, 2, 3, 4, 16) or not 0 < limit <= _PAGED_MTP_MAX_LEN
                or step_tokens is None or not 4 * requests <= step_tokens <= _PAGED_MTP_MAX_STEP_TOKENS):
            return
    elif (limit, requests, step_tokens) != (_PAGED_MTP_MAX_LEN, 16, _PAGED_MTP_MAX_STEP_TOKENS):
        return

    from vllm.config.speculative import SpeculativeConfig

    cfg.speculative_config = SpeculativeConfig(
        target_model_config=cfg.model_config,
        target_parallel_config=cfg.parallel_config,
        method="mtp", num_speculative_tokens=3,
        use_local_argmax_reduction=True,
    )
    if cfg.load_config.load_format == DIRECT and cfg.cache_config.kv_cache_memory_bytes is None:
        cfg.cache_config.kv_cache_memory_bytes = _PAGED_MTP_KV_BYTES


def configure_serving(cfg, *, pcp, ifb):
    """Apply only missing values before vLLM resolves scheduling and graphs."""
    sched, cc = cfg.scheduler_config, cfg.compilation_config
    if not ifb:
        if sched.async_scheduling is None:
            sched.async_scheduling = False
        if pcp:
            cfg.model_config.enforce_eager = True
            if sched.scheduler_cls is None and not sched.async_scheduling:
                sched.scheduler_cls = "hcu_adapter.features.glm54.pcp_scheduler.PrefixScheduler"
        else:
            if cc.mode is None:
                cc.mode = CompilationMode.NONE
            if cc.cudagraph_mode is None:
                cc.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
            if cc.cudagraph_capture_sizes is None and cc.max_cudagraph_capture_size is None:
                cc.cudagraph_capture_sizes = native_widths(
                    sched.max_num_seqs, getattr(cfg, "speculative_config", None) is not None, hisparse(cfg),
                    getattr(getattr(cfg, "speculative_config", None), "num_speculative_tokens", 3))
        os.environ.setdefault("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "3600" if pcp else "1800")

    if cfg.cache_config.kv_cache_memory_bytes is None:
        budget = _PCP_KV_BYTES if pcp else _DECODE_KV_BYTES
        if (not pcp and not ifb and not hisparse(cfg) and sched.max_num_seqs == 16
                and getattr(cfg, "speculative_config", None) is not None
                and cfg.model_config.max_model_len == _PAGED_MTP_MAX_LEN):
            # A larger pool crowds out the transient FP32 attention banks.
            budget = _PAGED_MTP_KV_BYTES
        if hisparse(cfg):
            # One scheduler KV address space for the main model, one padded draft layer.
            budget = sched.max_num_seqs * (cfg.model_config.max_model_len + 1536) * 2 * 640
        cfg.cache_config.kv_cache_memory_bytes = _IFB_KV_BYTES if ifb else budget
    if pcp:
        os.environ.setdefault("GPU_MAX_HW_QUEUES", "8")
    else:
        os.environ.setdefault("HIP_GRAPH_ACCUMULATE_DISPATCH", "0")
