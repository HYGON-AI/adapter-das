# SPDX-License-Identifier: Apache-2.0
"""vLLM 0.33 defaults for the GLM-5.4 W4A8 eight-card IPC consumers."""
import os

from vllm.config import CompilationMode, CUDAGraphMode

# An IPC consumer cannot size its KV cache from the local weight footprint.
# These are per-rank budgets for the 96 GiB 08 layout, excluding DSA and graphs.
# PCP stores 106 compact 640-byte rows per token, including spare slots.
_PCP_KV_BYTES = (131072 + 3 * 16384 + 2048) * 106 * 640
_DECODE_KV_BYTES = 10752 << 20
_IFB_KV_BYTES = 8 << 30
DECODE_WIDTHS = (1, 2, 4, 8, 12, 16)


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
                cc.cudagraph_capture_sizes = [n for n in DECODE_WIDTHS if n <= sched.max_num_seqs]
        os.environ.setdefault("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "3600" if pcp else "1800")

    if cfg.cache_config.kv_cache_memory_bytes is None:
        budget = _PCP_KV_BYTES if pcp else _DECODE_KV_BYTES
        cfg.cache_config.kv_cache_memory_bytes = _IFB_KV_BYTES if ifb else budget
    if pcp:
        os.environ.setdefault("GPU_MAX_HW_QUEUES", "8")
    else:
        os.environ.setdefault("HIP_GRAPH_ACCUMULATE_DISPATCH", "0")
