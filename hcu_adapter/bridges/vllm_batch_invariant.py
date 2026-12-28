# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Keep vLLM 0.36 batch-invariant GEMM inside the HCU shared memory budget."""

from functools import wraps
import os
import sys

from hcu_adapter.infra import hcu_env
from hcu_adapter.infra.kill_switch import op_disabled


def prepare_flash_attention():
    """DTK snapshots this flag on import, including indirect imports from MLA."""
    from vllm import envs

    if (getattr(envs, "VLLM_BATCH_INVARIANT", False)
            and hcu_env.vllm_custom_ops_allowed()
            and "flash_attn.flash_attn_interface" not in sys.modules):
        os.environ.setdefault("FA_BATCH_INVARIANCE_ENABLE", "1")


def install():
    from vllm import envs

    if (not getattr(envs, "VLLM_BATCH_INVARIANT", False)
            or not hcu_env.vllm_custom_ops_allowed()
            or op_disabled("vllm_batch_invariant")):
        return False

    from .vllm import detect_hcu

    if detect_hcu().architecture not in ("gfx936", "gfx938"):
        return False

    import torch
    from vllm.model_executor.determinism import batch_invariant

    select = getattr(batch_invariant, "_get_matmul_config", None)
    if select is None or getattr(select, "_hcu_stages", False):
        return False

    @wraps(select)
    def choose(M, N, K, dtype, default):
        config = select(M, N, K, dtype, default)
        # Preserve upstream tuning, tile geometry and K reduction order.
        # This fallback uses up to 96 KiB at three stages on a 64 KiB HCU.
        if (config is default and dtype in (torch.bfloat16, torch.float16)
                and config.get("BLOCK_SIZE_M") == 128
                and config.get("BLOCK_SIZE_N") == 128
                and config.get("BLOCK_SIZE_K") == 64
                and config.get("num_stages") == 3):
            return dict(config, num_stages=2)
        return config

    choose._hcu_stages = True
    batch_invariant._get_matmul_config = choose
    return True
