# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in native Humming EP8 for MiniMax M3.1 Flash.

Construct once during model load on every EP rank. A worker's MoE layers use
the same IPC arena in stream order. Retire captured graphs before closing
the arena collectively, while the EP control group is still alive.
"""

import math
import os
from functools import cache
from importlib import import_module
from threading import Lock

from hcu_adapter.infra import kill_switch, registry

_RUNNERS = {}
_LOCK = Lock()


def enabled():
    return (
        os.getenv("SGLANG_MOE_BACKEND") == "humming_native"
        and not kill_switch.op_disabled("humming_megamoe")
    )


@cache
def _native():
    native = import_module("humming.ops.hip_megamoe")
    registry.register(
        "humming_megamoe", "humming", "hcu_adapter.kernels.humming_megamoe_dtk",
        registry.MECH_SEAM,
    )
    return native


def _require_enabled():
    if not enabled():
        raise RuntimeError("Humming native MegaMoE must be enabled before loading weights")


def pack_w4a8(raw, scale):
    """Pack raw SlimQuant [gate, up] or down bytes. Humming restores scale x16 once."""
    import torch

    _require_enabled()
    if raw.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Pack native MegaMoE weights before graph capture")
    if raw.dtype not in (torch.int8, torch.uint8) or raw.ndim != 3:
        raise ValueError("Expected unmodified SlimQuant expert bytes [E,N,K/2]")
    if raw.shape[:2] != (16, 6144) or raw.shape[2] not in (3072, 1536):
        raise ValueError("MiniMax EP8 requires W13 [16,6144,3072] or W2 [16,6144,1536]")
    if scale.device != raw.device or scale.shape not in ((16, 6144), (16, 6144, 1)):
        raise ValueError("Expected a raw scale per expert and output channel on the weight device")
    return _native().prepare_slimquant_w4a8_n32(raw.contiguous(), scale.contiguous())


def build_runner(
    *, group, role, capacity, activation_limit, activation_alpha, activation_beta,
    control_group=None,
):
    """Bind the native plan collectively before warmup. All layers reuse it."""
    import torch
    import torch.distributed as dist

    _require_enabled()
    if role not in ("prefill", "decode"):
        raise ValueError("Expected a prefill or decode role")
    max_capacity = 128 if role == "decode" else 8192
    if type(capacity) is not int or not 1 <= capacity <= max_capacity:
        raise ValueError(f"Expected {role} capacity in [1, {max_capacity}]")
    if dist.get_world_size(group) != 8:
        raise ValueError("MiniMax M3.1 Flash native MegaMoE requires EP8")
    if activation_limit is not None and not math.isfinite(activation_limit):
        raise ValueError("Expected a finite activation_limit or None")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Bind native MegaMoE before graph capture")
    device = torch.device("cuda", torch.cuda.current_device())
    key = (
        group, control_group, device, role, capacity, activation_limit,
        activation_alpha, activation_beta,
    )
    with _LOCK:
        if key not in _RUNNERS:
            native = _native()
            workspace = (
                native.HummingMegaMoEPrefillWorkspace if role == "prefill"
                else native.HummingMegaMoEDecodeWorkspace
            )
            plan = workspace(
                group, device, control_group=control_group,
                num_experts=128, topk=4, hidden=6144, inter=3072, capacity=capacity,
                activation_clamp_mode="swigluoai", activation_alpha=activation_alpha,
                activation_beta=activation_beta,
            )
            _RUNNERS[key] = _Runner(plan, role, capacity, activation_limit)
        return _RUNNERS[key]


def close_runners():
    """All EP ranks call this in the same order, before destroying their groups."""
    with _LOCK:
        for key, runner in list(_RUNNERS.items()):
            runner.plan.close(collective=True)
            runner.plan = None
            del _RUNNERS[key]


class _Runner:
    def __init__(self, plan, role, capacity, activation_limit):
        self.plan = plan
        self.role = role
        self.capacity = capacity
        self.activation_limit = activation_limit

    def __call__(
        self, hidden_states, topk_ids, topk_weights, w13, w2, *,
        shared_out=None, rounds=1, global_max_tokens=None,
    ):
        """All ranks participate even when this rank has zero rows.

        TopK includes the model's routed scaling factor. Native combine adds
        shared_out exactly once when supplied. Decode rounds are identical
        across ranks and determined from host-side batch metadata.
        """
        if self.plan is None:
            raise RuntimeError("Native MegaMoE workspace has been closed")
        rows = hidden_states.shape[0]
        if topk_ids is None or topk_weights is None:
            if rows:
                raise ValueError("Nonempty inputs require topk_ids and topk_weights")
            import torch

            topk_ids = hidden_states.new_empty((0, 4), dtype=torch.int32)
            topk_weights = hidden_states.new_empty((0, 4), dtype=torch.float32)

        if self.role == "prefill":
            if global_max_tokens is not None and type(global_max_tokens) is not int:
                raise ValueError("Expected global_max_tokens from host metadata")
            # Native P handles all chunks, including empty slices on idle ranks.
            return self.plan.forward(
                None, None, topk_ids, topk_weights, w13, w2,
                x_bf16=hidden_states, shared_out=shared_out, routed_scale=1.0,
                activation_limit=self.activation_limit, global_max_tokens=global_max_tokens,
            )

        if type(rounds) is not int or rounds < 1 or rows > rounds * self.capacity:
            raise ValueError("Decode requires enough synchronized EP rounds for all rows")
        if rounds == 1:
            return self.plan.forward(
                hidden_states, topk_ids, topk_weights, w13, w2,
                shared_out=shared_out, routed_scale=1.0, activation_limit=self.activation_limit,
            )

        # A single output allocation keeps all slices alive across graph replays.
        output = hidden_states.new_empty(hidden_states.shape)
        for start in range(0, rounds * self.capacity, self.capacity):
            part = slice(start, start + self.capacity)
            self.plan.forward(
                hidden_states[part], topk_ids[part], topk_weights[part], w13, w2,
                shared_out=shared_out[part] if shared_out is not None else None,
                out=output[part], routed_scale=1.0, activation_limit=self.activation_limit,
            )
        return output
