# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the vLLM 0.36 synchronous pipeline token relay."""
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from hcu_adapter.bridges import vllm as bridge


@pytest.mark.parametrize("pp, asynchronous, custom, runner, diffusion, enabled, use_relay", [
    (1, False, None, "generate", False, True, False),
    (2, True, None, "generate", False, True, False),
    (2, None, None, "generate", False, True, False),
    (2, False, "external.Scheduler", "generate", False, True, False),
    (2, False, None, "pooling", False, True, False),
    (2, False, None, "generate", True, True, False),
    (2, False, None, "generate", False, False, False),
    (2, False, None, "generate", False, True, True),
    (4, False, None, "generate", False, True, True),
])
def test_sync_scheduler_selection(monkeypatch, pp, asynchronous, custom, runner,
                                  diffusion, enabled, use_relay):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", str(int(enabled)))
    scheduler = NS(async_scheduling=asynchronous, scheduler_cls=custom)
    cfg = NS(parallel_config=NS(pipeline_parallel_size=pp), scheduler_config=scheduler,
             model_config=NS(runner_type=runner, is_diffusion=diffusion))
    bridge._configure_036_defaults(cfg)
    bridge._configure_036_defaults(cfg)
    name = "hcu_adapter.bridges.vllm_pp_scheduler.SyncPPScheduler"
    assert scheduler.scheduler_cls == (name if use_relay else custom)
    assert scheduler.async_scheduling is asynchronous


@pytest.mark.parametrize("depth", [2, 3, 4, 8])
def test_relay_waits_for_final_prefill_and_preserves_other_requests(monkeypatch, depth):
    class Core:
        def _update_after_schedule(self, output):
            for key, count in output.num_scheduled_tokens.items():
                req = self.requests[key]
                req.num_computed_tokens += count
                req.is_prefill_chunk = req.num_computed_tokens < req.num_tokens

    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.scheduler", NS(Scheduler=Core))
    source = Path(bridge.__file__).with_name("vllm_pp_scheduler.py")
    scheduler = runpy.run_path(str(source))["SyncPPScheduler"]()
    scheduler.parallel_config = NS(pipeline_parallel_size=depth)
    scheduler.current_step = 10
    scheduler.requests = reqs = {
        k: NS(num_tokens=5, num_computed_tokens=0, next_decode_eligible_step=0)
        for k in ("final", "chunk", "waiting", "later")
    }
    reqs["later"].next_decode_eligible_step = 30
    scheduler._update_after_schedule(NS(num_scheduled_tokens={"final": 5, "chunk": 2, "later": 5}))
    assert reqs["final"].next_decode_eligible_step == 10 + depth
    assert reqs["chunk"].next_decode_eligible_step == 0
    assert reqs["waiting"].next_decode_eligible_step == 0
    assert reqs["later"].next_decode_eligible_step == 30
    scheduler.current_step += 1
    scheduler._update_after_schedule(NS(num_scheduled_tokens={"chunk": 3}))
    assert reqs["chunk"].next_decode_eligible_step == 11 + depth
    assert reqs["final"].next_decode_eligible_step == 10 + depth
