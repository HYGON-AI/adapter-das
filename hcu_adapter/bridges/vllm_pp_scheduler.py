# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Synchronous PP token relay for vLLM 0.36 (upstream PRs #52179 and #72920)."""

from vllm.v1.core.sched.scheduler import Scheduler


class SyncPPScheduler(Scheduler):
    """Keep independent requests in flight while waiting for the sampled token."""

    def _update_after_schedule(self, scheduler_output):
        super()._update_after_schedule(scheduler_output)
        # Core has now classified prefill chunks. Drafts can arrive before the
        # sampled token, so num_tokens_with_spec alone is not a readiness test.
        ready = self.current_step + self.parallel_config.pipeline_parallel_size
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            if not request.is_prefill_chunk:
                request.next_decode_eligible_step = max(request.next_decode_eligible_step, ready)
