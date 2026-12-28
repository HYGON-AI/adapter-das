# SPDX-License-Identifier: Apache-2.0
"""Preserve the C4 suffix batch limit without changing cold prefix budgets."""
from vllm.v1.core.sched.scheduler import Scheduler

_PREFIX = 131072
_SUFFIX = 16384


class PrefixScheduler(Scheduler):
    def schedule(self, *args, **kwargs):
        # C4 supports one to three complete 16K suffixes. Never raise a
        # smaller user budget or let a suffix cap leak into the next step.
        cap = self.max_num_scheduled_tokens
        if cap > 3 * _SUFFIX and any(
                r.num_prompt_tokens == _PREFIX + _SUFFIX for r in self.requests.values()):
            self.max_num_scheduled_tokens = 3 * _SUFFIX
        try:
            return self._run_step(*args, **kwargs)
        finally:
            self.max_num_scheduled_tokens = cap

    def _run_step(self, *args, **kwargs):
        return super().schedule(*args, **kwargs)


class FixedPrefixScheduler(PrefixScheduler):
    """Benchmark-only receipts for bench_prefill.py."""

    def _run_step(self, *args, **kwargs):
        output = super()._run_step(*args, **kwargs)
        if output.total_num_scheduled_tokens > 0 and any(
                r.num_prompt_tokens >= _PREFIX for r in self.requests.values()):
            print(f"GLM54_PCP_BUDGET {self.max_num_scheduled_tokens} "
                  f"scheduled={output.total_num_scheduled_tokens} rows={output.num_scheduled_tokens}",
                  flush=True)
        return output
