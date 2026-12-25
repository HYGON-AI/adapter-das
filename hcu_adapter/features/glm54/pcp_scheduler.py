# SPDX-License-Identifier: Apache-2.0
"""Fixed-prefix Prefill matrix budgets, used only in the benchmark process."""
from vllm.v1.core.sched.scheduler import Scheduler


class FixedPrefixScheduler(Scheduler):
    def schedule(self, *args, **kwargs):
        cap = self.scheduler_config.max_num_batched_tokens
        suffix = any(r.num_prompt_tokens == 147456 for r in self.requests.values())
        self.max_num_scheduled_tokens = min(cap, 49152 if suffix else 65536)
        output = super().schedule(*args, **kwargs)
        if output.total_num_scheduled_tokens > 0 and any(
                r.num_prompt_tokens >= 131072 for r in self.requests.values()):
            print(f"GLM54_PCP_BUDGET {self.max_num_scheduled_tokens} "
                  f"scheduled={output.total_num_scheduled_tokens} rows={output.num_scheduled_tokens}",
                  flush=True)
        return output
