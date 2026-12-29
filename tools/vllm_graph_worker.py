# SPDX-License-Identifier: Apache-2.0
"""Opt-in Rust frontend diagnostics for the vLLM 0.36 GPU runner.

Add --cudagraph-metrics --worker-extension-cls tools.vllm_graph_worker.GraphDispatchWorker.
Snapshot the service log after warmup and again after the isolated requests.
tools.vllm_model_suite.graph_evidence reads the appended rows. A row represents
one target batch dispatch, not the number of device graph replays.
"""

import logging
import os
from functools import wraps

logger = logging.getLogger("vllm.hcu_graph_worker")


class GraphDispatchWorker:
    """Observe completed forwards on the engine's output rank only."""

    def init_worker_extension(self):
        # Core resolves auto selection before launching workers. Python already
        # logs this table and would count the same batches a second time.
        if os.environ.get("VLLM_USE_RUST_FRONTEND") != "1":
            raise ValueError("GraphDispatchWorker requires the Rust frontend")
        if not self.observability_config.cudagraph_metrics:
            raise ValueError("GraphDispatchWorker requires --cudagraph-metrics")
        pc = self.parallel_config
        # Match MultiprocExecutor._get_output_rank within each DP engine.
        output_rank = pc.world_size - pc.tensor_parallel_size * pc.prefill_context_parallel_size
        if self.rank != output_rank or hasattr(self, "_hcu_dispatch_observer"):
            return
        execute = self.execute_model

        @wraps(execute)
        def observe(scheduler_output):
            runner = self.model_runner
            previous = getattr(runner.execute_model_state, "cudagraph_stats", None)
            result = execute(scheduler_output)
            # No-forward steps can leave stale state. Dummy runs have no stats.
            # sample_tokens consumes this state immediately after execute_model.
            stat = getattr(runner.execute_model_state, "cudagraph_stats", None)
            if (scheduler_output.total_num_scheduled_tokens > 0 and stat is not None
                    and stat is not previous and stat.num_unpadded_tokens > 0):
                # One atomic log record per batch. No interval buffer to leak
                # pre-probe requests into a later evaluation window.
                logger.info(
                    "HCU worker dispatch dp=%s rank=%s - Mode: %s **CUDAGraph Stats:** "
                    "| %s | %s | %s | %s | 1 |",
                    pc.data_parallel_rank, self.rank, runner.cudagraph_manager.cudagraph_mode,
                    stat.num_unpadded_tokens, stat.num_padded_tokens, stat.num_paddings,
                    stat.runtime_mode,
                )
            return result

        self._hcu_dispatch_observer = observe
        self.execute_model = observe

    def destroy_worker_extension(self):
        observer = vars(self).pop("_hcu_dispatch_observer", None)
        if observer is not None and self.execute_model is observer:
            self.execute_model = observer.__wrapped__
