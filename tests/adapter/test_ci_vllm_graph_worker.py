# SPDX-License-Identifier: Apache-2.0
"""Exercise worker dispatch evidence without importing torch or vLLM."""

import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from tools.vllm_graph_worker import GraphDispatchWorker, logger
from tools.vllm_model_suite import SuiteError, graph_evidence


def batch(mode="FULL", tokens=1):
    stat = NS(runtime_mode=mode, num_unpadded_tokens=tokens,
              num_padded_tokens=4, num_paddings=4 - tokens)
    return NS(total_num_scheduled_tokens=tokens, stat=stat)


class Worker(GraphDispatchWorker):
    def __init__(self, rank=0, tp=1, pp=1, pcp=1):
        self.rank = rank
        self.parallel_config = NS(world_size=tp * pp * pcp, tensor_parallel_size=tp,
                                  prefill_context_parallel_size=pcp, data_parallel_rank=2)
        self.observability_config = NS(cudagraph_metrics=True)
        self.model_runner = NS(execute_model_state=None,
                               cudagraph_manager=NS(cudagraph_mode="FULL_AND_PIECEWISE"))

    def execute_model(self, scheduler_output):
        self.model_runner.execute_model_state = NS(cudagraph_stats=scheduler_output.stat)
        return scheduler_output


@patch.dict(os.environ, VLLM_USE_RUST_FRONTEND="1")
class GraphWorkerTests(unittest.TestCase):
    def test_only_new_dispatches_in_each_window(self):
        worker = Worker()
        worker.init_worker_extension()
        worker.init_worker_extension()
        start = "Graph capturing finished in 2 secs\n"
        with self.assertLogs(logger, level="INFO") as log:
            worker.execute_model(batch("PIECEWISE", 3))
            item = batch()
            self.assertIs(worker.execute_model(scheduler_output=item), item)
            worker.execute_model(batch())
        self.assertEqual(len(log.output), 3)
        probe, first, second = (line + "\n" for line in log.output)
        before = start + probe
        after = before + first + second
        report = graph_evidence(after, previous_log=before)
        self.assertEqual(report["source"], "worker_dispatch")
        self.assertEqual(report["dispatches"], {"FULL": 2, "PIECEWISE": 0, "NONE": 0})
        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(graph_evidence(after, previous_log=start)["verdict"], "PASS")
        with self.assertRaises(SuiteError):
            graph_evidence(after + start, previous_log=after)
        with self.assertRaisesRegex(SuiteError, "mixed"):
            graph_evidence(after + "**CUDAGraph Stats:**", previous_log=before)
        with self.assertRaisesRegex(SuiteError, "invalid worker"):
            graph_evidence(after + "| 1 | 1 | 0 | FULL | 1 |", previous_log=before)

    def test_single_output_rank_and_worker_mode(self):
        with self.assertLogs(logger, level="INFO") as log:
            for rank in range(8):
                worker = Worker(rank, tp=2, pp=2, pcp=2)
                worker.init_worker_extension()
                worker.model_runner.cudagraph_manager.cudagraph_mode = "PIECEWISE"
                worker.execute_model(batch("PIECEWISE", 3))
                worker.destroy_worker_extension()
                worker.execute_model(batch())
        self.assertEqual(len(log.output), 1)
        self.assertIn("dp=2 rank=4 - Mode: PIECEWISE", log.output[0])
        start = "Graph capturing finished in 1 sec\n"
        report = graph_evidence(start + log.output[0], previous_log=start, expected_mode="PIECEWISE")
        self.assertEqual(report["verdict"], "PASS")

    def test_no_count_for_stale_idle_dummy_or_failed_work(self):
        worker = Worker()
        worker.init_worker_extension()
        stale = batch()
        worker.model_runner.execute_model_state = NS(cudagraph_stats=stale.stat)
        with self.assertNoLogs(logger):
            worker.execute_model(stale)
            worker.execute_model(NS(total_num_scheduled_tokens=0, stat=batch().stat))
            worker.execute_model(NS(total_num_scheduled_tokens=1, stat=None))
            worker.execute_model(batch(tokens=0))
        worker.destroy_worker_extension()
        worker.execute_model = Mock(side_effect=RuntimeError("failed forward"))
        worker.init_worker_extension()
        with self.assertNoLogs(logger), self.assertRaisesRegex(RuntimeError, "failed forward"):
            worker.execute_model(batch())
        replacement = Mock()
        worker.execute_model = replacement
        worker.destroy_worker_extension()
        self.assertIs(worker.execute_model, replacement)

    def test_requires_rust_and_metrics(self):
        worker = Worker()
        with patch.dict(os.environ, VLLM_USE_RUST_FRONTEND="0"):
            with self.assertRaisesRegex(ValueError, "Rust"):
                worker.init_worker_extension()
        worker.observability_config.cudagraph_metrics = False
        with self.assertRaisesRegex(ValueError, "cudagraph-metrics"):
            worker.init_worker_extension()
