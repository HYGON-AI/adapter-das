# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase

from tools.vllm_request_memory import estimate


class TestRequestMemory(TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            model_config=SimpleNamespace(
                max_model_len=1 << 20, uses_mrope=True, mrope_num_dims=3
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=1024, max_num_batched_tokens=8192),
            speculative_config=None,
        )

    def test_positions_scale_with_sequences_not_batch_tokens(self):
        before = estimate(self.config, uva=True)
        self.assertEqual(before["pinned_bytes_per_worker"], 16 << 30)
        self.assertEqual(before["device_bytes_per_worker"], 0)
        self.config.scheduler_config.max_num_batched_tokens = 16384
        self.assertEqual(estimate(self.config, uva=True)["pinned_bytes_per_worker"], 16 << 30)
        self.config.scheduler_config.max_num_seqs = 64
        self.assertEqual(estimate(self.config, uva=True)["pinned_bytes_per_worker"], 1 << 30)

    def test_dense_history_retains_host_positions(self):
        self.config.speculative_config = SimpleNamespace(
            speculator_config=SimpleNamespace(prefer_dense_token_history=True)
        )
        report = estimate(self.config, uva=True)
        self.assertEqual(report["pinned_bytes_per_worker"], 12 << 30)
        self.assertEqual(report["device_bytes_per_worker"], 4 << 30)

    def test_no_uva(self):
        report = estimate(self.config, uva=False)
        self.assertEqual(report["pinned_bytes_per_worker"], 0)
        self.assertEqual(report["device_bytes_per_worker"], 16 << 30)

    def test_no_mrope(self):
        self.config.model_config = SimpleNamespace(max_model_len=4096, uses_mrope=False)
        self.assertEqual(estimate(self.config, uva=True)["pinned_bytes_per_worker"], 16 << 20)

    def test_reject_unresolved_length(self):
        self.config.model_config.max_model_len = -1
        with self.assertRaises(ValueError):
            estimate(self.config, uva=True)
