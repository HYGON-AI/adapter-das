# SPDX-License-Identifier: Apache-2.0
"""No hardware required. Keep synthetic performance and quality gates separate."""
import unittest

from tools.vllm_simulation_probe import verify


class SimulationEvidenceTests(unittest.TestCase):
    def test_fill_rejects_prefix_hits_and_counter_reset(self):
        def sample(external, local, computed):
            return "\n".join(
                f'vllm:prompt_tokens_by_source_total{{source="{key}"}} {count}.0'
                for key, count in [
                    ("external_kv_transfer", external), ("local_cache_hit", local),
                    ("local_compute", computed),
                ]
            )

        before = sample(768, 0, 3)
        self.assertEqual(verify("fill", before, sample(1536, 0, 6))["local_compute"], 3)
        for after in (sample(768, 768, 6), sample(768, 0, 3), sample(0, 0, 3)):
            with self.assertRaises(ValueError):
                verify("fill", before, after)

    def test_mtp_requires_every_position_even_if_total_matches(self):
        def sample(positions):
            values = ["vllm:spec_decode_num_drafts_total 96",
                      "vllm:spec_decode_num_draft_tokens_total 288",
                      "vllm:spec_decode_num_accepted_tokens_total 192"]
            for i, n in enumerate(positions):
                values.append(
                    f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}} {n}'
                )
            return "\n".join(values)

        good = sample((96, 96, 0))
        self.assertEqual(verify("mtp3", "", good)["spec_decode_num_accepted_tokens"], 192)
        for bad in (sample((96, 64, 32)), sample((96, 96)), good.replace("288", "nan")):
            with self.assertRaises(ValueError):
                verify("mtp3", "", bad)
