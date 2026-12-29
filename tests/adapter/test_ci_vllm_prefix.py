# SPDX-License-Identifier: Apache-2.0
import unittest

from tools import vllm_model_suite as suite
from tools import vllm_prefix_probe as probe


class PrefixProbeTests(unittest.TestCase):
    def test_model_and_engine_scoping(self):
        labels = '{engine="1",model_name="Qwen"}'
        lines = [f"vllm:prefix_cache_{key}_total{labels} {count}.0"
                 for key, count in (("hits", 32), ("queries", 70))]
        text = "\n".join(lines)
        noisy = text + "\n" + text.replace('engine="1"', 'engine="0"')
        self.assertEqual(probe.counters(noisy, "Qwen", 1), (32, 70))
        for raw in (lines[0], text + "\n" + lines[1], text.replace("32.0", "nan"),
                    text.replace("32.0", "-1"), text.replace("Qwen", "other")):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                probe.counters(raw, "Qwen", 1)

    def measure(self, hits=(0, 64, 0), *, mismatch=False, invalid=False, extra=0):
        counts, salts = [0, 0], []

        def generate(salt):
            counts[0] += hits[len(salts)]
            counts[1] += 96 + extra
            salts.append(salt)
            ids = [1] * 8
            if mismatch and len(salts) == 2:
                ids[-1] = 2
            if invalid:
                ids[1] = False
            return dict(choices=[dict(token_ids=ids, finish_reason="length")],
                        usage=dict(prompt_tokens=96))

        result = probe.measure(lambda: tuple(counts), generate)
        self.assertEqual(salts[0], salts[1])
        self.assertNotEqual(salts[1], salts[2])
        return result

    def test_same_prompt_control(self):
        self.assertEqual(self.measure(), dict(hits=[0, 64, 0], prompt_tokens=96,
                                              identical_token_ids=True, verdict="PASS"))
        for hits in ((0, 0, 0), (32, 32, 0), (0, 32, 32)):
            self.assertEqual(self.measure(hits)["verdict"], "FAIL")
        self.assertEqual(self.measure(mismatch=True)["verdict"], "FAIL")
        for args in (dict(invalid=True), dict(extra=1), dict(hits=(0, 97, 0)),
                     dict(hits=(0, 64, -1))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.measure(**args)

    def test_extension_compares_only_the_longer_prompt(self):
        def run(hits=(0, 64, 0, 128), sizes=(96, 151, 151, 151), mismatch=None):
            counts, salts = [0, 0], []

            def send(salt, extended=False):
                i = len(salts)
                self.assertEqual(extended, i > 0)
                salts.append(salt)
                counts[0] += hits[i]
                counts[1] += sizes[i]
                ids = [1 if extended else 2] * 8
                if mismatch == i:
                    ids[-1] = 3
                return dict(choices=[dict(finish_reason="length", token_ids=ids)],
                            usage=dict(prompt_tokens=sizes[i]))

            result = probe.measure(lambda: tuple(counts), send, extend=lambda s: send(s, True))
            self.assertEqual(salts[0], salts[1])
            self.assertNotEqual(salts[0], salts[2])
            self.assertEqual(salts[0], salts[3])
            return result

        self.assertEqual(run(), dict(hits=[0, 64, 0, 128], prompt_tokens=96,
                                     extended_tokens=151, identical_token_ids=True, verdict="PASS"))
        for hits in ((64, 64, 0, 128), (0, 0, 0, 128), (0, 64, 64, 128), (0, 64, 0, 0)):
            self.assertEqual(run(hits)["verdict"], "FAIL")
        for index in (1, 2, 3):
            self.assertEqual(run(mismatch=index)["verdict"], "FAIL")
        for sizes in ((96, 96, 96, 96), (96, 150, 151, 151)):
            with self.assertRaisesRegex(ValueError, "continuation"):
                run(hits=(0, 64, 0, 64), sizes=sizes)

    def test_qwen_gate_is_present_on_both_runs(self):
        cases = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_qwen_mtp_v036.json"))
        self.assertTrue(all(case["verify_prefix_cache"] for case in cases))
        self.assertTrue(any(case.get("enable_mamba_shared_prefix_checkpoint") for case in cases))
        for gate in ("prefix-cache", "prefix-extension"):
            ok = dict(gates={gate: "PASS"})
            self.assertEqual(suite._paired_gates(ok, ok)[gate], "PASS")
            self.assertEqual(suite._paired_gates(ok, dict(gates={}))[gate], "FAIL")
