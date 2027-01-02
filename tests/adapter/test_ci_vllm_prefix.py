# SPDX-License-Identifier: Apache-2.0
import io
import json
import unittest
from unittest.mock import Mock, patch

from tools import vllm_model_suite as suite
from tools import vllm_parallel_profile as profile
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

    def measure(self, hits=(0, 64, 0), *, mismatch=False, invalid=False, extra=0,
                prompt=None, shift=False, output=1):
        counts, salts = [0, 0], []

        def generate(salt):
            counts[0] += hits[len(salts)]
            counts[1] += 96 + extra
            salts.append(salt)
            ids = [output] * 8
            if mismatch and len(salts) == 2:
                ids[-1] = 2
            if invalid:
                ids[1] = False
            echoed = list(range(96)) if prompt is None else prompt
            if shift and len(salts) == 2:
                echoed = echoed[::-1]
            return dict(choices=[dict(token_ids=ids, prompt_token_ids=echoed, finish_reason="length")],
                        usage=dict(prompt_tokens=96))

        result = probe.measure(lambda: tuple(counts), generate)
        self.assertEqual(salts[0], salts[1])
        self.assertNotEqual(salts[1], salts[2])
        return result

    def test_same_prompt_control(self):
        self.assertEqual(self.measure(), dict(hits=[0, 64, 0], prompt_tokens=96,
                                              cold_reference_sha256=probe._reference(list(range(96)), [1] * 8),
                                              identical_token_ids=True, verdict="PASS"))
        for hits in ((0, 0, 0), (32, 32, 0), (0, 32, 32)):
            self.assertEqual(self.measure(hits)["verdict"], "FAIL")
        self.assertEqual(self.measure(mismatch=True)["verdict"], "FAIL")
        for args in (dict(invalid=True), dict(extra=1), dict(hits=(0, 97, 0)), dict(shift=True),
                     dict(prompt=[True] * 96), dict(prompt=[1] * 95),
                     dict(hits=(0, 64, -1))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.measure(**args)

    def test_same_length_prefix_controls(self):
        def run(hits=(0, 64, 0, 0, 64), mismatch=None, lookahead=0):
            counts, salts, prompts = [0, 0], [], []

            def generate(salt, ids):
                index = len(salts)
                salts.append(salt)
                prompts.append(ids)
                counts[0] += hits[index]
                counts[1] += len(ids)
                output = [index if index in (0, 2, mismatch) else 7] * 8
                return dict(choices=[dict(token_ids=output, prompt_token_ids=ids, finish_reason="length")],
                            usage=dict(prompt_tokens=len(ids)))

            report = probe.shared_prefix(lambda: tuple(counts), generate, list(range(100)), 64,
                                         hash_lookahead_tokens=lookahead)
            self.assertEqual({len(ids) for ids in prompts}, {65 + lookahead})
            self.assertEqual(report["shared_tokens"], 64 + lookahead)
            self.assertEqual(report["expected_hits"], 64)
            self.assertEqual(prompts[0][:-1], prompts[1][:-1])
            self.assertNotEqual(prompts[0][-1], prompts[1][-1])
            self.assertNotEqual(prompts[1][0], prompts[2][0])
            self.assertEqual(prompts[1], prompts[3])
            self.assertEqual(prompts[1], prompts[4])
            self.assertEqual(salts[:3], [salts[4]] * 3)
            self.assertNotEqual(salts[3], salts[4])
            return report["verdict"]

        self.assertEqual(run(), "PASS")
        for lookahead in (1, 3, 5):
            self.assertEqual(run(lookahead=lookahead), "PASS")
            for hit in (32, 64 + lookahead):
                self.assertEqual(run((0, hit, 0, 0, hit), lookahead=lookahead), "FAIL")
        for hits in ((1, 64, 0, 0, 64), (0, 0, 0, 0, 64), (0, 64, 1, 0, 64),
                     (0, 64, 0, 1, 64), (0, 64, 0, 0, 0), (0, 65, 0, 0, 65),
                     (0, 32, 0, 0, 64), (0, 64, 0, 0, 32)):
            with self.subTest(hits=hits):
                self.assertEqual(run(hits), "FAIL")
        for i in (1, 3, 4):
            self.assertEqual(run(mismatch=i), "FAIL")
        for size in (0, True, 100):
            with self.assertRaises(ValueError):
                probe.shared_prefix(None, None, list(range(100)), size)

    def test_hash_lookahead_preserves_boundary_and_capacity(self):
        for limit in (3083, 3084):
            reply = json.dumps(dict(tokens=list(range(2999)), max_model_len=limit))
            with patch.object(probe, "request", return_value=reply), patch.object(probe, "shared_prefix") as measure:
                if limit < 3084:
                    with self.assertRaisesRegex(ValueError, "max_model_len"):
                        probe.run("local", 8000, shared_prefix_tokens=3072, hash_lookahead_tokens=3)
                    measure.assert_not_called()
                else:
                    probe.run("local", 8000, shared_prefix_tokens=3072, hash_lookahead_tokens=3)
                    tokens, size = measure.call_args.args[2:]
                    self.assertEqual((len(tokens), size), (3076, 3072))
                    self.assertEqual(measure.call_args.kwargs["hash_lookahead_tokens"], 3)
        for size, lookahead in ((None, 3), (False, 3), (0, 3), (64, -1), (64, True)):
            with self.subTest(size=size, lookahead=lookahead), self.assertRaises(ValueError):
                probe.run("local", 8000, shared_prefix_tokens=size, hash_lookahead_tokens=lookahead)
        with self.assertRaises(ValueError):
            probe.shared_prefix(None, None, list(range(67)), 64, hash_lookahead_tokens=3)

    def test_shared_prefix_outgrows_tokenized_archive(self):
        # Two 1536-token match units, one suffix token and eight outputs.
        for size, count in ((3072, 2999), (96, 17), (64, 65), (64, 110)):
            with self.subTest(size=size, count=count):
                original = list(range(count))
                reply = json.dumps(dict(tokens=original, max_model_len=size + 9))
                with patch.object(probe, "request", return_value=reply), \
                        patch.object(probe, "shared_prefix") as measure:
                    probe.run("local", 8000, shared_prefix_tokens=size)
                    tokens, requested = measure.call_args.args[2:]
                    self.assertEqual(requested, size)
                    self.assertGreaterEqual(len(tokens), size + 1)
                    self.assertEqual(tokens[:count], original)
                    self.assertEqual(tokens.count(0), 1)
                    self.assertTrue(set(tokens) <= set(original))

    def test_shared_prefix_rejects_insufficient_capacity_before_generation(self):
        for limit in (None, True, 72, "73"):
            reply = json.dumps(dict(tokens=list(range(18)), max_model_len=limit))
            with self.subTest(limit=limit), patch.object(probe, "request", return_value=reply), \
                    patch.object(probe, "shared_prefix") as measure:
                with self.assertRaisesRegex(ValueError, "max_model_len"):
                    probe.run("local", 8000, shared_prefix_tokens=64)
                measure.assert_not_called()

    def test_shared_prefix_preserves_legacy_reply_and_checks_input(self):
        archive = list(range(65))
        self.assertEqual(probe._shared_input(dict(tokens=archive), 64), archive)
        for bad in (None, {}, dict(tokens=[1]), dict(tokens=[True, 1]),
                    dict(tokens=archive, max_model_len=72)):
            with self.subTest(reply=bad), self.assertRaises(ValueError):
                probe._shared_input(bad, 64)

    def test_extension_compares_only_the_longer_prompt(self):
        def run(hits=(0, 64, 0, 128), sizes=(96, 151, 151, 151), mismatch=None, shift=None):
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
                echoed = list(range(sizes[i]))
                if i == shift:
                    echoed[0] += 1
                return dict(choices=[dict(finish_reason="length", token_ids=ids, prompt_token_ids=echoed)],
                            usage=dict(prompt_tokens=sizes[i]))

            result = probe.measure(lambda: tuple(counts), send, extend=lambda s: send(s, True))
            self.assertEqual(salts[0], salts[1])
            self.assertNotEqual(salts[0], salts[2])
            self.assertEqual(salts[0], salts[3])
            return result

        self.assertEqual(run(), dict(hits=[0, 64, 0, 128], prompt_tokens=96,
                                     cold_reference_sha256=probe._reference(list(range(151)), [1] * 8),
                                     extended_tokens=151, identical_token_ids=True, verdict="PASS"))
        with self.assertRaisesRegex(ValueError, "common input"):
            run(shift=0)
        with self.assertRaisesRegex(ValueError, "common input"):
            run(hits=(0, 97, 0, 128))
        with self.assertRaisesRegex(ValueError, "continuation"):
            run(shift=2)
        for hits in ((64, 64, 0, 128), (0, 0, 0, 128), (0, 64, 64, 128), (0, 64, 0, 0)):
            self.assertEqual(run(hits)["verdict"], "FAIL")
        for index, identical in enumerate(("isolated_replay", "warm_replay", "warm_isolated"), 1):
            result = run(mismatch=index)
            self.assertEqual(result["verdict"], "FAIL")
            expected = dict(warm_isolated=8, warm_replay=8, isolated_replay=8)
            expected[identical] = None
            self.assertEqual(result["first_mismatch_1based"], expected)
        for sizes in ((96, 96, 96, 96), (96, 150, 151, 151)):
            with self.assertRaisesRegex(ValueError, "continuation"):
                run(hits=(0, 64, 0, 64), sizes=sizes)

    def sweep(self, *, second_hit=256, shift_output=False, shift_input=False, replay_hits=384):
        counts = [0, 0]
        tokens = list(range(421))
        seen = []

        def generate(salt, prompt):
            i = len(seen)
            seen.append((salt, prompt))
            counts[0] += (0, 192, 0, replay_hits, 0, second_hit, 0, replay_hits)[i]
            counts[1] += len(prompt)
            actual = list(reversed(prompt)) if shift_input and i == 3 else prompt
            return dict(choices=[dict(prompt_token_ids=actual, finish_reason="length",
                                      token_ids=[int(shift_output and i >= 4)] * 8)],
                        usage=dict(prompt_tokens=len(prompt)))

        result = probe.sweep(lambda: tuple(counts), generate, tokens, 64)
        self.assertEqual([row[1] for row in seen], [tokens[:224], tokens, tokens, tokens,
                                                   tokens[:288], tokens, tokens, tokens])
        self.assertEqual(len({salt for salt, _ in seen}), 4)
        return result

    def test_adjacent_match_units_need_distinct_hits_and_a_stable_cold_reference(self):
        result = self.sweep()
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual([row["expected_warm_hits"] for row in result["boundaries"]], [192, 256])
        self.assertEqual(self.sweep(second_hit=192)["verdict"], "FAIL")
        self.assertEqual(self.sweep(replay_hits=383)["verdict"], "FAIL")
        self.assertEqual(self.sweep(replay_hits=192)["verdict"], "FAIL")
        drift = self.sweep(shift_output=True)
        self.assertTrue(all(row["verdict"] == "PASS" for row in drift["boundaries"]))
        self.assertFalse(drift["identical_cold_outputs"])
        self.assertIsNone(drift["cold_reference_sha256"])
        self.assertEqual(drift["verdict"], "FAIL")
        with self.assertRaisesRegex(ValueError, "exact prefix"):
            self.sweep(shift_input=True)
        for tokens, unit in (([0] * 300, 64), ([True] * 400, 64), ([1] * 400, True)):
            with self.assertRaises(ValueError):
                probe.sweep(None, None, tokens, unit)

    def suffixes(self, *, unit=16, change=None, wrong_hit=None, mismatch=None):
        # 103 tokens end seven tokens past the last 16-token boundary.
        calls, counts = [], [0, 0]

        def generate(salt, prompt):
            n, i = divmod(len(calls), 4)
            n += 1
            calls.append(salt)
            self.assertEqual(prompt, list(range(55 if i == 0 else 96 + n)))
            counts[0] += (0, 48, 0, 80 if n == wrong_hit else 96)[i]
            counts[1] += len(prompt)
            out = [int(n == change)] * 8
            if n == mismatch and i == 3:
                out[2] += 1
            return dict(choices=[dict(prompt_token_ids=prompt, token_ids=out, finish_reason="length")],
                        usage=dict(prompt_tokens=len(prompt)))

        receipt = probe.sweep_suffixes(lambda: tuple(counts), generate, list(range(103)),
                                       list(range(103, 112)), unit)
        self.assertEqual(len(calls), 4 * unit)
        self.assertEqual(len(set(calls)), 2 * unit)
        for i in range(0, len(calls), 4):
            self.assertEqual(calls[i], calls[i + 1])
            self.assertEqual(calls[i], calls[i + 3])
        return receipt

    def test_suffix_sweep_checks_actual_lengths_partial_hits_and_replay(self):
        self.assertEqual(probe.suffix_layout(4160, 64), (2080, 2048, 4096))
        self.assertEqual(probe.suffix_layout(4161, 64), (2080, 2048, 4160))
        good = self.suffixes()
        self.assertEqual(good["verdict"], "PASS")
        self.assertEqual(good["cold_reference_sha256"], probe._reference(list(range(103)), [0] * 8))
        rows = good["suffixes"]
        self.assertEqual([r["extended_tokens"] for r in rows], list(range(97, 113)))
        self.assertTrue(all(r["hits"] == [0, 48, 0, 96] for r in rows))
        bad = self.suffixes(mismatch=9, wrong_hit=16)
        self.assertEqual(bad["verdict"], "FAIL")
        self.assertEqual([r["suffix_tokens"] for r in bad["suffixes"] if r["verdict"] == "FAIL"],
                         [9, 16])
        self.assertEqual(bad["suffixes"][8]["first_mismatch_1based"]["isolated_replay"], 3)
        for length, extra, unit in ((103, 8, 16), (95, 20, 16), (103, 9, True), (103, 9, 9)):
            with self.subTest(length=length, extra=extra, unit=unit), self.assertRaises(ValueError):
                probe.sweep_suffixes(None, None, list(range(length)), [1] * extra, unit)

    def origins(self, *, change=(), bad_hit=None, bad_echo=None):
        calls, counts = [], [0, 0]

        def generate(salt, prompt):
            index = len(calls)
            n, step = divmod(index, 5)
            calls.append(salt)
            self.assertEqual(prompt, list(range(55 if step == 0 else 97 + n // 2)))
            counts[0] += 80 if index == bad_hit else (0, 48, 0, 96, 96)[step]
            counts[1] += len(prompt)
            output = [87542 if step == 0 else 92470] * 8
            if index in change:
                output[6] += 1
            echo = prompt[::-1] if index == bad_echo else prompt
            return dict(choices=[dict(prompt_token_ids=echo, token_ids=output, finish_reason="length")],
                        usage=dict(prompt_tokens=len(prompt)))

        result = probe.sweep_origins(lambda: tuple(counts), generate, list(range(103)),
                                     list(range(103, 112)), 16)
        self.assertEqual(len(calls), 160)
        self.assertEqual(len(set(calls)), 64)
        for i in range(0, len(calls), 5):
            a, b = calls[i], calls[i + 2]
            self.assertEqual(calls[i:i + 5], [a, a, b, a, b])
        return result

    def test_origins_disambiguate_repeated_builds_without_retaining_ids(self):
        good = self.origins()
        self.assertEqual(good["verdict"], "PASS")
        self.assertNotIn("92470,", json.dumps(good))
        self.assertEqual(good["origins"][6]["cold_reference_sha256"],
                         probe._reference(list(range(103)), [92470] * 8))
        # Both replays of the complete cold prefill differ consistently.
        bad = self.origins(change=(4, 9))
        self.assertEqual(bad["verdict"], "FAIL")
        self.assertEqual([row["suffix_tokens"] for row in bad["origins"] if row["verdict"] == "FAIL"], [1])
        row = bad["origins"][0]
        self.assertFalse(any(row["repeat_mismatch_1based"].values()))
        self.assertEqual(row["first_mismatch_1based"],
                         [dict(warm_vs_cold=None, replay_vs_warm=None, replay_vs_cold=7, replay_origins=7)] * 2)
        # Each trial agrees internally but the next pair of salts changes every answer.
        drift = self.origins(change=(6, 7, 8, 9))
        self.assertEqual(drift["verdict"], "FAIL")
        self.assertEqual(drift["origins"][0]["repeat_mismatch_1based"]["cold"], 7)
        self.assertEqual(self.origins(bad_hit=159)["verdict"], "FAIL")
        with self.assertRaisesRegex(ValueError, "exact prefix"):
            self.origins(bad_echo=9)
        with self.assertRaises(ValueError):
            probe.run("local", 8000, sweep_origins_unit=16, sweep_suffix_unit=16)

    def test_suffix_tokenization_preserves_full_reference_and_omits_second_bos(self):
        original, tail = list(range(103)), list(range(103, 112))
        replies = [json.dumps(dict(tokens=ids)) for ids in (original, tail)]
        with patch.object(probe, "request", side_effect=replies) as request, \
                patch.object(probe, "sweep_suffixes") as sweep:
            probe.run("local", 8000, sweep_suffix_unit=16)
            self.assertEqual(sweep.call_args.args[2:], (original, tail, 16))
            first, second = request.call_args_list
            self.assertEqual(first.args[0], "http://127.0.0.1:8000/tokenize")
            self.assertEqual(first.args[1]["model"], "local")
            self.assertNotIn("add_special_tokens", first.args[1])
            self.assertIs(second.args[1]["add_special_tokens"], False)
        with self.assertRaises(ValueError):
            probe.run("local", 8000, sweep_match_unit=16, sweep_suffix_unit=16)
        with patch.object(probe, "request", side_effect=replies), patch.object(probe, "sweep_origins") as check:
            probe.run("local", 8000, sweep_origins_unit=16)
            self.assertEqual(check.call_args.args[2:], (original, tail, 16))

    def test_paired_suffix_gate_cannot_hide_a_single_different_cold_output(self):
        def arm(data):
            return dict(gates={"prefix-suffixes": "PASS"}, prefix_suffixes=data)

        good = self.suffixes()
        self.assertEqual(suite._paired_gates(arm(good), arm(good))["prefix-suffixes"], "PASS")
        rows = good["suffixes"]
        for bad in (self.suffixes(change=16), self.suffixes(mismatch=9),
                    dict(good, suffixes=rows[:-1]), dict(good, suffixes=rows[:-1] + rows[:1]),
                    dict(good, suffixes=rows[:-1] + [dict(rows[-1], hits=[0, 48, 0, 80])]),
                    dict(good, suffixes=rows[:-1] + [dict(rows[-1], extended_tokens=111)]),
                    dict(good, cold_reference_sha256="0" * 64)):
            self.assertEqual(suite._paired_gates(arm(good), arm(bad))["prefix-suffixes"], "FAIL")
        self.assertEqual(suite._paired_gates(arm(good), dict(gates={}))["prefix-suffixes"], "FAIL")
        legacy = dict(gates={"prefix-boundaries": "PASS"}, prefix_boundaries=self.sweep())
        self.assertEqual(suite._paired_gates(legacy, legacy)["prefix-suffixes"], "FAIL")

    def test_paired_prefix_reports_recheck_rows_even_with_two_pass_labels(self):
        def check(gate, report, expected="FAIL"):
            arm = {"gates": {gate: "PASS"}, gate.replace("-", "_"): report}
            self.assertEqual(suite._paired_gates(arm, arm)[gate], expected)

        cache = self.measure()
        check("prefix-extension", cache)
        check("prefix-cache", dict(cache, hits=[False, 64, 0]))
        check("prefix-cache", dict(cache, hits=[0, 97, 0]))
        check("prefix-cache", dict(cache, identical_token_ids=False))
        sweep = self.sweep()
        first, second = sweep["boundaries"]
        check("prefix-extension", first, "PASS")
        check("prefix-extension", dict(first, hits=[0, 192, 0, 422]))
        check("prefix-extension", dict(first, hits=[0, 233, 0, 384]))
        check("prefix-extension", dict(first, first_mismatch_1based={"warm_isolated": 3}))
        check("prefix-cache", first)
        for edit in (dict(hits=[0, 192, 0, 384]), dict(hits=[0, 256, 0, 383]),
                     dict(hits=[1, 256, 0, 384]), dict(hits=[]), dict(expected_warm_hits=192),
                     dict(extended_tokens=420), dict(prompt_tokens=287), dict(identical_token_ids=False),
                     dict(first_mismatch_1based={"warm_replay": 3})):
            with self.subTest(edit=edit):
                check("prefix-boundaries", dict(sweep, boundaries=[first, dict(second, **edit)]))
        check("prefix-boundaries", dict(sweep, boundaries=[first, first]))
        suffixes = self.suffixes()
        rows = suffixes["suffixes"]
        for edit in (dict(hits=[False, 48, 0, 96]), dict(hits=[0, 48.0, 0, 96]),
                     dict(extended_tokens=97.0), dict(prompt_tokens=55.0)):
            check("prefix-suffixes", dict(suffixes, suffixes=[dict(rows[0], **edit), *rows[1:]]))

    def test_qwen_gate_is_present_on_both_runs(self):
        cases = suite.load_models(suite.DEFAULT_MANIFEST.with_name("vllm_qwen_mtp_v036.json"))
        self.assertTrue(all(case["verify_prefix_cache"] for case in cases))
        self.assertTrue(any(case.get("enable_mamba_shared_prefix_checkpoint") for case in cases))
        for gate in ("prefix-cache", "prefix-extension", "prefix-boundaries"):
            key = gate.replace("-", "_")
            report = {"prefix-cache": self.measure(), "prefix-extension": self.sweep()["boundaries"][0],
                      "prefix-boundaries": self.sweep()}[gate]
            ok = {"gates": {gate: "PASS"}, key: report}
            self.assertEqual(suite._paired_gates(ok, ok)[gate], "PASS")
            self.assertEqual(suite._paired_gates(ok, dict(gates={}))[gate], "FAIL")
            for bad in (None, {}, dict(report, cold_reference_sha256=""),
                        dict(report, cold_reference_sha256="1" * 64), dict(report, verdict="FAIL")):
                self.assertEqual(suite._paired_gates(ok, {**ok, key: bad})[gate], "FAIL")
            if gate == "prefix-boundaries":
                other = {**ok, key: dict(report, match_unit=128)}
                self.assertEqual(suite._paired_gates(ok, other)[gate], "FAIL")

    def test_matching_per_server_verdicts_cannot_hide_a_changed_long_prompt_or_output(self):
        def arm(**kwargs):
            return dict(gates={"prefix-cache": "PASS"}, prefix_cache=self.measure(**kwargs))

        for other in (arm(output=2), arm(prompt=list(reversed(range(96))))):
            self.assertEqual(other["prefix_cache"]["verdict"], "PASS")
            self.assertEqual(suite._paired_gates(arm(), other)["prefix-cache"], "FAIL")
        self.assertEqual(suite._paired_gates(arm(), arm(hits=(0, 32, 0)))["prefix-cache"], "PASS")


class LongSuffixTests(unittest.TestCase):
    @staticmethod
    def startup(*, attention="TRITON_MLA", **overrides):
        opts = dict(model="test", served_model_name=["r1"], tensor_parallel_size=2, enable_expert_parallel=True,
                    decode_context_parallel_size=2, cudagraph_metrics=True, moe_backend="aiter",
                    speculative_config=dict(method="mtp", num_speculative_tokens=3))
        opts.update(overrides)
        return (f"[startup.py:96] non-default args: {opts!r}\n"
                "(MainProcess pid=11) INFO 12-27 12:00:00 [frontend_selection.py:266] "
                "Frontend selection: frontend=python mode=forced\n"
                "(EngineCore pid=12) INFO 12-27 12:00:01 [core.py:163] Initializing a V1 LLM engine "
                "(v0.36.0+dtk) with config: model='test', speculative_config=SpeculativeConfig(method='mtp', "
                "model='test', num_spec_tokens=3), dtype=torch.bfloat16, max_seq_len=16384, tensor_parallel_size=2, "
                "pipeline_parallel_size=1, data_parallel_size=1, decode_context_parallel_size=2, "
                "dcp_comm_backend=ag_rs, kv_cache_dtype=auto, "
                "enforce_eager=False, served_model_name=r1, enable_prefix_caching=True, enable_chunked_prefill=True, "
                "compilation_config={'prefill_cudagraph_capture_token_sizes': [8, 216, 224, 352]}, "
                "kernel_config=KernelConfig(moe_backend='aiter')\n"
                "(Worker pid=13) INFO 12-27 12:00:01 [parallel_state.py:2511] rank 0 in world size 2 is assigned "
                "as DP rank 0, PP rank 0, PCP rank 0, TP rank 0, ETP rank 0, EP rank 0, EPLB rank N/A\n"
                f"(Worker_TP0_DCP0_EP0 pid=13) INFO attention | 61 | {attention} | "
                "model.layers.[0-60].self_attn.mla_attn\n"
                f"(Worker_TP0_DCP0_EP0 pid=13) INFO attention | 1 | {attention} | "
                "model.layers.[61].mtp_block.self_attn.mla_attn\n"
                "(Worker_TP1_DCP1_EP1 pid=14) INFO model loaded\n"
                "Graph capturing finished in 2 secs\nINFO:     Started server process [11]\n")

    def replay(self, fault="", *, tp=2, backend=None, full=2, steps=2, accepted=None, startup=None,
               extra_drafts=None):
        log = Mock()
        raw = self.startup(**(startup or {})).replace("DCP1_EP1", "DCP0_EP1" if fault == "worker" else "DCP1_EP1")
        log.read_bytes.side_effect = lambda: raw.encode()
        n = hits = queries = snapshots = 0
        salts = []

        def request(url, data=None):
            nonlocal snapshots
            if url.endswith("/tokenize"):
                return json.dumps({"tokens": list(data["prompt"].encode())})
            self.assertTrue(url.endswith("/metrics"))
            snapshots += 1
            # A foreign final scrape can preserve all prefix and request totals.
            drafts = steps * n + int(fault == "final" and snapshots == 10)
            if extra_drafts and n >= extra_drafts[0]:
                drafts += extra_drafts[1]
            positions = [drafts] * 3 if accepted is None else [count * n for count in accepted]
            if fault == "positions" and n == 3:
                # A bad cold replay followed by a compensating one. Totals are unchanged.
                positions[0] -= 1
                positions[2] += 1
            counters = dict(prefix_cache_hits_total=hits, prefix_cache_queries_total=queries,
                            request_generation_tokens_count=n, request_generation_tokens_sum=8 * n,
                            request_prefill_kv_computed_tokens_count=n,
                            request_prefill_kv_computed_tokens_sum=queries - hits + (fault == "computed" and n > 1),
                            external_prefix_cache_hits_total=0, num_preemptions_total=0,
                            num_requests_running=0, num_requests_waiting=0,
                            spec_decode_num_drafts_total=drafts, spec_decode_num_draft_tokens_total=3 * drafts,
                            spec_decode_num_accepted_tokens_total=sum(positions),
                            spec_decode_num_verified_tokens_total=3 * drafts)
            tags = 'engine="0",model_name="r1"'
            lines = ['vllm:cache_config_info{block_size="64",engine="0",enable_prefix_caching="True"} 1',
                     f'vllm:prompt_tokens_cached_by_source_total{{{tags},source="device"}} {hits}']
            lines += [f"vllm:{key}{{{tags}}} {value}" for key, value in counters.items()]
            lines += [f'vllm:spec_decode_num_{kind}_tokens_per_pos_total{{{tags},position="{pos}"}} {value}'
                      for kind, counts in (("accepted", positions), ("verified", [drafts] * 3))
                      for pos, value in enumerate(counts)]
            return "\n".join(lines)

        def generate(req, timeout):
            nonlocal n, hits, queries, raw
            body = json.loads(req.data)
            self.assertIs(body["add_special_tokens"], False)
            salts.append(body["cache_salt"])
            prompt = body["prompt"]
            hits += [0, 512, 0, 640, 0, 512, 0, 768][n]
            queries += len(prompt)
            raw += 'INFO:     127.0.0.1:50101 - "POST /v1/completions HTTP/1.1" 200 OK\n'
            if n in (1, 5):
                rows = ["- Mode: FULL_AND_PIECEWISE", "**CUDAGraph Stats:**",
                        "| 209 | 216 | 7 | PIECEWISE | 1 |" if n == 1 else "| 343 | 352 | 9 | PIECEWISE | 1 |",
                        f"| 4 | 4 | 0 | FULL | {full} |"]
                if n == 1 and fault == "none":
                    rows[2:] = ["| 209 | 209 | 0 | NONE | 1 |", "| 1 | 1 | 0 | PIECEWISE | 1 |", rows[-1]]
                if n == 1 and fault == "padding":
                    rows[2] = "| 209 | 224 | 15 | PIECEWISE | 1 |"
                if n == 5 and fault == "decode":
                    rows[-1] = "| 1 | 1 | 0 | FULL | 2 |"
                pid = 15 if fault == "pid" else 11
                raw += "".join(f"(APIServer pid={pid}) INFO 12-27 12:00:10 [cuda_graph.py:122] {r}\n" for r in rows)
            n += 1
            reply = dict(model="r1", usage=dict(prompt_tokens=len(prompt)),
                         choices=[dict(token_ids=[1] * 8, prompt_token_ids=prompt, finish_reason="length")])
            return io.BytesIO(json.dumps(reply).encode())

        with patch.object(probe, "request", request), patch.object(probe.urllib.request, "urlopen", generate), \
                patch.object(suite.time, "sleep"):
            result = probe.run("r1", 8000, dcp_long_suffix=log, tp=tp, expected_moe_backend=backend)
        self.assertEqual(len(set(salts)), 4)
        self.assertNotIn(salts[0], json.dumps(result))
        return result, raw.encode()

    def test_long_suffix_binds_both_warm_graph_windows(self):
        result, raw = self.replay(backend="aiter")
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(result["traffic"]["requests"], 8)
        for row, replay in zip(result["rounds"], (640, 768), strict=True):
            self.assertEqual(row["prefix"]["hits"], [0, 512, 0, replay])
            for index, req in enumerate(row["requests"]):
                self.assertEqual(req["mtp"]["accepted_by_position"], [2, 2, 2])
                self.assertEqual("graph_window" in req, index == 1)
            window = row["requests"][1]["graph_window"]
            self.assertEqual(suite.recheck_probe_window(raw, window), window)
        for fault in ("none", "padding", "decode", "computed"):
            with self.subTest(fault=fault):
                self.assertEqual(self.replay(fault)[0]["verdict"], "FAIL")

    def test_long_suffix_dense_mla_matches_target_and_draft(self):
        for attention in ("FLASHMLA", "TRITON_MLA"):
            with self.subTest(attention=attention):
                result, _ = self.replay(startup=dict(attention=attention, attention_backend=attention))
                self.assertEqual(result["verdict"], "PASS")
                self.assertEqual(result["launch"]["attention"], attention)
        raw = self.startup(attention="FLASHMLA", attention_backend="FLASHMLA")
        auto = self.startup(attention="FLASHMLA")
        self.assertEqual(probe._dcp_launch(auto, "r1", 8000, 2, "aiter")["attention"], "FLASHMLA")
        for wrong in (
            auto.replace(" 1 | FLASHMLA", " 1 | TRITON_MLA"),
            self.startup(kv_cache_dtype="fp8_e5m2"),
            raw.replace("kv_cache_dtype=auto", "kv_cache_dtype=fp8_e4m3"),
            raw.replace("61 | FLASHMLA", "61 | TRITON_MLA"),
            raw.replace(" 1 | FLASHMLA", " 1 | TRITON_MLA"),
            raw.replace("FLASHMLA", "FLASHMLA_SPARSE"),
            raw.replace("FLASHMLA", "FLASH_MLA"),
            raw.replace("61 | FLASHMLA", "61 | FLASHMLA [kv_cache=fp8_e5m2]"),
            raw.replace("model.layers.[0-60]", "model.layers.[0-60].mtp_block"),
            raw.replace("mtp_block.", ""),
            raw.replace("pid=13) INFO attention | 1", "pid=14) INFO attention | 1"),
            raw.replace("'attention_backend': 'FLASHMLA'", "'attention_backend': 'TRITON_MLA'"),
        ):
            with self.subTest(raw=wrong), self.assertRaises(ValueError):
                probe._dcp_launch(wrong, "r1", 8000, 2, "aiter")

    def test_long_suffix_normalizes_only_the_cli_attention_backend(self):
        for actual in ("FLASHMLA", "TRITON_MLA"):
            for requested in ("auto", "AuTo", actual.lower(), actual.title()):
                with self.subTest(requested=requested, actual=actual):
                    log = self.startup(attention=actual, attention_backend=requested)
                    launch = probe._dcp_launch(log, "r1", 8000, 2, "aiter")
                    self.assertEqual(launch["attention"], actual)

        auto = self.startup(attention="FLASHMLA", attention_backend="auto")
        for wrong in (
            self.startup(attention="FLASHMLA", attention_backend="flash_mla"),
            self.startup(attention="FLASHMLA", attention_backend="triton_mla"),
            self.startup(attention="flashmla", attention_backend="flashmla"),
            self.startup(attention="FLASHMLA_SPARSE", attention_backend="auto"),
            auto.replace(" 1 | FLASHMLA", " 1 | TRITON_MLA"),
        ):
            with self.subTest(log=wrong), self.assertRaises(ValueError):
                probe._dcp_launch(wrong, "r1", 8000, 2, "aiter")

    def test_long_suffix_checks_mtp_and_nested_attention_overrides(self):
        def launch(draft=None, **options):
            spec = dict(method="mtp", num_speculative_tokens=3)
            spec.update(draft or {})
            log = self.startup(attention="FLASHMLA", speculative_config=spec, **options)
            return probe._dcp_launch(log, "r1", 8000, 2, "aiter")["attention"]

        for backend, kv in ((None, None), ("AuTo", "auto"), ("flashmla", "bfloat16")):
            with self.subTest(backend=backend, kv=kv):
                draft = {"attention-backend": backend, "kv-cache-dtype": kv}
                self.assertEqual(launch(draft, attention_config={"backend": "FlashMLA"}), "FLASHMLA")
        # Core applies the group-specific setting after target and draft overrides.
        self.assertEqual(launch({"attention_backend": "TRITON_MLA"}, attention_config={
            "backend": "TRITON_MLA", "backend_per_kind": {"mla_attention": "flashmla"},
        }), "FLASHMLA")

        for wrong in (
            dict(draft={"attention_backend": "triton_mla"}),
            dict(draft={"attention-backend": "TRITON_MLA"}),
            dict(draft={"kv_cache_dtype": "fp8_e5m2"}),
            dict(draft={"kv-cache-dtype": "fp8_ds_mla"}),
            dict(attention_config={"backend": "TRITON_MLA"}),
            dict(attention_backend="auto", attention_config={"backend": "FLASHMLA"}),
            dict(attention_config={"backend_per_kind": {"mla_attention": "TRITON_MLA"}}),
            dict(attention_config={"backend_per_kind": {"mla_attention": "auto"}}),
            dict(attention_config={"backend_per_kind": []}),
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                launch(**wrong)

    def test_core_attention_config_repr(self):
        flash = "<AttentionBackendEnum.FLASHMLA: 'vllm.v1.attention.backends.mla.flashmla.FlashMLABackend'>"
        triton = "<AttentionBackendEnum.TRITON_MLA: 'vllm.v1.attention.backends.mla.triton_mla.TritonMLABackend'>"
        # Full repr emitted by vLLM 0.36.0, including ordinary literal defaults.
        config = (
            f"AttentionConfig(backend={flash}, minimax_m3_msa_decode_backend='cutlass', backend_per_kind={{}}, "
            "flash_attn_version=None, flash_attn_max_num_splits_for_cuda_graph=32, tokenspeed_mla_min_split_kv=1, "
            "tq_max_kv_splits_for_cuda_graph=32, use_trtllm_attention=None, disable_flashinfer_q_quantization=False, "
            "mla_prefill_backend=None, use_prefill_query_quantization=False, flashinfer_paged_backend='trtllm-gen', "
            "trtllm_ragged_backend='trtllm-gen', indexer_kv_dtype='auto', indexer_decode_cp=False, "
            "indexer_sparse_logits=None, indexer_logits_dtype='auto', sparse_mla_shard_q=True, "
            "sparse_mla_shard_q_mode='default', sparse_mla_shard_q_min_tokens=1024, minimax_m3_indexer_cp=False, "
            "hisparse_config=None, use_non_causal=False, sparse_mla_force_mqa=False, "
            "sparse_mla_prefill_workspace_factor=None, flex_attn_block_m=None, flex_attn_block_n=None, "
            "flex_attn_q_block_size=None, flex_attn_kv_block_size=None)"
        )

        def startup(value, **kwargs):
            return self.startup(attention="FLASHMLA", attention_config=None, **kwargs).replace(
                "'attention_config': None", "'attention_config': " + value)

        for value in (
            config,
            config.replace(flash, "None").replace("{}", f"{{'mla_attention': {flash}}}"),
            f"AttentionConfig(backend={triton}, backend_per_kind={{'mla_attention': {flash}}})",
        ):
            with self.subTest(value=value):
                log = startup(value)
                self.assertEqual(probe._dcp_launch(log, "r1", 8000, 2, "aiter")["attention"], "FLASHMLA")
                self.assertEqual(profile._startup(log, fields={"model"}), {"model": "test"})
        log = startup(config, note="示例 " + flash)
        self.assertEqual(profile._startup(log)["note"], "示例 " + flash)
        self.assertEqual(profile._startup(log)["attention_config"]["backend"], "FLASHMLA")
        log = self.startup(attention_config=None).replace(
            "'attention_config': None", "'attention_config': " + config.replace(
                flash, "None").replace("{}", f"{{'mla_attention': {triton}}}"))
        self.assertEqual(probe._dcp_launch(log, "r1", 8000, 2, "aiter")["attention"], "TRITON_MLA")
        for log in (
            startup(f"AttentionConfig(backend={triton})"),
            startup(f"AttentionConfig(backend_per_kind={{'mla_attention': {triton}}})"),
            startup(f"AttentionConfig(backend={flash})", attention_backend="FLASHMLA"),
            startup(f"AttentionConfig(backend={flash})").replace(" 1 | FLASHMLA", " 1 | TRITON_MLA"),
        ):
            with self.subTest(log=log), self.assertRaises(ValueError):
                probe._dcp_launch(log, "r1", 8000, 2, "aiter")

        for value in (
            f"AttentionConfig({flash})", "AttentionConfig(**{})", "OtherConfig(backend=None)",
            "AttentionConfig(unknown=True)", "AttentionConfig(backend=lookup())",
            "AttentionConfig(backend=None, sparse_mla_shard_q=lookup())",
            f"AttentionConfig(backend={triton}, backend={flash})",
            f"AttentionConfig(backend_per_kind={{'mla_attention': {triton}, 'mla_attention': {flash}}})",
            f"AttentionConfig(backend={flash.replace('FLASHMLA', 'UNKNOWN')})",
            f"AttentionConfig(backend={flash.replace('FlashMLABackend', 'FakeBackend')})",
            f"AttentionConfig(backend={flash}), 'unrelated': {triton}",
            f"AttentionConfig(backend={flash}), 'unrelated': AttentionConfig(backend=None)",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                profile._startup(startup(value))

    def test_long_suffix_decode_budget(self):
        # The prefill yields one token. The last verification can be trimmed,
        # and a pending async dispatch need not yield a completed draft.
        for opts in (dict(full=3), dict(full=4, startup={"async_scheduling_depth": 3}),
                     dict(full=4, steps=3, accepted=[3, 1, 1]), dict(full=4, steps=3, accepted=[3, 2, 0]),
                     dict(full=7, steps=7, accepted=[1, 1, 1]),
                     dict(full=2, steps=2, accepted=[2, 2, 1], startup={"async_scheduling": False})):
            with self.subTest(opts=opts):
                self.assertEqual(self.replay(**opts)[0]["verdict"], "PASS")
        for opts in (dict(full=900), dict(full=99, steps=99), dict(full=1, steps=1),
                     dict(full=4), dict(full=3, startup={"async_scheduling": False}),
                     dict(full=8, steps=7, accepted=[1, 0, 0]),
                     dict(full=3, steps=3), dict(full=6, steps=6, accepted=[3, 0, 0])):
            with self.subTest(opts=opts):
                self.assertEqual(self.replay(**opts)[0]["verdict"], "FAIL")

    def test_long_suffix_checks_mtp_outside_both_graph_windows(self):
        # Each round has a primer, warm append, new salt and original-salt replay.
        for request, extra in [(1, 97), *((n, 1) for n in (1, 3, 4, 5, 7, 8))]:
            with self.subTest(request=request, extra=extra):
                result, _ = self.replay(extra_drafts=(request, extra))
                self.assertEqual(result["traffic"]["output_tokens"], 64)
                self.assertEqual(result["mtp"]["accepted_tokens"], 48 + 3 * extra)
                self.assertEqual(result["verdict"], "FAIL")
                rows = [r for row in result["rounds"] for r in row["requests"]]
                self.assertEqual([i for i, r in enumerate(rows, 1) if r["verdict"] == "FAIL"], [request])
        with self.assertRaisesRegex(ValueError, "inconsistent draft counters"):
            self.replay("positions")

    def test_long_suffix_attention_requires_the_dcp_worker_identity(self):
        worker = "Worker_TP0_DCP0_EP0 pid=13"
        raw = self.startup() + f"({worker}) INFO model loaded\n"
        second = raw.replace(f"({worker}) INFO attention", "(Worker_TP1_DCP1_EP1 pid=14) INFO attention")
        self.assertEqual(probe._dcp_launch(second, "r1", 8000, 2, "aiter")["attention"], "TRITON_MLA")
        for foreign in ("Worker pid=19", "Worker pid=13", "EngineCore pid=12"):
            with self.subTest(foreign=foreign), self.assertRaises(ValueError):
                probe._dcp_launch(raw.replace(f"({worker}) INFO attention", f"({foreign}) INFO attention"),
                                  "r1", 8000, 2, "aiter")

    def test_long_suffix_rejects_unrelated_evidence_and_mixed_modes(self):
        for opts in (dict(fault="pid"), dict(fault="worker"), dict(fault="final"), dict(tp=8), dict(backend="triton"),
                     dict(startup={"async_scheduling_depth": 1})):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.replay(**opts)
        for opts in (dict(tp=2), dict(expected_moe_backend="aiter"), dict(dcp_long_suffix=Mock(), rank=1),
                     dict(dcp_long_suffix=Mock(), sweep_match_unit=64)):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                probe.run("r1", 8000, **opts)
