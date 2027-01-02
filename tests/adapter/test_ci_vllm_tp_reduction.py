# SPDX-License-Identifier: Apache-2.0
"""TP reduction contracts without importing torch, vLLM or a device runtime."""
import contextlib
import io
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import vllm_tp_reduction as probe


def evidence(fixed=False):
    # Eight random rounds and one exact control at hidden size 2560.
    counts = dict(exact_sum=107520, random_sum=860160, sentinels=90,
                  eager_vs_graph_five=115200, eager_vs_graph_zero=184320,
                  eager_vs_graph_changed=184320, eager_5_vs_8=115200, graph_5_vs_8=115200,
                  eager_tail_change=115200, graph_tail_change=115200)
    return [
        dict(rank=i, calls=35, replays={"5": 9, "8": 18}, output_sha256="a" * 64,
             backend="all_reduce_batch_invariant" if fixed else "PYNCCL",
             checks={k: dict(elements=v, unequal=0, max_abs=0.0) for k, v in counts.items()})
        for i in range(4)
    ]


class TpReductionTests(unittest.TestCase):
    def test_prefill_suffix_invariance_requires_all_ranks_and_both_lengths(self):
        # Two random cycles plus the exact control, width=16, 13 cold rows,
        # 5 live rows at the end vs 5 at the start of an 8-row padded hit.
        ranks = []
        counts = dict(exact_sum=928, random_sum=1856, sentinels=30,
                      eager_vs_graph_cold=624, eager_vs_graph_zero=384,
                      eager_vs_graph_changed=384, eager_cold_vs_hit=240,
                      graph_cold_vs_hit=240, eager_tail_change=240, graph_tail_change=240)
        for i in range(8):
            ranks.append(dict(
                rank=i, calls=17, replays={"13": 3, "8": 6},
                backend="PYNCCL", output_sha256="a" * 64,
                checks={k: dict(elements=v, unequal=0) for k, v in counts.items()},
            ))

        def summary():
            return probe.summarize(ranks, 2, False, 16, world=8, prefill=(13, 8, 5))

        self.assertTrue(summary()["passed"])
        with patch.dict(ranks[0], rank=False):
            with self.assertRaises(ValueError):
                summary()
        with patch.dict(ranks[7]["checks"]["graph_cold_vs_hit"], unequal=1):
            self.assertFalse(summary()["shape_invariant"])
            self.assertFalse(summary()["passed"])
        with patch.dict(ranks[7]["checks"]["eager_cold_vs_hit"], elements=239):
            with self.assertRaises(ValueError):
                summary()
        with patch.dict(ranks[7], replays={"5": 3, "8": 6}):
            with self.assertRaises(ValueError):
                summary()
        ranks.pop()
        with self.assertRaises(ValueError):
            summary()

    def test_reject_invalid_prefill_layout_before_device_setup(self):
        with patch.dict(os.environ, {"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8"}):
            for shape in (["8", "8", "4"], ["16", "8", "8"], ["16", "8", "0"],
                          ["16", "8", "9"], ["7", "8", "4"]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    probe.main(["--hidden-size", "64", "--prefill-rows", *shape])

    def test_boundary_veto_requires_both_adapter_and_core_evidence(self):
        state = SimpleNamespace(installed=True, selected=False)
        probe._require_veto(state, True)
        for field, value in (("installed", False), ("selected", True), ("selected", None)):
            with patch.object(state, field, value), self.assertRaisesRegex(RuntimeError, "veto"):
                probe._require_veto(state, True)
        with self.assertRaisesRegex(RuntimeError, "veto"):
            probe._require_veto(state, False)

    def test_boundary_observes_real_fallback_and_refuses_a_second_backend(self):
        aiter = SimpleNamespace(custom_all_reduce=lambda x: x)
        pynccl = SimpleNamespace(all_reduce=lambda x: x)
        tp = SimpleNamespace(device_communicator=SimpleNamespace(
            aiter_ar_comm=aiter, pynccl_comm=pynccl,
        ))
        with probe._trace(tp, pynccl, "all_reduce", aiter=False, forbid_aiter=True) as (reduce, counts):
            tp.all_reduce = lambda x: pynccl.all_reduce(x)
            self.assertEqual(reduce(7), 7)
            self.assertEqual(counts, {"calls": 1, "aiter_calls": 0})
            tp.all_reduce = lambda x: x
            with self.assertRaisesRegex(RuntimeError, "dispatch"):
                reduce(7)
            tp.all_reduce = lambda x: pynccl.all_reduce(aiter.custom_all_reduce(x))
            with self.assertRaisesRegex(RuntimeError, "AITER"):
                reduce(7)
        self.assertEqual(aiter.custom_all_reduce(7), 7)
        pynccl.all_reduce = lambda x: None
        tp.all_reduce = lambda x: pynccl.all_reduce(x) or x
        with probe._trace(tp, pynccl, "all_reduce", aiter=False, forbid_aiter=True) as (reduce, _):
            with self.assertRaisesRegex(RuntimeError, "dispatch"):
                reduce(7)

    def test_boundary_checks_every_rank_size_route_and_result(self):
        limit = 8 * 1024**2
        for backend in ("aiter", "default", "veto"):
            def row(size):
                use_aiter = backend == "aiter" and size <= limit
                return dict(bytes=size, aiter_calls=5 if use_aiter else 0,
                            pynccl_calls=0 if use_aiter else 5, replays=3,
                            elements=4 * (size // 2), unequal=0)

            ranks = [dict(rank=i, rows=[row(limit + offset) for offset in (-16, 0, 16)])
                     for i in range(2)]

            def summary():
                return probe.summarize_boundary(ranks, 2, 3, limit, backend)

            self.assertTrue(summary()["passed"])
            with patch.dict(ranks[1], rank=0), self.assertRaises(ValueError):
                summary()
            with patch.dict(ranks[1], rows=ranks[1]["rows"][:-1]), self.assertRaises(ValueError):
                summary()
            for change in (dict(bytes=limit), dict(pynccl_calls=0), dict(aiter_calls=1),
                           dict(replays=2), dict(elements=1), dict(unequal=False)):
                with self.subTest(backend=backend, change=change), patch.dict(ranks[1]["rows"][2], change):
                    with self.assertRaises(ValueError):
                        summary()
            with patch.dict(ranks[0]["rows"][0], unequal=1):
                self.assertFalse(summary()["passed"])
            wrong = "default" if backend == "aiter" else "aiter"
            with self.assertRaises(ValueError):
                probe.summarize_boundary(ranks, 2, 3, limit, wrong)

    def test_aiter_requires_selected_available_adapter_and_core_admission(self):
        state = SimpleNamespace(installed=True, available=True, selected=True)
        probe._require_aiter(state, False)
        for field in ("installed", "available", "selected"):
            for value in (False, None):
                with self.subTest(field=field, value=value), patch.object(state, field, value):
                    with self.assertRaisesRegex(RuntimeError, "AITER"):
                        probe._require_aiter(state, False)
        with self.assertRaisesRegex(RuntimeError, "Core"):
            probe._require_aiter(state, True)

    def test_aiter_traces_real_dispatch_and_blocks_fallback(self):
        # Exercise the observer without importing any device libraries.
        owner = SimpleNamespace(custom_all_reduce=lambda x: x)
        pynccl = SimpleNamespace(all_reduce=lambda x: x)
        comm = SimpleNamespace(aiter_ar_comm=owner, pynccl_comm=pynccl)
        tp = SimpleNamespace(device_communicator=comm)
        tp.all_reduce = lambda x: owner.custom_all_reduce(x)
        with probe._trace(tp, owner, "custom_all_reduce", aiter=True) as (reduce, evidence):
            self.assertEqual(reduce(3), 3)
            self.assertEqual(evidence, {"calls": 1, "pynccl_calls": 0})
            tp.all_reduce = lambda x: x
            with self.assertRaisesRegex(RuntimeError, "dispatch"):
                reduce(3)
            tp.all_reduce = lambda x: pynccl.all_reduce(owner.custom_all_reduce(x))
            with self.assertRaisesRegex(RuntimeError, "PyNCCL"):
                reduce(3)
            self.assertEqual(evidence["pynccl_calls"], 1)
        self.assertEqual(pynccl.all_reduce(3), 3)

    def test_aiter_requires_all_ranks_and_shape_invariance(self):
        ranks = evidence()
        for rank in ranks:
            rank.update(backend="AITER_CUSTOM", pynccl_calls=0)
        result = probe.summarize(ranks, 8, False, 2560, aiter=True)
        self.assertTrue(result["passed"])
        self.assertEqual(result["backend"], "AITER_CUSTOM")
        with self.assertRaisesRegex(ValueError, "VLLM_BATCH_INVARIANT"):
            probe.summarize(ranks, 8, True, 2560, aiter=True)
        for change in (dict(backend="PYNCCL"), dict(calls=0), dict(pynccl_calls=1),
                       dict(pynccl_calls=None), dict(replays={"5": 9, "8": 17})):
            with self.subTest(change=change), patch.dict(ranks[-1], change):
                with self.assertRaises(ValueError):
                    probe.summarize(ranks, 8, False, 2560, aiter=True)
        ranks[0]["checks"]["eager_5_vs_8"].update(unequal=1, max_abs=0.0625)
        result = probe.summarize(ranks, 8, False, 2560, aiter=True)
        self.assertTrue(result["numerics_ok"])
        self.assertFalse(result["shape_invariant"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["ranks"][0]["checks"]["eager_5_vs_8"]["max_abs"], 0.0625)

    def test_signed_sum_error_budget(self):
        # 1 + 2^-8 rounds to 1 in BF16. Adding -1 first can preserve 2^-8.
        epsilon = 2 ** -8
        self.assertTrue(probe.within_roundoff(0, epsilon, 2 + epsilon))
        self.assertTrue(probe.within_roundoff(epsilon, epsilon, 2 + epsilon))
        self.assertFalse(probe.within_roundoff(0.0625, epsilon, 2 + epsilon))
        self.assertFalse(probe.within_roundoff(epsilon, 0, 0))
        self.assertFalse(probe.within_roundoff(float("nan"), 1, 1))

    def test_only_default_shape_difference_is_diagnostic(self):
        for fixed in (True, False):
            ranks = evidence(fixed)
            self.assertTrue(probe.summarize(ranks, 8, fixed, 2560)["passed"])
            for rank in ranks:
                for name in ("eager_5_vs_8", "graph_5_vs_8"):
                    rank["checks"][name].update(unequal=1, max_abs=0.0625)
            result = probe.summarize(ranks, 8, fixed, 2560)
            self.assertTrue(result["numerics_ok"])
            self.assertFalse(result["shape_invariant"])
            self.assertEqual(result["passed"], not fixed)

    def test_same_wrong_results_on_every_rank_fail(self):
        for name in ("random_sum", "exact_sum", "sentinels", "eager_vs_graph_changed",
                     "eager_tail_change", "graph_tail_change"):
            with self.subTest(name=name):
                ranks = evidence()
                for rank in ranks:
                    rank["checks"][name]["unequal"] = 1
                result = probe.summarize(ranks, 8, False, 2560)
                self.assertTrue(result["rank_consistent"])
                self.assertFalse(result["passed"])

    def test_matching_counts_do_not_prove_rank_agreement(self):
        ranks = evidence()
        ranks[1]["output_sha256"] = "b" * 64
        result = probe.summarize(ranks, 8, False, 2560)
        self.assertFalse(result["rank_consistent"])
        self.assertFalse(result["passed"])

    def test_invalid_sha256_rejected_even_when_ranks_match(self):
        ranks = evidence()
        for digest in ("", "a" * 63, "a" * 65, "g" * 64, "a" * 63 + "\n", None):
            for rank in ranks:
                rank["output_sha256"] = digest
            with self.subTest(digest=digest), self.assertRaisesRegex(ValueError, "SHA256"):
                probe.summarize(ranks, 8, False, 2560)

    def test_every_comparison_requires_exact_coverage(self):
        for name, stat in evidence()[0]["checks"].items():
            count = stat["elements"]
            for value in (0, count - 1, count + 1, float(count)):
                ranks = evidence()
                ranks[2]["checks"][name]["elements"] = value
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    probe.summarize(ranks, 8, False, 2560)
        with self.assertRaises(ValueError):
            probe.summarize(evidence(), 8, False, 1280)
        ranks = evidence()
        del ranks[0]["checks"]["graph_5_vs_8"]
        with self.assertRaisesRegex(ValueError, "graph_5_vs_8"):
            probe.summarize(ranks, 8, False, 2560)
        for value in (-1, 115201, True):
            ranks = evidence()
            ranks[1]["checks"]["eager_5_vs_8"]["unequal"] = value
            with self.assertRaisesRegex(ValueError, "eager_5_vs_8"):
                probe.summarize(ranks, 8, False, 2560)

    def test_incomplete_or_wrong_backend_evidence(self):
        ranks = evidence()
        for invalid in (ranks[:-1], ranks[:3] + [ranks[0]]):
            with self.assertRaises(ValueError):
                probe.summarize(invalid, 8, False, 2560)
        with self.assertRaises(ValueError):
            probe.summarize(ranks, 8, True, 2560)
        for change in (dict(calls=34), dict(replays={"5": 9, "8": 17})):
            ranks = evidence()
            ranks[1].update(change)
            with self.assertRaises(ValueError):
                probe.summarize(ranks, 8, False, 2560)

    def test_bad_arguments_or_world_are_rejected_before_importing_torch(self):
        with patch.dict(os.environ, {"WORLD_SIZE": "4", "LOCAL_WORLD_SIZE": "2"}):
            for args in (["--hidden-size", "0"], ["--hidden-size", "64", "--rounds", "1"],
                         ["--hidden-size", "64"]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                    probe.main(args)
                self.assertEqual(err.exception.code, 2)
        with patch.dict(os.environ, {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2"}):
            for args in (["--check-boundary", "0"], ["--check-boundary", "--hidden-size", "4"],
                         ["--backend", "veto", "--hidden-size", "4"], []):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                    probe.main(args)
                self.assertEqual(err.exception.code, 2)
