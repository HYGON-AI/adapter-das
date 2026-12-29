# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the opt-in FA batch probe."""

import unittest
from copy import deepcopy

from tools.vllm_batch_probe import GROUPS, STEPS, validate


def reports(eager=False):
    rows = []
    for group in GROUPS:
        worker = dict(invariant=True, fa=True,
                      batches=[([5], "NONE" if eager else "PIECEWISE"),
                               ([1] * len(group), "NONE" if eager else "FULL")])
        outputs = {i: dict(input=[i], tokens=[0] * STEPS,
                           scores=[{j: -float(j) for j in range(5)} for _ in range(STEPS)])
                   for i in group if i < 2}
        rows.append(dict(group=group, workers=[worker, deepcopy(worker)], outputs=outputs))
    return rows


class BatchProbeTests(unittest.TestCase):
    def test_valid_windows(self):
        for eager in (True, False):
            validate(reports(eager), 2, eager)

    def test_no_serialized_or_missing_graph_pass(self):
        for mode in ("NONE", "FULL"):
            rows = reports()
            for w in rows[2]["workers"]:
                w["batches"] = [([1], mode)] * 3
            with self.assertRaisesRegex(ValueError, "joint decode"):
                validate(rows, 2, False)
        with self.assertRaises(ValueError):
            validate(reports(True), 2, False)
        with self.assertRaises(ValueError):
            validate(reports(), 2, True)

    def test_every_worker_must_be_active(self):
        for key in ("invariant", "fa"):
            for ranks in ([1], [0, 1]):
                rows = reports()
                for rank in ranks:
                    rows[1]["workers"][rank][key] = False
                with self.assertRaises(ValueError):
                    validate(rows, 2, False)

    def test_token_input_and_score_checks(self):
        for change in ("input", "token", "signed_zero", "nonfinite", "missing", "candidate"):
            with self.subTest(change):
                rows = reports()
                target = rows[3]["outputs"][1]
                scores = target["scores"][2]
                if change == "input":
                    target["input"] = [9]
                elif change == "token":
                    target["tokens"][3] = 1
                elif change == "signed_zero":
                    scores[0] = 0.0
                elif change == "nonfinite":
                    scores[4] = float("inf")
                elif change == "missing":
                    del rows[3]["outputs"][1]
                else:
                    scores[8] = scores.pop(4)
                with self.assertRaises(ValueError):
                    validate(rows, 2, False)
