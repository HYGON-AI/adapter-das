# SPDX-License-Identifier: Apache-2.0
"""Offline CPU regressions for DP8 shape selection and replay safety."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from buckets import HISTORY, STEPS, Bucket, evaluation_batches, groups
from dispatch import jobs
from dynamic_driver import features, plan
from fixed import EXPECTED


class Geometry(unittest.TestCase):
    def test_all_batches(self):
        for n in range(1, 129):
            p = Bucket.for_count(n)
            self.assertLessEqual(n, p.size)
            self.assertLess(p.size - n, 8)
            self.assertEqual(p.cap, 128)
            self.assertEqual(p.rotary_rows % 4, 0)
            self.assertIn(p.rotary_rows - p.width, range(4))
            self.assertEqual(p.host_bytes(HISTORY), p.width * 78 * HISTORY * 576)
            self.assertEqual(sum(p.live_bytes(n, r, HISTORY) for r in range(8)), 78 * n * HISTORY * 576)
            self.assertGreater(p.gpu_bytes(HISTORY, STEPS), p.width * 21 * (HISTORY + STEPS) * 256)
            reference, chosen = features(p)
            self.assertNotIn("greedy_reduce", reference)
            self.assertIn("greedy_reduce", chosen)
            self.assertEqual(p.width <= 12, "ipc_merge" in chosen)
            self.assertEqual(p.width > 12, "fp32_exchange" in chosen)
            self.assertTrue(
                {"kv_direct_match", "kv_packed", "fused_ep_packet", "c4_index", "plans"} <= chosen
            )
            for active in range(n + 1):
                owners = [r * p.width + i for r in range(8) for i in range(p.local(active, r))]
                self.assertEqual(list(range(active)), owners)

    def test_alignment(self):
        valid = list(range(8, 129, 8))
        for n in [*range(-1, 274), True, 8.0, "8", None]:
            if type(n) is int and n in valid:
                self.assertEqual(Bucket.for_batch(n).size, n)
            else:
                with self.assertRaises(ValueError):
                    Bucket.for_batch(n)
        for n in (0, -1, 129, True, 8.0):
            with self.assertRaises(ValueError):
                Bucket.for_count(n)
        for batches in ([], [8, 8], [64], [8, 127], [128, 129]):
            with self.assertRaises(ValueError):
                groups(batches)
        with patch.dict(os.environ, TRIAL="check", BATCH_LIST="sweep"):
            self.assertEqual(plan()["groups"], {b // 8: [b] for b in valid if b != 64})
        p = Bucket(16)
        p.validate_schedule([128, 127, 63, 2, 1])
        for counts in ([2, 3], [0], [1] * 1025, [], [129]):
            with self.assertRaises(ValueError):
                p.validate_schedule(counts)

    def test_dataset(self):
        for size in range(8, 129, 8):
            for total in (0, 1, 2, 127, 128, 129, 164, 273):
                parts = evaluation_batches(total, size)
                self.assertTrue(all(p.bucket.size % 8 == 0 and p.bucket.size <= size for p in parts))
                answers = [pair for p in parts for pair in p.answers(p.indices)]
                self.assertEqual(answers, [(i, i) for i in range(total)])
        parts = evaluation_batches(164, 128)
        self.assertEqual([(p.bucket.size, p.count) for p in parts], [(128, 128), (40, 36)])
        self.assertEqual(parts[-1].indices[-4:], (None,) * 4)
        with self.assertRaises(ValueError):
            parts[-1].answers(range(36))
        for total, size in ((164, 127), (-1, 8), (164, 129)):
            with self.assertRaises(ValueError):
                evaluation_batches(total, size)

    def test_dispatch(self):
        self.assertEqual(
            jobs("8,40,64,120,128", "full"),
            [
                ("large15", "120", "full"),
                ("large16", "128", "full"),
                ("dynamic", "8,40", "full"),
                ("fixed", "64", "winner"),
            ],
        )
        self.assertEqual(jobs("8,40,128", "check"), [("dynamic", "8,40,128", "check")])
        self.assertEqual(jobs("64", "check"), [("fixed", "64", "winner")])
        for bad in ("8,0", "1,137", "64,64", "-1", "8,2", "8,127", "129", "136", ""):
            with self.assertRaises(ValueError):
                jobs(bad, "full")

    def test_reject_before_allocating(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "new"
            process = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("dispatch.py")),
                    str(dest),
                    "8,127",
                    "check",
                ],
                capture_output=True,
                check=False,
            )
            self.assertEqual(process.returncode, 2)
            self.assertIn(b"multiple of 8", process.stderr)
            self.assertFalse(dest.exists())

    def test_fixed_profile(self):
        folder = Path(__file__).parent
        self.assertEqual(
            hashlib.sha256((folder / "verified_features.json").read_bytes()).hexdigest(),
            "7c765c6c7f50e516d36d0c1dba03b7d669cbcdb5f84d38cc9209475bb6b8705d",
        )
        self.assertEqual(
            hashlib.sha256((folder / "projection_plans.json").read_bytes()).hexdigest(),
            "47e18db3861ff8c62fa000bb108687443114625d1d7855cf74cb8a3d074510ff",
        )
        self.assertEqual(len(bytes.fromhex(EXPECTED)), 32)
        self.assertIn("ipc_merge", json.loads((folder / "verified_features.json").read_text())["features"])

    def test_all_shrinks(self):
        # No address that can be touched in a smaller prefix exceeds this
        # rank's registered bytes, including the zero-byte case.
        for peak in range(1, 129):
            p = Bucket.for_count(peak)
            for rank in range(8):
                registered = p.live_bytes(peak, rank, HISTORY)
                for n in range(1, peak + 1):
                    self.assertLessEqual(p.live_bytes(n, rank, HISTORY), registered)
                    for j in range(p.local(n, rank)):
                        self.assertLess((j + 1) * HISTORY * 576 * 78 - 1, registered)


if __name__ == "__main__":
    unittest.main()
