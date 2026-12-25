"""CPU-only schedule and per-rank receipt tests."""
import json
import unittest
from bench_prefill import check_dispatch, select_cases, MATRIX, SUFFIX

class MatrixTest(unittest.TestCase):
    def test_all_cases(self):
        matrix = json.loads(MATRIX.read_text())
        self.assertEqual(len(select_cases(matrix, "")),53)
        self.assertEqual(sum(c["bs"] for c in matrix),1347)
        for case in matrix:
            self.assertEqual(case["bs"],len(case["arrival_s"]))
            self.assertEqual(select_cases(matrix,case["id"]),[case])
            for width in (1,2,3):
                counts = [min(width,case["bs"]-i) for i in range(0,case["bs"],width)]
                steps = [(49152,c*SUFFIX) for c in counts]
                hits = [(r,c*2048) for c in counts for r in reversed(range(8))]
                check_dispatch(steps,hits,case["bs"])
                with self.assertRaises(ValueError):
                    check_dispatch(steps,hits[:-1],case["bs"])

    def test_subset(self):
        matrix = json.loads(MATRIX.read_text())
        ids = "c1_rrinf_s42,c4_rr4.000_s42,c8_rr4.000_s42,c16_rr0.918_s42,c32_rrinf_s42,c64_rrinf_s42"
        cases = select_cases(matrix,ids)
        self.assertEqual([c["bs"] for c in cases],[1,4,8,16,32,64])
        for invalid in (ids+",",ids+","+ids,"unknown"):
            with self.assertRaises(ValueError):
                select_cases(matrix,invalid)

    def test_invalid_step(self):
        for rows in (8192,65536):
            with self.assertRaises(ValueError):
                check_dispatch([(49152,rows)],[(r,rows//8) for r in range(8)],rows//SUFFIX)

if __name__ == "__main__":
    unittest.main()
