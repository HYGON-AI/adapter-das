# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

from check_preload import check


class TestPreloadLogs(unittest.TestCase):
    def test_layout_and_consumer(self):
        with tempfile.TemporaryDirectory() as tmp:
            producer, service = Path(tmp) / "owner", Path(tmp) / "service"
            for layout, size in (("tp8", 51327240332), ("08", 52795041932)):
                rows = "".join(f"rank={i} GLM54 published=2166 bytes={size} id={i:012x}\n"
                               for i in range(8))
                producer.write_text(rows)
                log = (rows.replace("published", "IPC bound") +
                       "zero_copy Application startup complete\n" +
                       "Model loading took 0.0 GiB memory and 2.0 seconds\n" * 8)
                service.write_text(log)
                self.assertEqual(len(check(producer, [service], layout)["published"]), 8)
                with self.assertRaisesRegex(ValueError, "layout"):
                    check(producer, [service], "tp8" if layout == "08" else "08")
                for invalid in (log.replace("000000000007", "00000000000a"),
                                log.replace("rank=7", "rank=0"), log.replace("zero_copy", ""),
                                log + "falling back to disk"):
                    service.write_text(invalid)
                    with self.assertRaises(ValueError):
                        check(producer, [service], layout)

    def test_identify_08(self):
        from check_preload import MAP_08, verify_08

        hashes = "".join(f"rank={r} GLM54 IPC map_hash={MAP_08}\n" for r in range(8))
        auto = "".join(f"GLM54_C4 EP policy rank={r} active=1 reason=auto_08\n" for r in range(8))
        self.assertEqual(verify_08(hashes, True), "map_hash")
        self.assertEqual(verify_08(auto, True), "auto_08")
        self.assertEqual(verify_08("", False), "unverified")
        with self.assertRaises(ValueError):
            verify_08("", True)
        for bad in ("reason=08_placement_required", hashes.replace(MAP_08, "a" * 64, 1),
                    hashes.replace("rank=7", "rank=0"), hashes.splitlines()[0]):
            with self.assertRaises(ValueError):
                verify_08(bad + "\n" + auto, False)

    def test_adjacent_08_records(self):
        from check_preload import MAP_08, verify_08

        hashes = [f"rank={r} GLM54 IPC map_hash={MAP_08}" for r in range(8)]
        policies = [f"GLM54_C4 EP policy rank={r} active=1 reason=auto_08" for r in range(8)]
        self.assertEqual(verify_08("".join(hashes), True), "map_hash")
        self.assertEqual(verify_08("".join(policies), True), "auto_08")
        self.assertEqual(verify_08("".join(h + p for h, p in zip(hashes, policies)), True), "map_hash")
        self.assertEqual(verify_08("".join(p + "rank=0 GLM54 IPC bound=2166" for p in policies),
                                   True), "auto_08")

        for records, suffix in ((hashes, "a"), (policies, "x")):
            for invalid in (records[:-1], records[:-1] + [records[0]],
                            [records[0] + suffix] + records[1:]):
                with self.subTest(first=invalid[0], last=invalid[-1]), self.assertRaises(ValueError):
                    verify_08("".join(invalid), True)
