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
