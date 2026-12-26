# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import subprocess
import unittest


class TestDevices(unittest.TestCase):
    def test_visibility(self):
        names = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
        expected = "0,1,2,3,4,5,6,7"
        env = {k: v for k, v in os.environ.items() if k not in names}
        script = Path(__file__).with_name("graph") / "devices.sh"
        for name in names:
            for value in (None, expected, "", "-1", "0,1", "7,6,5,4,3,2,1,0"):
                with self.subTest(name=name, value=value):
                    settings = {} if value is None else {name: value}
                    result = subprocess.run(
                        ["bash", "-euc", 'source "$1"; env', "bash", str(script)],
                        env={**env, **settings}, capture_output=True, text=True,
                    )
                    if value in (None, expected):
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn("HIP_VISIBLE_DEVICES=" + expected, result.stdout.splitlines())
                        if settings:
                            self.assertIn(name + "=" + expected, result.stdout.splitlines())
                    else:
                        self.assertEqual(result.returncode, 2)
                        self.assertIn(name, result.stderr)


if __name__ == "__main__":
    unittest.main()
