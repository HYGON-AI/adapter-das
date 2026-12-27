# SPDX-License-Identifier: Apache-2.0
"""CPU regression for the optional KV frame cache."""
import unittest
from unittest.mock import Mock, patch

from goal_pipeline import GoalReplay
from hcu_adapter.features.glm54 import batch_decode


class TestSelection(unittest.TestCase):
    def test_optional_frames(self):
        runner = GoalReplay.__new__(GoalReplay)
        runner.prefix, runner.step, runner.nidx = 4096, 0, 0
        runner.kv_frames = None
        runner.features = frozenset()
        with patch.object(batch_decode.history, "select") as select:
            ids = select.return_value
            self.assertIs(runner.select(None, None, None, None), ids)
            self.assertEqual(runner.nidx, 1)

            runner.kv_frames = Mock()
            runner.features = frozenset({"kv_frames"})
            self.assertIs(runner.select(None, None, None, None), ids)
            runner.kv_frames.register.assert_called_once_with(ids, 1)

            # A previous profile may have left an allocated but inactive cache.
            runner.features = frozenset()
            self.assertIs(runner.select(None, None, None, None), ids)
            self.assertEqual(runner.nidx, 3)
            runner.kv_frames.register.assert_called_once_with(ids, 1)


if __name__ == "__main__":
    unittest.main()
