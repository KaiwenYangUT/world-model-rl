"""Exercise recovery when evaluation stops between publishing episodes and summary."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rlproj.eval.checkpoints import CheckpointResults, atomic_rows, read_rows
from rlproj.utils.csvlog import EVAL_COLUMNS


class TestCheckpointResults(unittest.TestCase):
    def test_retry_preserves_previous_checkpoint_and_replaces_uncommitted_episodes(self):
        def checkpoint(step, success):
            summary = dict.fromkeys(EVAL_COLUMNS, None)
            summary.update(ckpt_env_steps=step, success_rate=success)
            return [summary], [dict(ckpt_env_steps=step, first_reach_goal=1 if success else -1)]

        def interrupt_summary(path, rows, columns):
            if path.name == "eval.csv":
                raise KeyboardInterrupt
            atomic_rows(path, rows, columns)

        with tempfile.TemporaryDirectory() as root:
            output = Path(root)
            results = CheckpointResults(output)
            results.add(0, *checkpoint(0, 0))
            with patch("rlproj.eval.checkpoints.atomic_rows", side_effect=interrupt_summary):
                with self.assertRaises(KeyboardInterrupt):
                    results.add(10000, *checkpoint(10000, 0))

            recovered = CheckpointResults(output)
            self.assertEqual(recovered.steps, {0})
            recovered.add(10000, *checkpoint(10000, 1))
            self.assertEqual(CheckpointResults(output).steps, {0, 10000})
            self.assertEqual(
                [row["first_reach_goal"] for row in read_rows(output / "eval_episodes.csv")],
                ["-1", "1"],
            )
