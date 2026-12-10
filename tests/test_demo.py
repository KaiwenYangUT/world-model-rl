"""Check demo time alignment, upstream video extraction, and incomplete export handling."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rlproj.eval.harness import ACHIEVEMENTS
from scripts.collect_heldout import checkpoint_paths
from scripts.imagine_demo import predict_window, report_batch
from scripts.make_demo import episode_ending, find_ffmpeg, write_mp4


def recording():
    steps = 50
    terminal = np.zeros(steps, bool)
    terminal[-1] = True
    return dict(
        image=np.broadcast_to(np.arange(steps + 1, dtype=np.uint8)[:, None, None, None],
                              (steps + 1, 64, 64, 3)).copy(),
        action=np.arange(steps, dtype=np.int32) % 17,
        reward=np.arange(steps, dtype=np.float32),
        is_first=np.arange(steps + 1) == 0,
        is_terminal=terminal, is_truncated=np.zeros(steps, bool),
        achievement_names=np.asarray(ACHIEVEMENTS),
        unlock_mask=np.zeros((steps, len(ACHIEVEMENTS)), bool),
    )


class TestDemoAlignment(unittest.TestCase):
    def test_observation_alignment_including_final_dummy_action(self):
        data = recording()
        first = report_batch(data, 0)
        self.assertEqual(first["reward"][0, 0], 0)
        self.assertEqual(first["reward"][0, 1], data["reward"][0])
        self.assertTrue(first["is_first"][0, 0])
        last = report_batch(data, 19)
        np.testing.assert_array_equal(last["image"][0], data["image"][19:51])
        np.testing.assert_array_equal(last["action"][0, :-1], data["action"][19:])
        np.testing.assert_array_equal(last["reward"][0], data["reward"][18:])
        self.assertEqual(last["action"][0, -1], 0)
        self.assertTrue(last["is_last"][0, -1])
        self.assertTrue(last["is_terminal"][0, -1])
        self.assertFalse(last["is_first"].any())
        data["is_terminal"][-1] = False
        data["is_truncated"][-1] = True
        timeout = report_batch(data, 19)
        self.assertTrue(timeout["is_last"][0, -1])
        self.assertFalse(timeout["is_terminal"].any())
        for start in (-1, 20, True):
            with self.assertRaises(ValueError):
                report_batch(data, start)

    def test_upstream_video_crop_excludes_truth_error_borders_and_blank_tail(self):
        batch = report_batch(recording(), 0)
        grid = np.full((42, 196, 68, 3), 255, np.uint8)
        grid[:32, 2:66, 2:66] = batch["image"][0]
        grid[:32, 66:130, 2:66] = 77
        agent = SimpleNamespace(
            init_report=lambda batch_size: None,
            report=lambda carry, data: (None, {"openloop/image": grid}),
        )
        with patch("scripts.imagine_demo.prepare_report_batch", side_effect=lambda a, b: b):
            result = predict_window(agent, batch)
        self.assertEqual(result.shape, (32, 64, 64, 3))
        self.assertTrue((result == 77).all())
        grid[0, 2, 2, 0] = 200
        with patch("scripts.imagine_demo.prepare_report_batch", side_effect=lambda a, b: b), \
                self.assertRaises(AssertionError):
            predict_window(agent, batch)

    def test_sparse_success_is_not_labeled_death(self):
        data = recording()
        meta = {"run_config": {"env": {"reward_mode": "sparse", "target": "place_table"}}}
        self.assertEqual(episode_ending(data, meta), "death")
        data["unlock_mask"][2, ACHIEVEMENTS.index("place_table")] = True
        self.assertEqual(episode_ending(data, meta), "target success")
        data["is_truncated"][-1] = True
        self.assertEqual(episode_ending(data, meta), "time limit")

    def test_sb3_checkpoint_metadata_must_match_selected_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "runs/example/ppo/seed0/ckpt/step_500000.zip"
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"fixture")
            info = weights.with_suffix(".json")
            info.write_text(json.dumps({"env_steps": 400000}))
            cfg = {"exp": "example", "method": "ppo", "algo": "PPO"}
            with patch("scripts.collect_heldout.REPO_ROOT", root):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    checkpoint_paths(cfg, 0, 500000)
                info.write_text(json.dumps({"env_steps": 500000}))
                self.assertEqual(checkpoint_paths(cfg, 0, 500000), (weights, weights))


class TestVideoExport(unittest.TestCase):
    def test_full_decode_count_and_failure_cleanup(self):
        try:
            ffmpeg = find_ffmpeg()
        except RuntimeError:
            self.skipTest("optional ffmpeg dependency is not installed")
        frames = [np.full((32, 32, 3), value, np.uint8) for value in (0, 80, 160, 255)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "clip.mp4"
            result = write_mp4(output, frames, 4, ffmpeg)
            self.assertEqual(result["frames"], 4)
            self.assertEqual(result["duration_s"], 1)
            self.assertTrue(result["full_decode_verified"])
            with self.assertRaises(ValueError):
                write_mp4(output, frames, 4, ffmpeg)

            def broken():
                yield frames[0]
                raise ValueError("source failed")

            with self.assertRaisesRegex(ValueError, "source failed"):
                write_mp4(Path(directory) / "broken.mp4", broken(), 4, ffmpeg)
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["clip.mp4"])


if __name__ == "__main__":
    unittest.main()
