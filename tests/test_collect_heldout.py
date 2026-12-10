"""Regression tests for T15 frame/action alignment and shared-harness equivalence."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from rlproj.adapters import RandomAdapter
from rlproj.envs.crafter_task import make_env
from rlproj.eval.harness import ACHIEVEMENTS, eval_world_seeds, evaluate
from scripts.collect_heldout import RecordingEnv, collect, validate_trajectory


class EventEnv:
    """Reuse a frame buffer, unlock two achievements together, and vary ending reason."""

    def __init__(self, cfg, split):
        self.frame = np.zeros((64, 64, 3), np.uint8)
        self.closed = False

    def reset(self, *, options):
        self.world_seed = options["world_seed"]
        self.t = 0
        self.frame.fill(0)
        return self.frame, {}

    def step(self, action):
        self.t += 1
        self.frame.fill(self.t)
        achievements = dict.fromkeys(ACHIEVEMENTS, 0)
        if self.t >= 2:
            achievements["collect_wood"] = 1
            achievements["collect_sapling"] = 1
        if self.t >= 3:
            achievements["place_table"] = 1
        done = self.t == 3
        terminal = done and self.world_seed % 2 == 0
        info = {"achievements": achievements, "crafter_reward": self.t / 10}
        return self.frame, self.t / 10, terminal, done and not terminal, info

    def close(self):
        self.closed = True


CFG = {"target": "place_table", "reward_mode": "crafter", "length": 20}
SETTINGS = {"split": "heldout", "n_episodes": 5, "n_envs": 2, "rng_seed": 1234}


class TestHeldoutCollection(unittest.TestCase):
    def test_recording_preserves_harness_results_and_all_achievement_labels(self):
        expected = evaluate(
            RandomAdapter(), CFG, "heldout", 5, 1234, n_envs=2, env_fn=EventEnv,
        )
        envs = []

        def make_fake(cfg, split):
            env = EventEnv(cfg, split)
            envs.append(env)
            return env

        with tempfile.TemporaryDirectory() as directory:
            actual = collect(RandomAdapter(), CFG, SETTINGS, directory, env_fn=make_fake)
            self.assertEqual(expected, actual)
            self.assertEqual(len(list(Path(directory).glob("*.npz"))), 5)
            for episode in actual:
                path = Path(directory) / f"world_{episode['world_seed']}.npz"
                with np.load(path, allow_pickle=False) as data:
                    validate_trajectory(data)
                    self.assertEqual(data["image"][:, 0, 0, 0].tolist(), [0, 1, 2, 3])
                    self.assertEqual(data["is_first"].tolist(), [True, False, False, False])
                    self.assertEqual(data["unlock"][:2].tolist(), [-1, -2])
                    self.assertEqual(data["unlock"][2], ACHIEVEMENTS.index("place_table"))
                    self.assertEqual(data["unlock_mask"][1].sum(), 2)
                    self.assertEqual(data["is_terminal"][-1], episode["terminated"])
                    self.assertEqual(data["is_truncated"][-1], episode["truncated"])
                    self.assertAlmostEqual(float(data["reward"].sum()), episode["return"])
                    for i, name in enumerate(ACHIEVEMENTS):
                        indices = np.flatnonzero(data["unlock_mask"][:, i])
                        first_step = int(indices[0]) + 1 if len(indices) else -1
                        self.assertEqual(first_step, episode[f"first_{name}"])
        self.assertTrue(all(env.closed for env in envs))

    def test_real_environment_roundtrip_replays_every_recorded_frame(self):
        settings = dict(SETTINGS, n_episodes=2, n_envs=2)
        expected = evaluate(RandomAdapter(), CFG, "heldout", 2, 1234, n_envs=2)
        with tempfile.TemporaryDirectory() as directory:
            episodes = collect(RandomAdapter(), CFG, settings, directory)
            self.assertEqual(episodes, expected)
            for world in eval_world_seeds("heldout", 2, 1234):
                env = make_env(CFG, "heldout")
                try:
                    with np.load(Path(directory) / f"world_{world}.npz", allow_pickle=False) as data:
                        validate_trajectory(data)
                        image, _ = env.reset(options={"world_seed": world})
                        np.testing.assert_array_equal(image, data["image"][0])
                        seen = set()
                        for step, action in enumerate(data["action"]):
                            image, reward, terminal, truncated, info = env.step(int(action))
                            np.testing.assert_array_equal(image, data["image"][step + 1])
                            self.assertAlmostEqual(reward, float(data["reward"][step]), places=6)
                            self.assertEqual(terminal, data["is_terminal"][step])
                            self.assertEqual(truncated, data["is_truncated"][step])
                            expected_unlocks = [
                                info["achievements"][name] > 0 and name not in seen
                                for name in ACHIEVEMENTS
                            ]
                            np.testing.assert_array_equal(expected_unlocks, data["unlock_mask"][step])
                            seen.update(name for name, count in info["achievements"].items() if count)
                finally:
                    env.close()

    def test_writer_failure_closes_environments_without_publishing_partial_npz(self):
        envs = []

        def make_fake(cfg, split):
            env = EventEnv(cfg, split)
            envs.append(env)
            return env

        with tempfile.TemporaryDirectory() as directory:
            missing_directory = Path(directory) / "missing"
            with self.assertRaises(FileNotFoundError):
                collect(RandomAdapter(), CFG, SETTINGS, missing_directory, env_fn=make_fake)
            self.assertEqual(list(Path(directory).rglob("*.npz")), [])
        self.assertTrue(all(env.closed for env in envs))


if __name__ == "__main__":
    unittest.main()
