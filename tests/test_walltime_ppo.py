"""Verify the time budget and the final saved SB3 policy on a small CPU environment."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from scripts import train_sb3
except ModuleNotFoundError as exc:
    if exc.name not in ("stable_baselines3", "sb3_contrib"):
        raise
    PPO = None


@unittest.skipIf(PPO is None, "requires the SB3 environment")
class TestWalltimePPO(unittest.TestCase):
    def test_expired_process_budget_saves_evaluable_endpoint(self):
        def create(*args, **kwargs):
            return DummyVecEnv([lambda: gym.make("CartPole-v1")])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "results/reference/dreamer/seed0"
            reference.mkdir(parents=True)
            (reference / "train_process.json").write_text('{"elapsed_seconds": 2}')
            cfg = dict(exp="walltime", method="ppo", algo="PPO", policy="MlpPolicy",
                       device="cpu", env={}, n_envs=1, vec_env="dummy", total_steps=10000,
                       warm_cache=False, algo_kwargs=dict(n_steps=8, batch_size=8),
                       eval=dict(every=10000), walltime_reference="reference/dreamer")
            with patch.object(train_sb3, "REPO_ROOT", tmp), patch.object(train_sb3, "make_vec_env", create), \
                 patch.dict(os.environ, TRAIN_PROCESS_STARTED_MONOTONIC=str(time.monotonic() - 3)):
                run, dest = train_sb3.train(cfg, 0, "fixture")
            meta = json.loads((Path(dest) / "meta.json").read_text())
            self.assertEqual(meta["env_steps"], 1)
            self.assertEqual(meta["budget_seconds"], 2)
            self.assertEqual(meta["optimized_env_steps"], 0)
            ckpt = Path(run) / "ckpt"
            self.assertEqual({p.stem for p in ckpt.glob("*.zip")}, {"step_0", "step_1"})
            self.assertEqual(json.loads((ckpt / "step_1.json").read_text())["env_steps"], 1)
            self.assertEqual(PPO.load(ckpt / "step_1.zip", device="cpu").num_timesteps, 1)
