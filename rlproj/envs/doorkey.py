"""MiniGrid DoorKey with partial RGB images and fixed, disjoint map layouts."""

from functools import lru_cache

import gymnasium as gym
import minigrid  # noqa: F401  (registers the environments)
import numpy as np
from minigrid.wrappers import ImgObsWrapper, RGBImgPartialObsWrapper
from PIL import Image

ENV_ID = "MiniGrid-DoorKey-6x6-v0"
GOAL = "reach_goal"
MILESTONES = ("pick_up_key", "unlock_door", GOAL)


@lru_cache(maxsize=1)
def layout_pools():
    """Split unique static grids, including key and door positions, before training."""
    env = gym.make(ENV_ID)
    seeds = {}
    try:
        for seed in range(163):
            env.reset(seed=seed)
            layout = env.unwrapped.grid.encode().tobytes()
            seeds.setdefault(layout, seed)
    finally:
        env.close()
    if len(seeds) != 36:
        raise ValueError("Expected 36 DoorKey-6x6 layouts with MiniGrid 3.2.0")
    order = np.random.default_rng(2026).permutation(list(seeds.values()))
    return {"train": tuple(map(int, order[:24])), "heldout": tuple(map(int, order[24:]))}


class DoorKeyTask(gym.Wrapper):
    def __init__(self, split, seed=None):
        super().__init__(ImgObsWrapper(RGBImgPartialObsWrapper(gym.make(ENV_ID))))
        self.observation_space = gym.spaces.Box(0, 255, (64, 64, 3), np.uint8)
        self._pool = layout_pools()[split]
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def _image(obs):
        return np.asarray(Image.fromarray(obs).resize((64, 64), Image.Resampling.NEAREST))

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = dict(options or {})
        world_seed = options.pop("world_seed", None)
        if world_seed is None:
            world_seed = int(self._rng.choice(self._pool))
        self._world_seed = world_seed
        self._step = 0
        obs, info = self.env.reset(seed=world_seed, options=options)
        self._door = next(obj for obj in self.unwrapped.grid.grid if obj and obj.type == "door")
        self._first = dict.fromkeys(MILESTONES, -1)
        return self._image(obs), dict(info, world_seed=world_seed)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step += 1
        success = bool(terminated and reward > 0)
        reached = self.unwrapped.carrying is not None, not self._door.is_locked, success
        for name, active in zip(MILESTONES, reached):
            if active and self._first[name] == -1:
                self._first[name] = self._step
        return self._image(obs), reward, terminated, truncated, dict(
            info, world_seed=self._world_seed, success=success, native_reward=reward,
            achievements={name: int(step != -1) for name, step in self._first.items()},
            first_unlock=dict(self._first),
        )
