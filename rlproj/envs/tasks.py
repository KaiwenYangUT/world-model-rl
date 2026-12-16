"""Environment dispatch shared by training and checkpoint evaluation."""

import crafter

from rlproj.envs import crafter_task


def is_doorkey(cfg):
    return cfg.get("name") == "doorkey"


def make_env(cfg, split="train", seed=None):
    if is_doorkey(cfg):
        from rlproj.envs.doorkey import DoorKeyTask

        return DoorKeyTask(split, seed)
    return crafter_task.make_env(cfg, split, seed)


def split_pool(cfg, split):
    if is_doorkey(cfg):
        from rlproj.envs.doorkey import layout_pools

        return layout_pools()[split]
    return crafter_task.split_pool(cfg, split)


def achievements(cfg, *, tracked=False):
    if is_doorkey(cfg):
        from rlproj.envs.doorkey import MILESTONES

        return MILESTONES
    if tracked:
        return crafter_task.TRACKED_ACHIEVEMENTS
    return tuple(crafter.constants.achievements)


def reward_key(cfg):
    return "native_reward" if is_doorkey(cfg) else "crafter_reward"
