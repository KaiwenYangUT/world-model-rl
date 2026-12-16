"""Train an SB3 / sb3-contrib agent (PPO, RecurrentPPO, DQN) on CrafterTask (PLAN.md §4).

    .venv-sb3/bin/python scripts/train_sb3.py --config configs/ppo_cnn_250k.yaml --seed 0

Writes:
    runs/<exp>/<method>/seed<k>/ckpt/step_<n>.zip (+ .json with training wall-clock)
                                     every cfg.eval.every env steps, including step 0
    results/<exp>/<method>/seed<k>/train_episodes.csv   one row per finished training episode
    results/<exp>/<method>/seed<k>/meta.json            git, config, hardware, timings
Then runs scripts/eval.py on all checkpoints unless --no-eval.
"""

import argparse
import csv
import contextlib
import functools
import json
import os
import sys
import time

# The paired wall-clock experiment includes library imports and cache warm-up.
_PROCESS_START = time.monotonic()

import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from rlproj.envs.tasks import achievements, make_env, split_pool  # noqa: E402
from rlproj.utils.config import load_config  # noqa: E402
from rlproj.utils.meta import RunMeta  # noqa: E402

ALGOS = {"PPO": PPO, "RecurrentPPO": RecurrentPPO, "DQN": DQN}
VEC_ENVS = {"dummy": DummyVecEnv, "subproc": SubprocVecEnv}
EPISODE_COLUMNS = ["env_steps", "wall_clock_s", "env_index", "world_seed", "return", "length",
                   "success"]


def run_dirs(cfg, seed):
    rel = os.path.join(cfg["exp"], cfg["method"], f"seed{seed}")
    return os.path.join(REPO_ROOT, "runs", rel), os.path.join(REPO_ROOT, "results", rel)


class CheckpointAndLog(BaseCallback):
    """Saves a checkpoint every `every` env steps (and at step 0) with the training wall-clock
    so far, and logs every finished episode from the Monitor `episode` info."""

    def __init__(self, every, ckpt_dir, clock, tracked, episode_writer=None, deadline=None):
        super().__init__()
        self.every = every
        self.ckpt_dir = ckpt_dir
        self.clock = clock  # callable -> training seconds so far (excludes eval and warm-up)
        self.next_save = 0
        self.episodes = []
        self.tracked = tracked
        self.episode_writer = episode_writer
        self.n_episodes = 0
        self.deadline = deadline

    def _save(self, steps):
        path = os.path.join(self.ckpt_dir, f"step_{steps}")
        self.model.save(path + ".tmp.zip")
        os.replace(path + ".tmp.zip", path + ".zip")
        with open(path + ".json.tmp", "w") as f:
            json.dump({"env_steps": steps, "wall_clock_s": round(self.clock(), 3)}, f)
        os.replace(path + ".json.tmp", path + ".json")
        if self.episode_writer:
            print(f"[train] checkpoint {steps} at {self.clock():.1f}s", flush=True)

    def _on_training_start(self):
        self._save(0)
        self.next_save = self.every

    def _on_step(self):
        for i, info in enumerate(self.locals["infos"]):
            if "episode" in info:
                row = {"env_steps": self.num_timesteps, "wall_clock_s": round(self.clock(), 3),
                       "env_index": i, "world_seed": info["world_seed"],
                       "return": round(info["episode"]["r"], 4), "length": info["episode"]["l"],
                       "success": info["success"]}
                row.update({f"first_{a}": info["first_unlock"][a] for a in self.tracked})
                self.n_episodes += 1
                if self.episode_writer:
                    self.episode_writer.writerow(row)
                else:
                    self.episodes.append(row)
        if self.num_timesteps >= self.next_save:
            self._save(self.next_save)
            self.next_save += self.every
        return self.deadline is None or time.monotonic() < self.deadline


def train(cfg, seed, config_path):
    run_dir, results_dir = run_dirs(cfg, seed)
    ckpt_dir = os.path.join(run_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    deadline = None
    timing_reference = cfg.get("walltime_reference")
    if timing_reference:
        if cfg["algo"] != "PPO":
            raise ValueError("Wall-clock training is implemented for PPO only")
        reference_path = os.path.join("results", timing_reference, f"seed{seed}", "train_process.json")
        with open(os.path.join(REPO_ROOT, reference_path)) as f:
            budget = float(json.load(f)["elapsed_seconds"])
        if not 0 < budget < float("inf"):
            raise ValueError("Expected a positive, finite training time")
        deadline = float(os.environ.get("TRAIN_PROCESS_STARTED_MONOTONIC", _PROCESS_START)) + budget
    meta = RunMeta(cfg, config_path=config_path, device=cfg["device"])
    meta.data["seed"] = seed
    meta_path = os.path.join(results_dir, "meta.json")
    incremental = cfg.get("checkpoint_progress", False)
    if incremental:
        meta.write(meta_path)

    if "torch_threads" in cfg:
        torch.set_num_threads(cfg["torch_threads"])

    venv = make_vec_env(functools.partial(make_env, cfg["env"], "train"), n_envs=cfg["n_envs"],
                        seed=seed, vec_env_cls=VEC_ENVS[cfg["vec_env"]])
    t0 = time.perf_counter()
    if cfg.get("warm_cache", False):
        for world_seed in split_pool(cfg["env"], "train"):
            venv.env_method("reset", options={"world_seed": world_seed})
    warmup_s = time.perf_counter() - t0

    algo_kwargs = dict(cfg.get("algo_kwargs", {}))
    if cfg.get("residual_cnn"):
        from rlproj.adapters.sb3_features import ResidualNatureCNN

        # SB3 gives custom extractors MLP heads by default. Match the linear NatureCNN heads.
        algo_kwargs["policy_kwargs"] = dict(algo_kwargs.get("policy_kwargs", {}),
                                            features_extractor_class=ResidualNatureCNN,
                                            net_arch=[])
    model = ALGOS[cfg["algo"]](cfg["policy"], venv, device=cfg["device"], seed=seed, verbose=0,
                               **algo_kwargs)
    if cfg["device"] == "cuda":
        meta.data["model_device"] = str(model.device)
        if model.device.type != "cuda":
            raise RuntimeError(f"CUDA requested, model resolved to {model.device}")
        meta.data["hardware"]["gpu"] = torch.cuda.get_device_name(model.device)
        if incremental:
            meta.write(meta_path)
    tracked = achievements(cfg["env"], tracked=True)
    columns = EPISODE_COLUMNS + [f"first_{a}" for a in tracked]
    episode_path = os.path.join(results_dir, "train_episodes.csv")
    with contextlib.ExitStack() as stack:
        stack.callback(venv.close)
        writer = None
        if incremental:
            file = stack.enter_context(open(episode_path, "w", newline="", buffering=1))
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
        start = time.perf_counter()
        callback = CheckpointAndLog(cfg["eval"]["every"], ckpt_dir,
                                    clock=lambda: time.perf_counter() - start,
                                    tracked=tracked, episode_writer=writer, deadline=deadline)
        model.learn(cfg["total_steps"], callback=callback)
        train_s = time.perf_counter() - start
        final_steps = model.num_timesteps  # may overshoot total_steps by < one rollout
        if deadline is not None:
            if time.monotonic() < deadline:
                raise RuntimeError("PPO reached its step ceiling before its paired time budget")
            callback._save(final_steps)
            rollout_steps = model.n_steps * model.n_envs
            completed_rollouts = (final_steps - 1) // rollout_steps
            meta.data.update(walltime_reference=reference_path, budget_seconds=budget,
                             completed_rollouts=completed_rollouts,
                             optimized_env_steps=completed_rollouts * rollout_steps)
    if not incremental:
        with open(episode_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(callback.episodes)
    meta.finish(meta_path, env_steps=final_steps,
                train_wall_clock_s=round(train_s, 2), warmup_s=round(warmup_s, 2),
                wall_clock_per_10k_steps_s=round(train_s / final_steps * 1e4, 2),
                train_sps=round(final_steps / train_s, 1), torch_version=torch.__version__,
                n_train_episodes=callback.n_episodes)
    print(f"[train] {cfg['method']} seed {seed}: {final_steps} steps in {train_s:.0f} s "
          f"({final_steps / train_s:.0f} sps), {callback.n_episodes} episodes", flush=True)
    return run_dir, results_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train(cfg, args.seed, args.config)
    if not args.no_eval:
        sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
        import eval as eval_script
        eval_script.eval_run(cfg, args.seed, args.config)


if __name__ == "__main__":
    main()
