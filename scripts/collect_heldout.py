"""Record a saved policy's held-out games for world-model evaluation or demos.

    .venv-dreamer/bin/python scripts/collect_heldout.py \
        --config configs/collect_heldout_dreamer_size12m_500k.yaml --seed 0

Uses the shared harness, including its world order, action sampling and episode boundaries.
One compressed NumPy file per world is written under runs/, alongside metadata and harness
summaries. image[i], action[i], image[i+1], reward[i] describe one transition.
"""

import argparse
import hashlib
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from rlproj.envs.crafter_task import HELDOUT_SEEDS, make_env  # noqa: E402
from rlproj.adapters import N_ACTIONS  # noqa: E402
from rlproj.eval.harness import ACHIEVEMENTS, eval_world_seeds, evaluate, summarize  # noqa: E402
from rlproj.utils.config import load_config  # noqa: E402
from rlproj.utils.csvlog import write_rows  # noqa: E402
from rlproj.utils.meta import RunMeta  # noqa: E402

SCHEMA_VERSION = 1


class RecordingEnv:
    """Record transitions while leaving the shared harness in charge of playing games."""

    def __init__(self, env, output_dir):
        self.env = env
        self.output_dir = Path(output_dir)
        self.frames = []
        self.transitions = []

    def reset(self, *, options):
        image, info = self.env.reset(options=options)
        self.world_seed = int(options["world_seed"])
        self.frames = [image.copy()]
        self.transitions = []
        self.seen = np.zeros(len(ACHIEVEMENTS), bool)
        return image, info

    def step(self, action):
        image, reward, terminated, truncated, info = self.env.step(action)
        achieved = np.array([info["achievements"][name] > 0 for name in ACHIEVEMENTS])
        unlocked = achieved & ~self.seen
        self.seen |= achieved
        self.frames.append(image.copy())
        self.transitions.append((action, reward, terminated, truncated, unlocked))
        if terminated or truncated:
            self.save_episode()
        return image, reward, terminated, truncated, info

    def save_episode(self):
        actions, rewards, terminal, truncated, unlocks = zip(*self.transitions)
        unlock_mask = np.stack(unlocks)
        counts = unlock_mask.sum(axis=1)
        # Keep the draft scalar label. -2 explicitly flags steps with multiple labels.
        unlock = np.full(len(actions), -1, np.int16)
        single = counts == 1
        unlock[single] = unlock_mask[single].argmax(axis=1)
        unlock[counts > 1] = -2
        is_first = np.zeros(len(self.frames), bool)
        is_first[0] = True
        trajectory = {
            "schema_version": np.int32(SCHEMA_VERSION),
            "image": np.stack(self.frames),
            "action": np.asarray(actions, np.int32),
            "reward": np.asarray(rewards, np.float32),
            "is_first": is_first,
            "is_terminal": np.asarray(terminal, bool),
            "is_truncated": np.asarray(truncated, bool),
            "world_seed": np.int32(self.world_seed),
            "split": np.asarray("heldout"),
            "unlock": unlock,
            "unlock_mask": unlock_mask,
            "achievement_names": np.asarray(ACHIEVEMENTS),
        }
        validate_trajectory(trajectory)
        destination = self.output_dir / f"world_{self.world_seed}.npz"
        # Publish only complete files. The collection owns a fresh output directory.
        temporary = destination.with_suffix(".npz.tmp")
        with temporary.open("xb") as handle:
            np.savez_compressed(handle, **trajectory)
        temporary.replace(destination)
        print(f"[collect_heldout] world {self.world_seed}: {len(actions)} steps", flush=True)
        self.frames = []
        self.transitions = []

    def close(self):
        self.env.close()


def validate_trajectory(data):
    """Validate the file contract, including time alignment and complete event labels."""
    steps = len(data["action"])
    if int(data["schema_version"]) != SCHEMA_VERSION:
        raise ValueError("unsupported trajectory schema_version")
    if steps == 0 or data["image"].shape != (steps + 1, 64, 64, 3):
        raise ValueError("image must contain an initial frame and one frame per action")
    shapes = {
        "action": ((steps,), np.int32),
        "reward": ((steps,), np.float32),
        "image": ((steps + 1, 64, 64, 3), np.uint8),
        "is_first": ((steps + 1,), bool),
        "is_terminal": ((steps,), bool),
        "is_truncated": ((steps,), bool),
        "unlock": ((steps,), np.int16),
        "unlock_mask": ((steps, len(ACHIEVEMENTS)), bool),
    }
    for key, (shape, dtype) in shapes.items():
        if data[key].shape != shape or data[key].dtype != np.dtype(dtype):
            raise ValueError(f"{key}: expected {shape} {np.dtype(dtype)}")
    if not data["is_first"][0] or data["is_first"][1:].any():
        raise ValueError("is_first must mark only the initial frame")
    done = data["is_terminal"] | data["is_truncated"]
    if not done[-1] or done[:-1].any():
        raise ValueError("an episode must end exactly on its final transition")
    if (data["is_terminal"] & data["is_truncated"]).any():
        raise ValueError("true termination and the time limit must be distinct")
    if not np.isfinite(data["reward"]).all():
        raise ValueError("rewards must be finite")
    if ((data["action"] < 0) | (data["action"] >= N_ACTIONS)).any():
        raise ValueError("action is outside Crafter's action space")
    if int(data["world_seed"]) not in HELDOUT_SEEDS or str(data["split"]) != "heldout":
        raise ValueError("trajectory must belong to the fixed held-out world pool")
    if list(data["achievement_names"]) != list(ACHIEVEMENTS):
        raise ValueError("achievement order differs from crafter.constants.achievements")
    if (data["unlock_mask"].sum(axis=0) > 1).any():
        raise ValueError("an achievement can be first unlocked only once per episode")
    counts = data["unlock_mask"].sum(axis=1)
    expected = np.full(steps, -1, np.int16)
    single = counts == 1
    expected[single] = data["unlock_mask"][single].argmax(axis=1)
    expected[counts > 1] = -2
    if not np.array_equal(data["unlock"], expected):
        raise ValueError("unlock does not match unlock_mask")


def collect(adapter, env_cfg, settings, output_dir, env_fn=make_env):
    """Run the existing harness with recording environments and close every environment."""
    recorders = []

    def make_recorder(cfg, split):
        recorder = RecordingEnv(env_fn(cfg, split), output_dir)
        recorders.append(recorder)
        return recorder

    try:
        return evaluate(
            adapter, env_cfg, settings["split"], settings["n_episodes"],
            settings["rng_seed"], n_envs=settings["n_envs"], env_fn=make_recorder,
        )
    finally:
        for recorder in recorders:
            recorder.close()


def checkpoint_paths(cfg, seed, step):
    """Locate an explicit checkpoint and check the saved environment-step count."""
    source = REPO_ROOT / "runs" / cfg["exp"] / cfg["method"] / f"seed{seed}"
    if "algo" in cfg:
        checkpoint = source / "ckpt" / f"step_{step}.zip"
        weights, info = checkpoint, checkpoint.with_suffix(".json")
        required = (weights, info)
    else:
        checkpoint = source / "ckpt_steps" / f"step_{step}"
        weights, info = checkpoint / "agent.pkl", checkpoint / "info.json"
        required = (weights, info, checkpoint / "done")
    for path in required:
        if not path.is_file():
            raise ValueError(f"missing complete step checkpoint: {path}")
    if json.loads(info.read_text())["env_steps"] != step:
        raise ValueError("checkpoint info does not match checkpoint_step")
    return checkpoint, weights


def load_dreamer_agent(cfg, seed, checkpoint, logdir, overrides=None):
    """Reuse the evaluation loader without loading training replay or saving weights."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from wm_eval import build_config
    from train_dreamer import make_crafter_env
    import elements

    dreamer_main, config = build_config(cfg, seed, str(logdir))
    if overrides:
        # This supported JAX wrapper option is absent from upstream configs.yaml.
        updates = dict(overrides)
        if "jax.precompile" in updates and "jax.precompile" not in config:
            config = elements.Config({**config.flat, "jax.precompile": updates.pop("jax.precompile")})
        config = config.update(updates)
    dreamer_main.make_env = partial(make_crafter_env, cfg["env"], None, "train")
    agent = dreamer_main.make_agent(config)
    elements.checkpoint.load(str(checkpoint), dict(agent=agent.load))
    return agent


def load_adapter(cfg, seed, checkpoint, output_dir, settings):
    """Keep torch and JAX imports in their respective environments."""
    if "algo" in cfg:
        import torch
        from stable_baselines3 import DQN, PPO
        from sb3_contrib import RecurrentPPO
        from rlproj.adapters.sb3 import SB3Adapter

        torch.set_num_threads(1)
        algorithm = {"PPO": PPO, "RecurrentPPO": RecurrentPPO, "DQN": DQN}[cfg["algo"]]
        ev = cfg["eval"]
        model = algorithm.load(str(checkpoint), device=ev.get("device", "cpu"))
        return SB3Adapter(model, policy=ev["policy"], epsilon=ev.get("epsilon", 0.05),
                          recurrent=cfg["algo"] == "RecurrentPPO")
    from rlproj.adapters.dreamer import DreamerAdapter

    platform = settings.get("jax_platform", cfg["dreamer_flags"].get("jax.platform", "cpu"))
    agent = load_dreamer_agent(cfg, seed, checkpoint, output_dir / "agent",
                               {"jax.platform": platform})
    return DreamerAdapter(agent)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Collection YAML, containing run_config")
    parser.add_argument("--seed", required=True, type=int, help="Independent training run seed")
    parser.add_argument("--output-dir", type=Path, help="Fresh local directory (default under runs/)")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    settings = load_config(args.config)
    for key in ("checkpoint_step", "n_episodes", "n_envs"):
        if type(settings[key]) is not int or settings[key] < 1:
            parser.error(f"{key} must be a positive integer")
    if settings["split"] != "heldout" or settings["n_episodes"] > len(HELDOUT_SEEDS):
        parser.error("collect 1–100 episodes on split=heldout, each world once")
    if type(settings["rng_seed"]) is not int or settings["rng_seed"] < 0:
        parser.error("rng_seed must be a nonnegative integer")
    run_config_path = REPO_ROOT / settings["run_config"]
    cfg = load_config(run_config_path)
    try:
        checkpoint, weights = checkpoint_paths(cfg, args.seed, settings["checkpoint_step"])
    except ValueError as error:
        parser.error(str(error))
    output_dir = args.output_dir or (
        REPO_ROOT / "runs" / settings["exp"] / cfg["method"] / f"seed{args.seed}"
        / f"step_{settings['checkpoint_step']}"
    )
    output_dir = output_dir.resolve()
    if output_dir.exists():
        parser.error(f"output directory already exists: {output_dir}")

    if "algo" in cfg:
        device, policy = cfg["eval"].get("device", "cpu"), cfg["eval"]["policy"]
    else:
        platform = settings.get("jax_platform", cfg["dreamer_flags"].get("jax.platform", "cpu"))
        device, policy = f"{platform} (jax)", "eval"
    meta = RunMeta(settings, config_path=args.config, device=device)
    meta.data.update(
        seed=args.seed, run_config=cfg, run_config_path=str(run_config_path),
        checkpoint=str(checkpoint), ckpt_env_steps=settings["checkpoint_step"],
        schema_version=SCHEMA_VERSION,
        world_seeds=eval_world_seeds("heldout", settings["n_episodes"], settings["rng_seed"]),
        action_alignment="action[i] takes image[i] to image[i+1] and produces reward[i]",
        achievement_names=list(ACHIEVEMENTS), policy_mode=policy,
    )
    with weights.open("rb") as handle:
        meta.data["checkpoint_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    output_dir.mkdir(parents=True)
    meta.finish(output_dir / "meta.json", status="started")
    try:
        adapter = load_adapter(cfg, args.seed, checkpoint, output_dir, settings)
        started = time.perf_counter()
        episodes = collect(adapter, cfg["env"], settings, output_dir)
        collection_s = round(time.perf_counter() - started, 2)
        rows = summarize(
            episodes, cfg["env"], exp=settings["exp"], method=cfg["method"], seed=args.seed,
            ckpt_env_steps=settings["checkpoint_step"], wall_clock_s=collection_s,
        )
        write_rows(output_dir / "eval.csv", rows, "eval")
        write_rows(output_dir / "eval_episodes.csv", episodes, list(episodes[0]))
        meta.finish(output_dir / "meta.json", status="complete", n_completed=len(episodes),
                    collection_wall_clock_s=collection_s)
    except BaseException as error:
        meta.finish(
            output_dir / "meta.json", status="failed",
            error=f"{type(error).__name__}: {error}", n_completed=len(list(output_dir.glob("*.npz"))),
        )
        raise
    print(f"[collect_heldout] wrote {len(episodes)} games to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
