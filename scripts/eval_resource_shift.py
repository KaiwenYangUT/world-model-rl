"""Replay T45 with the frozen tree swaps and the shared Crafter harness.

Run with --validate to check all maps without weights. For inference pass --seed 0
(or 1, 2) and point --runs at the directory containing t39b_setup_b_500k/.
The archived evaluations stay untouched. New results default to runs/ for comparison.
"""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

from wm_eval import build_config
from train_dreamer import make_crafter_env
from rlproj.adapters.dreamer import DreamerAdapter
from rlproj.envs.crafter_task import CrafterTask
from rlproj.eval.checkpoints import read_rows
from rlproj.eval.harness import eval_world_seeds, evaluate, summarize
from rlproj.utils.config import load_config
from rlproj.utils.csvlog import write_rows
from rlproj.utils.meta import RunMeta

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/crafter_shift_dec16.yaml"
LAYOUTS = ROOT / "results/analysis/setup_b/t45_layouts.json"


class FixedMap(CrafterTask):
    """One episode per slot. The saved moves specify both ends of each tree/grass swap."""

    def __init__(self, layout, shifted):
        super().__init__(seed_pool=[layout["world_seed"]])
        self.layout = layout
        self.shifted = shifted
        self.requested = None

    def reset(self, *, seed=None, options=None):
        assert self.requested is None
        self.requested = options["world_seed"]
        image, info = super().reset(seed=seed, options={"world_seed": self.layout["world_seed"]})
        assert hashlib.sha256(image.tobytes()).hexdigest() == self.layout["base"]
        if self.shifted:
            world = self._env._world
            for src, dst in self.layout["moves"]:
                assert world[tuple(src)] == ("tree", None) and world[tuple(dst)] == ("grass", None)
                world[tuple(src)] = "grass"
                world[tuple(dst)] = "tree"
            image = self._env._obs()
            assert hashlib.sha256(image.tobytes()).hexdigest() == self.layout["shifted"]
        return image, info


class PairedPolicy(DreamerAdapter):
    def __init__(self, agent, offset):
        super().__init__(agent)
        self.offset = offset

    def reset(self, n, seed):
        super().reset(n, seed)
        with self.agent.n_actions.lock:
            self.agent.n_actions.value = self.offset


def paired(agent, env, spec, layouts):
    """Keep batch size, slot, policy counter and layout identical within each pair."""
    size = spec["paired_waves"]
    wave = 0
    batches = {}
    for exposed, labels in [(True, ("original", "shifted")), (False, ("control_a", "control_b"))]:
        subset = [r for r in layouts if bool(r["visible"]) == exposed]
        for start in range(0, len(subset), size):
            group = subset[start:start + size]
            offset = wave * (env["length"] + 1)
            for label in labels:
                slots = [FixedMap(r, label == labels[1]) for r in group]
                pending = iter(slots)
                rows = evaluate(PairedPolicy(agent, offset), env, spec["split"], len(group),
                                spec["baseline_eval"]["rng_seed"], n_envs=size,
                                env_fn=lambda cfg, split: next(pending))
                # The harness records its proposed seed. Retain it separately from the
                # actual fixed layout used by reset. No slot is reused in a batch.
                assert len(rows) == len(group)
                for i, (slot, row) in enumerate(zip(slots, rows)):
                    assert row["episode"] == i and row["world_seed"] == slot.requested
                    row.update(episode=start + i, wave=wave, slot=i, action_counter_start=offset,
                               harness_default_seed=slot.requested, world_seed=slot.world_seed)
                batches.setdefault(label, []).extend(rows)
            wave += 1
    assert batches["control_a"] == batches["control_b"]
    return {key: batches[key] for key in ("original", "shifted")}


def score(args, spec, layouts):
    import elements

    import jax

    if jax.devices()[0].platform not in ("cuda", "gpu"):
        raise RuntimeError("Use the T39b CUDA environment for checkpoint evaluation")
    agent = None
    ev, seed = spec["baseline_eval"], args.seed
    for pool in spec["pools"]:
        cfg = load_config(ROOT / f"configs/t39b_size12m_pool{pool}_500k.yaml")
        env = cfg["env"]
        assert cfg["exp"] == spec["source"] and cfg["eval"] == ev
        assert env == dict(target="place_table", reward_mode="crafter", length=10000, train_pool=pool)
        rel = Path(cfg["exp"]) / cfg["method"] / f"seed{seed}"
        ref = ROOT / "results" / rel
        assert json.loads((ref / "eval_meta.json").read_text())["config"] == cfg
        gold = read_rows(ref / "eval_episodes.csv")
        if agent is None:
            flags = cfg["dreamer_flags"]
            logdir = args.out / f"logs/seed{seed}"
            logdir.mkdir(parents=True, exist_ok=True)
            main, config = build_config(cfg, seed, str(logdir))
            main.make_env = partial(make_crafter_env, env, None, "train")
            agent = main.make_agent(config)
        assert cfg["dreamer_flags"] == flags
        archive = ROOT / "results" / spec["experiment"] / f"{cfg['method']}_original" / f"seed{seed}"
        archived = json.loads((archive / "meta.json").read_text())
        expected_hashes = {r["ckpt_env_steps"]: r["agent_sha256"] for r in archived["checkpoints"]}
        meta = RunMeta(spec, str(CONFIG), "cuda (jax)")
        records, hashes = {}, {}
        for step in spec["steps"]:
            ckpt = args.runs / rel / "ckpt_steps" / f"step_{step}"
            info = json.loads((ckpt / "info.json").read_text())
            assert info["env_steps"] == step and (ckpt / "done").is_file()
            hashes[step] = hashlib.sha256((ckpt / "agent.pkl").read_bytes()).hexdigest()
            assert hashes[step] == expected_hashes[step], f"Unexpected weights at {ckpt}"
            elements.checkpoint.load(str(ckpt), dict(agent=agent.load))
            replay = evaluate(DreamerAdapter(agent), env, spec["split"], ev["n_episodes"],
                              ev["rng_seed"], n_envs=ev["n_envs"])
            expected = [r for r in gold if int(r["ckpt_env_steps"]) == step and r["split"] == spec["split"]]
            assert [dict(ckpt_env_steps=str(step), **{k: str(v) for k, v in r.items()})
                    for r in replay] == expected, "T39b reproduction mismatch"
            records[step] = info["wall_clock_s"], paired(agent, env, spec, layouts)
        for arm in ("original", "shifted"):
            method = f"{cfg['method']}_{arm}"
            dest = args.out / spec["experiment"] / method / f"seed{seed}"
            dest.mkdir(parents=True, exist_ok=False)
            summaries, episodes = [], []
            for step, (wall, batches) in sorted(records.items()):
                summaries.extend(summarize(batches[arm], env, spec["experiment"], method, seed, step, wall))
                episodes.extend(dict(ckpt_env_steps=step, **r) for r in batches[arm])
            write_rows(dest / "eval.csv", summaries, "eval")
            write_rows(dest / "eval_episodes.csv", episodes, list(episodes[0]))
            meta.data["method"] = method
            if arm == "original":
                meta.finish(dest / "meta.json", seed=seed, source_config=cfg, agent_sha256=hashes,
                            timing_scope="Joint replay, controls and both arms per pool and seed")
            else:
                meta.write(dest / "meta.json")
            reference = ROOT / "results" / spec["experiment"] / method / f"seed{seed}"
            for name in ("eval.csv", "eval_episodes.csv"):
                if read_rows(dest / name) != read_rows(reference / name):
                    raise ValueError(f"Re-evaluation differs from {reference / name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--seed", type=int, choices=range(3))
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/shift_recheck")
    args = parser.parse_args()
    spec = load_config(CONFIG)
    ev = spec["baseline_eval"]
    maps = json.loads(LAYOUTS.read_text())
    worlds = eval_world_seeds(spec["split"], ev["n_episodes"], ev["rng_seed"])
    layouts = [maps[str(s)] for s in worlds]
    assert sum(bool(r["visible"]) for r in layouts) == spec["visible_n"]
    assert len(layouts) == spec["visible_n"] + spec["negative_n"]
    for world, record in zip(worlds, layouts):
        assert record["world_seed"] == world and len(record["moves"]) == record["visible"]
        task = FixedMap(record, True)
        task.reset(options={"world_seed": world})
        task.close()
    print(f"Verified {len(layouts)} original and relocated frames.")
    if not args.validate:
        score(args, spec, layouts)


if __name__ == "__main__":
    main()
