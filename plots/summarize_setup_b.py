"""Rebuild the setup B summaries from shared evaluation CSVs and small timing records."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlproj.eval.metrics import area_under_curve

OUT = ROOT / "results/analysis/setup_b"
SPLITS = ("train", "heldout")


def read(directory, filename):
    return json.loads((directory / filename).read_text())


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / name
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(target)


def observations(directory):
    groups = defaultdict(list)
    with (directory / "eval_episodes.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = (row["split"], int(row["ckpt_env_steps"]))
            groups[key].append((int(row["world_seed"]), int(row["first_place_table"]) >= 0))
    return groups


def rates(groups, key):
    episodes = groups[key]
    assert len(episodes) == 50
    return mean(success for _, success in episodes)


def process_times(directory):
    """Training and shared evaluation elapsed time, including each process's setup."""
    verified = read(directory, "verified.json")
    phases = [read(directory, f"{phase}_process.json") for phase in ("train", "eval")]
    if not verified["evaluated"] or any(p["config_sha256"] != verified["config_sha256"] for p in phases):
        raise ValueError(f"Unverified process timing for {directory}")
    train, evaluation = (float(p["elapsed_seconds"]) for p in phases)
    if not all(math.isfinite(s) and s > 0 for s in (train, evaluation)):
        raise ValueError(f"Invalid process duration for {directory}")
    return train, evaluation


def t35a():
    rows, endpoints = [], []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for split, ax in zip(SPLITS, axes):
        curves = {"R12 · weight 0.3": [], "T35a · weight 0": []}
        deltas = []
        for seed in range(3):
            ref = ROOT / f"results/ablation_sparse_cuda_250k/dreamerv3_r128/seed{seed}"
            intervention = ROOT / f"results/t35a_repval_zero_cuda_250k/dreamerv3_r128/seed{seed}"
            evidence = read(intervention, "timing.json")
            assert evidence["checkpoints_evaluated"] == 26 and evidence["evaluation_episodes"] == 2600
            control, changed = observations(ref), observations(intervention)
            steps = list(range(0, 250001, 10000))
            paired = []
            for groups in (control, changed):
                paired.append([rates(groups, (split, step)) for step in steps])
            for step in steps:
                key = split, step
                assert [i for i, _ in control[key]] == [i for i, _ in changed[key]]
            for key, values in zip(curves, paired):
                curves[key].append(values)
            c, z = paired
            delta = z[-1] - c[-1]
            deltas.append(delta)
            rows.append(dict(seed=seed, split=split, control_250k=c[-1], zero_250k=z[-1],
                zero_minus_control=delta, control_final_two=mean(c[-2:]), zero_final_two=mean(z[-2:]),
                control_auc=area_under_curve(steps, c), zero_auc=area_under_curve(steps, z),
                train_s=evidence["train_process_wall_seconds"], eval_s=evidence["eval_process_wall_seconds"]))
        for (label, seed_curves), color in zip(curves.items(), ("#236cb0", "#cb6330")):
            for values in seed_curves:
                ax.plot([s / 1000 for s in steps], values, color=color, alpha=.23, lw=.9)
            ax.plot([s / 1000 for s in steps], list(map(mean, zip(*seed_curves))), color=color, label=label, lw=2)
        subset = [r for r in rows if r["split"] == split]
        endpoints.append(dict(split=split, control_mean=mean(r["control_250k"] for r in subset),
            zero_mean=mean(r["zero_250k"] for r in subset), paired_delta_mean=mean(deltas),
            paired_delta_sample_sd=stdev(deltas)))
        ax.set(title=split, xlabel="Environment steps (thousands)", ylim=(-.02, 1.02))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.22)
    axes[0].set_ylabel("Place-table success")
    axes[0].legend()
    fig.suptitle("Replay-value loss weight on the sparse task · 3 paired seeds")
    fig.savefig(ROOT / "figures/t35a_repval.png", dpi=160)
    plt.close(fig)
    write("t35a_paired.csv", rows)
    write("t35a_summary.csv", endpoints)


def t37():
    rows = []
    for method in ("ppo_cnn", "ppo_lstm", "dqn", "dqn_nstep3", "dreamerv3_size12m_r128"):
        directory = ROOT / f"results/t37_setup_b_50k/{method}/seed0"
        verified = read(directory, "verified.json")
        assert 50000 in verified["checkpoints"]
        meta = read(directory, "meta.json")
        process = read(directory, "train_process.json")
        elapsed = process["elapsed_seconds"]
        window = process["checkpoint_seconds"]
        measured = window["50000"] - window["10000"]
        steps = meta.get("env_steps", max(verified["checkpoints"]))
        if measured <= 0 or measured >= elapsed or verified["evaluated"]:
            raise ValueError(f"Invalid timing record: {directory}")
        rows.append(dict(method=method, seed=0, nominal_steps=50000, steps_reported=steps,
            train_process_s=elapsed, window_10k_to_50k_s=measured, steady_s_per_10k=measured / 4,
            steady_steps_per_second=40000 / measured, warmup_s=meta.get("warmup_s", "")))
    write("t37_timing.csv", rows)


def t39b():
    pools = (1, 10, 50, 500)
    rows, summaries = [], []
    reference_maps = None
    for pool in pools:
        for seed in range(3):
            d = ROOT / f"results/t39b_setup_b_500k/dreamerv3_size12m_pool{pool}/seed{seed}"
            assert read(d, "verified.json")["evaluated"]
            groups = observations(d)
            ids = [w for w, _ in groups["heldout", 500000]]
            if reference_maps is None:
                reference_maps = ids
            assert ids == reference_maps
            train_s, eval_s = process_times(d)
            result = dict(pool=pool, seed=seed, train_s=train_s, eval_s=eval_s)
            for split in SPLITS:
                result[split] = mean(rates(groups, (split, s)) for s in (490000, 500000))
                result[split + "_500k"] = rates(groups, (split, 500000))
            result["gap"] = result["train"] - result["heldout"]
            rows.append(result)
        batch = [r for r in rows if r["pool"] == pool]
        summary = dict(pool=pool)
        for k in ("train", "heldout", "gap"):
            summary[k + "_mean"] = mean(r[k] for r in batch)
            summary[k + "_sample_sd"] = stdev(r[k] for r in batch)
        summary["total_train_s"] = sum(r["train_s"] for r in batch)
        summary["total_eval_s"] = sum(r["eval_s"] for r in batch)
        summaries.append(summary)
    write("t39b_seeds.csv", rows)
    write("t39b_worlds.csv", summaries)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for split, color in zip(SPLITS, ("#236cb0", "#cb6330")):
        left.errorbar(range(len(pools)), [r[split + "_mean"] for r in summaries],
                      yerr=[r[split + "_sample_sd"] for r in summaries], color=color,
                      marker="o", capsize=3, label=split)
    left.set(title="Final two checkpoints · mean ± seed SD", ylabel="Place-table success")
    left.legend()
    for seed in range(3):
        right.plot(range(len(pools)), [r["gap"] for r in rows if r["seed"] == seed],
                   marker="o", label=f"Seed {seed}")
    right.set(title="Generalization gap", ylabel="Training minus held-out success")
    right.axhline(0, color="grey", lw=.7)
    right.legend()
    for ax in (left, right):
        ax.set_xticks(range(len(pools)), list(map(str, pools)))
        ax.set_xlabel("Number of training worlds")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
    fig.suptitle("DreamerV3 size12m · 500k · setup B")
    fig.savefig(ROOT / "figures/t39b_worlds.png", dpi=160)
    plt.close(fig)


def t40():
    rows = []
    for seed in range(3):
        dream = ROOT / f"results/t39b_setup_b_500k/dreamerv3_size12m_pool50/seed{seed}"
        ppo = ROOT / f"results/t40_setup_b_walltime/ppo_cnn/seed{seed}"
        secs, dreamer_eval_s = process_times(dream)
        ppo_secs, ppo_eval_s = process_times(ppo)
        assert read(ppo, "verified.json")["evaluated"] and read(dream, "verified.json")["evaluated"]
        ppo_meta = read(ppo, "meta.json")
        assert math.isclose(secs, ppo_meta["budget_seconds"])
        a, b = observations(dream), observations(ppo)
        last = max(s for _, s in b)
        for split in SPLITS:
            assert [w for w, _ in a[split, 500000]] == [w for w, _ in b[split, last]]
            rows.append(dict(seed=seed, split=split, dreamer_steps=500000, ppo_steps=last,
                ppo_optimized_steps=ppo_meta["optimized_env_steps"],
                dreamer_train_s=secs, ppo_train_s=ppo_secs, time_difference_s=ppo_secs - secs,
                dreamer_eval_s=dreamer_eval_s, ppo_eval_s=ppo_eval_s,
                dreamer_success=rates(a, (split, 500000)), ppo_success=rates(b, (split, last))))
    write("t40_walltime.csv", rows)
    summaries = []
    for split in SPLITS:
        batch = [r for r in rows if r["split"] == split]
        differences = [r["ppo_success"] - r["dreamer_success"] for r in batch]
        summaries.append(dict(split=split, ppo_mean=mean(r["ppo_success"] for r in batch),
            dreamer_mean=mean(r["dreamer_success"] for r in batch),
            paired_difference=mean(differences), paired_difference_sd=stdev(differences)))
    write("t40_summary.csv", summaries)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True, layout="constrained")
    for ax, split, summary in zip(axes, SPLITS, summaries):
        batch = [r for r in rows if r["split"] == split]
        for index, r in enumerate(batch):
            ax.plot([0, 1], [r["dreamer_success"], r["ppo_success"]], marker="o",
                    color=("#236cb0", "#cb6330", "#159175")[index], lw=1.6,
                    label=f"Seed {r['seed']}")
        means = [summary["dreamer_mean"], summary["ppo_mean"]]
        ax.plot([0, 1], means, color="#20212a", ls="--", marker="D", label="Mean", lw=2)
        for x, y in enumerate(means):
            ax.text(x + (.08 if x else - .08), y, f"{y:.1%}", va="center",
                    ha="left" if x else "right", weight="bold")
        ax.set_xticks([0, 1], ["DreamerV3 size12m", "PPO"])
        ax.set(title="Training worlds" if split == "train" else "Unseen worlds",
               xlim=(-.52, 1.52), ylim=(.55, 1.05))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Place-table success at the time limit")
    axes[0].legend(loc="lower center", ncol=2)
    fig.suptitle("Matched training time on setup B  ·  50 worlds  ·  about 3 h per seed")
    fig.savefig(ROOT / "figures/t40_walltime.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    t35a()
    t37()
    t39b()
    t40()
