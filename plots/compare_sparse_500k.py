"""Audit Sparse policy results and plot matched-budget Crafter comparisons.

Run with `venv_baseline/bin/python plots/compare_sparse_500k.py` after all seeds
finish the shared evaluation. Only derived figures and a summary CSV are written.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plots.plot_learning_curves import METHODS, SURFACE, draw, read_csv, style
from rlproj.envs.crafter_task import split_pool
from rlproj.eval.harness import eval_world_seeds
from rlproj.eval.metrics import area_under_curve

EXP = "ablation_sparse_sb3_cuda_500k"
OUT = ROOT / "results" / EXP
SPARSE = {
    "dreamerv3": "ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128",
    "ppo_cnn": f"{EXP}/ppo_cnn",
    "ppo_lstm": f"{EXP}/ppo_lstm",
    "dqn_nstep3": f"{EXP}/dqn_nstep3",
}
STANDARD = {
    "dreamerv3": "haozhe_stage2/dreamerv3_size12m_r128_crafter_500k",
    "ppo_cnn": "haozhe_stage2/ppo_cnn_500k",
    "ppo_lstm": "main_500k/ppo_lstm",
    "dqn_nstep3": "main_500k/dqn_nstep3",
}
NAMES = {"dreamerv3": "DreamerV3 size12m", "ppo_cnn": "PPO CNN",
         "ppo_lstm": "PPO-LSTM", "dqn_nstep3": "DQN 3-step"}
COLORS = {method: METHODS[method][1] for method in NAMES}
COLORS["dreamerv3"] = METHODS["dreamerv3_r128"][1]
# Match the Standard learning-curve slide when the two slides are shown in sequence.
PRESENTATION_COLORS = {
    "dreamerv3": "#008467", "ppo_cnn": "#2166ac", "ppo_lstm": "#ce6726", "dqn_nstep3": "#765aa0",
}
SPLITS = ("train", "heldout")
SEEDS = (0, 1, 2)
FULL_GRID = tuple(range(0, 500_001, 10_000))
STANDARD_DREAMER_GRID = tuple(range(250_000, 500_001, 10_000))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_seed(directory, seed, reward_mode, steps):
    """Recount worktable placements and compare them with the shared eval table."""
    config = json.loads((directory / "eval_meta.json").read_text())["config"]
    env = config["env"]
    require(env["target"] == "place_table" and env["length"] == 10_000
            and env["reward_mode"] == reward_mode, f"Task mismatch: {directory}")
    eval_config = config["eval"]
    require(eval_config["n_episodes"] == 50 and eval_config["rng_seed"] == 1234
            and tuple(eval_config["splits"]) == SPLITS, f"Evaluation config mismatch: {directory}")
    groups = defaultdict(list)
    for row in read_csv(directory / "eval_episodes.csv"):
        groups[int(row["ckpt_env_steps"]), row["split"]].append(row)
    require(set(groups) >= {(step, split) for step in steps for split in SPLITS},
            f"Missing episode data: {directory}")
    aggregates = {}
    for row in read_csv(directory / "eval.csv"):
        if row["target"] != "place_table":
            continue
        key = int(row["ckpt_env_steps"]), row["split"]
        require(key not in aggregates and int(row["seed"]) == seed
                and int(row["n_episodes"]) == 50 and row["reward_mode"] == reward_mode,
                f"Unexpected summary row: {directory} {key}")
        aggregates[key] = float(row["success_rate"])
    counts = {}
    for split in SPLITS:
        require(split_pool(env, split) == split_pool({}, split), f"Map pool mismatch: {directory}")
        expected_maps = eval_world_seeds(split, 50, 1234)
        counts[split] = []
        for step in steps:
            episodes = sorted(groups[step, split], key=lambda row: int(row["episode"]))
            require([int(row["episode"]) for row in episodes] == list(range(50))
                    and [int(row["world_seed"]) for row in episodes] == expected_maps,
                    f"Wrong evaluation games: {directory} {step} {split}")
            success = [int(row["first_place_table"]) >= 0 for row in episodes]
            if reward_mode == "sparse":
                require(all(float(row["return"]) == won
                            and (not won or (row["terminated"] == "True"
                                 and row["first_place_table"] == row["length"]))
                            for row, won in zip(episodes, success)),
                        f"Sparse reward or termination mismatch: {directory} {step} {split}")
            count = sum(success)
            require(aggregates[step, split] == count / 50,
                    f"Summary differs from episode counts: {directory} {step} {split}")
            counts[split].append(count)
    return counts


def load_run(relative, reward_mode, steps):
    directory = ROOT / "results" / relative
    seeds = [audit_seed(directory / f"seed{seed}", seed, reward_mode, steps) for seed in SEEDS]
    return {split: np.array([row[split] for row in seeds]) for split in SPLITS}


def first_three_at_threshold(steps, series, threshold):
    """First of three consecutive observed checkpoints at or above the threshold."""
    return next((steps[i] for i in range(len(series) - 2)
                 if min(series[i:i + 3]) >= threshold), None)


def summary_rows(method, reward, source, steps, counts):
    for seed in (*SEEDS, "all"):
        rows = slice(seed, seed + 1) if isinstance(seed, int) else slice(None)
        train, heldout = counts["train"][rows], counts["heldout"][rows]
        mean_heldout = heldout.mean(axis=0) / 50
        train_final = int(train[:, -2:].sum())
        heldout_final = int(heldout[:, -2:].sum())
        total_final = heldout.shape[0] * 2 * 50
        yield {
            "method": NAMES[method],
            "reward": reward,
            "seed": seed,
            "source": f"results/{source}",
            "first_eval_step": steps[0],
            **{f"heldout_{step // 1000}k": round(float(mean_heldout[steps.index(step)]), 6)
               if step in steps else None for step in (100_000, 150_000, 200_000, 250_000, 500_000)},
            "heldout_auc_0_500k": round(area_under_curve(steps, mean_heldout), 6)
            if steps == FULL_GRID else None,
            "heldout_first_3_checkpoints_at_half": first_three_at_threshold(steps, mean_heldout, 0.5)
            if steps == FULL_GRID else None,
            "train_final_successes": train_final,
            "heldout_final_successes": heldout_final,
            "final_episodes_per_split": total_final,
            "train_final": round(train_final / total_final, 6),
            "heldout_final": round(heldout_final / total_final, 6),
            "train_minus_heldout_final": round((train_final - heldout_final) / total_final, 6),
        }


def style_success(ax, title):
    style(ax, title, "Worktable success")
    ax.set_xlabel("Training environment steps")
    ax.set_xlim(0, 500_000)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def plot_sparse(sparse):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), facecolor=SURFACE, sharey=True)
    for ax, split, title in zip(axes, SPLITS, ("Training maps", "Held-out maps")):
        style_success(ax, title)
        for method, counts in sparse.items():
            draw(ax, FULL_GRID, counts[split] / 50, COLORS[method], "-", NAMES[method])
    fig.suptitle("Sparse reward in Crafter: worktable success by method", fontsize=14)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.095, 1, 0.93))
    fig.savefig(ROOT / "figures/sparse_500k_learning_curves.png", dpi=180, facecolor=SURFACE)
    plt.close(fig)


def plot_reward_settings(sparse, standard):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), facecolor=SURFACE, sharex=True, sharey=True)
    for ax, method in zip(axes.flat, NAMES):
        style_success(ax, NAMES[method])
        steps, counts = standard[method]
        draw(ax, steps, counts["heldout"] / 50, "#2a78d6", "--", "Standard reward")
        draw(ax, FULL_GRID, sparse[method]["heldout"] / 50, "#eb6834", "-", "Sparse reward")
        if method == "dreamerv3":
            ax.text(15_000, 0.92, "Three-seed Standard data start at 250k",
                    fontsize=8, color="#52514e")
    fig.suptitle("Standard and Sparse reward settings on held-out maps", fontsize=14)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(ROOT / "figures/standard_vs_sparse_500k.png", dpi=180, facecolor=SURFACE)
    plt.close(fig)


def plot_heldout_panels(sparse, standard):
    """Use the same method colors in the presentation and the report."""
    for settings, output, dimensions in (
        (("Sparse",), "sparse_500k_heldout.png", (7.0, 3.15)),
        (("Standard", "Sparse"), "standard_sparse_heldout_curves.png", (10.8, 4.05)),
    ):
        fig, axes = plt.subplots(1, len(settings), figsize=dimensions, facecolor=SURFACE,
                                 sharey=True, squeeze=False)
        colors = PRESENTATION_COLORS if len(settings) == 1 else COLORS
        for ax, setting in zip(axes[0], settings):
            style_success(ax, "Held-out maps" if len(settings) == 1 else f"{setting} reward")
            for method in NAMES:
                grid, counts = (FULL_GRID, sparse[method]) if setting == "Sparse" else standard[method]
                draw(ax, grid, counts["heldout"] / 50, colors[method], "-", NAMES[method])
            if setting == "Sparse" and len(settings) == 1:
                ax.axhline(0.5, color="#737b86", linewidth=1, linestyle=":", zorder=0)
            ax.set_xticks(range(0, 500_001, 100_000), ["0", "100k", "200k", "300k", "400k", "500k"])
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4,
                   frameon=False, fontsize=8.5)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        fig.savefig(ROOT / "figures" / output, dpi=200, facecolor=SURFACE)
        plt.close(fig)


def plot_sparse_presentation(sparse):
    """Show the early held-out comparison, using the already completed 500k runs."""
    end_step = 250_000
    steps = FULL_GRID[:FULL_GRID.index(end_step) + 1]
    fig, ax = plt.subplots(figsize=(7.5, 3.18), facecolor=SURFACE)
    style_success(ax, "Sparse reward on held-out maps")
    ax.set_xlim(0, end_step)
    ax.set_xticks(range(0, end_step + 1, 50_000), ["0", "50k", "100k", "150k", "200k", "250k"])
    for method in ("dreamerv3", "ppo_cnn"):
        color = PRESENTATION_COLORS[method]
        success = sparse[method]["heldout"][:, :len(steps)] / 50
        draw(ax, steps, success, color, "-", NAMES[method])
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2,
               frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(ROOT / "figures/sparse_250k_heldout.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    sparse, standard, summary = {}, {}, []
    for method in NAMES:
        sparse[method] = load_run(SPARSE[method], "sparse", FULL_GRID)
        steps = STANDARD_DREAMER_GRID if method == "dreamerv3" else FULL_GRID
        counts = load_run(STANDARD[method], "crafter", steps)
        standard[method] = steps, counts
        summary.extend(summary_rows(method, "Sparse", SPARSE[method], FULL_GRID, sparse[method]))
        summary.extend(summary_rows(method, "Standard", STANDARD[method], steps, counts))
    with (OUT / "comparison_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    plot_sparse(sparse)
    plot_reward_settings(sparse, standard)
    plot_heldout_panels(sparse, standard)
    plot_sparse_presentation(sparse)


if __name__ == "__main__":
    main()
