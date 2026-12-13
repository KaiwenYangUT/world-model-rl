"""T36. Shared-harness place_table curves and normalized trapezoidal AUC for R1–R30."""
import csv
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

# In the order of the README inventory. Each tuple gives label, results path, budget in k.
RUNS = [
    ("PPO", "main/ppo_cnn", 250), ("PPO-LSTM", "main/ppo_lstm", 250),
    ("DQN", "main/dqn", 250), ("DQN 3-step", "main/dqn_nstep3", 250),
    ("PPO", "budget1m/ppo_cnn", 1000), ("PPO sparse", "ablation_sparse/ppo_cnn", 250),
    ("1m r32", "main/dreamerv3", 100), ("1m r64", "main/dreamerv3_r64", 100),
    ("1m r128", "main/dreamerv3_r128", 100),
    ("1m sparse", "ablation_sparse/dreamerv3_r128", 100),
    ("1m standard", "standard_cuda_250k/dreamerv3_r128", 250),
    ("1m sparse", "ablation_sparse_cuda_250k/dreamerv3_r128", 250),
    ("12m standard", "haozhe_stage1/dreamerv3_size12m_r128_crafter_250k", 250),
    ("12m standard, resumed", "haozhe_stage2/dreamerv3_size12m_r128_crafter_500k", 500),
    ("1m standard", "haozhe_stage2/dreamerv3_size1m_r128_crafter_500k", 500),
    ("PPO", "haozhe_stage2/ppo_cnn_500k", 500),
    ("PPO-LSTM", "main_500k/ppo_lstm", 500), ("DQN 3-step", "main_500k/dqn_nstep3", 500),
    ("DQN", "main_500k/dqn", 500),
] + [(f"PPO, {n} worlds", f"worlds_500k/ppo_cnn_pool{n}", 500) for n in (1, 10, 50, 500)]
RUNS += [
    ("12m standard, scratch", "standard_size12m_scratch_cuda_500k/dreamerv3_size12m_r128_crafter_500k", 500),
    ("12m sparse", "ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128", 500),
    ("1m sparse, repval weight 0", "t35a_repval_zero_cuda_250k/dreamerv3_r128", 250),
] + [(f"12m, {n} worlds", f"t39b_setup_b_500k/dreamerv3_size12m_pool{n}", 500)
     for n in (1, 10, 50, 500)]
SPLITS = ("train", "heldout")


def read_seed(directory):
    """Count successes in episode records; historical runs have just one harness checkpoint."""
    path = directory / "eval_harness_episodes.csv"
    if not path.exists():
        path = directory / "eval_episodes.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        groups = defaultdict(list)
        for row in csv.DictReader(stream):
            groups[row["split"], int(row["ckpt_env_steps"])].append(row)
    curves = {split: {} for split in SPLITS}
    for (split, step), rows in groups.items():
        if len(rows) != 50 or len({row["episode"] for row in rows}) != len(rows):
            raise ValueError(f"Invalid episode group: {path} {split} {step}")
        curves[split][step] = sum(int(row["first_place_table"]) >= 0 for row in rows) / len(rows)
    if not curves["train"] or curves["train"].keys() != curves["heldout"].keys():
        raise ValueError(f"Missing split/checkpoint: {path}")
    return curves


def load_inventory():
    inventory = {}
    for number, (_, folder, budget) in enumerate(RUNS, 1):
        seeds = {}
        expected = (0,) if number in (5, 8, 9, 24) else (0, 1, 2)
        for seed in expected:
            curves = read_seed(ROOT / "results" / folder / f"seed{seed}")
            if number == 14:
                # The resumed lineage branches before 250k. Discard the parent points
                # later than the restore, including its separate 250k evaluation.
                for split in SPLITS:
                    restart = min(curves[split])
                    if not 240000 < restart <= 250000:
                        raise ValueError(f"Unexpected R14 restore: {restart}")
                    parent = inventory[13][seed][split]
                    curves[split].update({s: p for s, p in parent.items() if s < restart})
            steps = sorted(curves["train"])
            if number in (7, 8, 9):
                assert len(steps) == 1 and 0 < steps[0] <= budget * 1000
            else:
                grid = 50000 if number == 5 else 10000
                if not set(range(0, budget * 1000 + 1, grid)).issubset(steps) or steps[-1] != budget * 1000:
                    raise ValueError(f"Incomplete R{number} seed {seed}: {steps}")
            seeds[seed] = curves
        inventory[number] = seeds
    return inventory


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def analyze(inventory, output):
    records, summaries = [], []
    for number, seeds in inventory.items():
        for split in SPLITS:
            for seed, curves in seeds.items():
                points = curves[split]
                steps = sorted(points)
                windows = [end for end in (100000, 250000, 500000, 1000000)
                           if 0 in points and end in points] or [steps[-1]]
                for end in windows:
                    window = [s for s in steps if s <= end]
                    auc = area_under_curve(window, [points[s] for s in window]) if len(window) > 1 else None
                    records.append(dict(run=f"R{number}", seed=seed, split=split, start=window[0],
                                        end=end, checkpoints=len(window), endpoint=points[end],
                                        auc=auc, status="observed" if auc is not None else "endpoint_only"))
            for end in sorted({r["end"] for r in records if r["run"] == f"R{number}" and r["split"] == split}):
                values = [r["auc"] for r in records if r["run"] == f"R{number}" and r["split"] == split
                          and r["end"] == end and r["auc"] is not None]
                if values:
                    summaries.append(dict(run=f"R{number}", split=split, start=0, end=end, seeds=len(values),
                                          auc_mean=mean(values), auc_sample_sd=stdev(values) if len(values) > 1 else None))
    write_csv(output / "auc_per_seed.csv", records)
    write_csv(output / "auc_summary.csv", summaries)


def plot(inventory, numbers, path):
    fig, axes = plt.subplots(len(numbers), 2, figsize=(10, 1.7 * len(numbers) + 1),
                             sharey=True, squeeze=False, layout="constrained")
    for row, number in enumerate(numbers):
        name, _, budget = RUNS[number - 1]
        for column, split in enumerate(SPLITS):
            ax = axes[row, column]
            for seed, curves in inventory[number].items():
                points = curves[split]
                steps = sorted(points)
                ax.plot([s / 1000 for s in steps], [points[s] for s in steps],
                        marker="o" if len(steps) == 1 else None, markersize=4, lw=1.3,
                        color=("#236cb0", "#cb6330", "#159175")[seed], label=f"Seed {seed}")
            ax.set(xlim=(-budget * .02, budget * 1.02), ylim=(-.03, 1.03))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(alpha=.22)
            ax.set_title(f"R{number}  {name}  ·  {split}", loc="left", fontsize=10)
            if row == len(numbers) - 1:
                ax.set_xlabel("Environment steps (thousands)")
    handles = [plt.Line2D([], [], color=c, label=f"Seed {i}") for i, c in
               enumerate(("#236cb0", "#cb6330", "#159175"))]
    fig.legend(handles=handles, loc="outside upper right", ncol=3)
    fig.suptitle("Place-table success by training seed", x=.01, ha="left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    inventory = load_inventory()
    output = ROOT / "results/analysis/seed_auc"
    output.mkdir(exist_ok=True, parents=True)
    analyze(inventory, output)
    for numbers in (range(1, 7), range(7, 13), range(13, 17), range(17, 24), range(24, 31)):
        plot(inventory, numbers, ROOT / "figures" / f"seed_curves_R{numbers[0]}_R{numbers[-1]}.png")
