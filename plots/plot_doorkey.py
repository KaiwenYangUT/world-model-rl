"""Plot committed DoorKey evaluations, including checkpoints from interrupted seeds."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlproj.eval.checkpoints import atomic_rows, read_rows

LABELS = {
    "ppo_cnn": "PPO",
    "ppo_lstm": "PPO-LSTM",
    "ppo_residual_cnn": "PPO residual CNN",
    "dreamerv3_size12m": "DreamerV3 size12m",
    "dreamerv3_size1m": "DreamerV3 size1m",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/doorkey_overnight")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/doorkey_overnight/report")
    args = parser.parse_args()
    rows = [row for path in sorted(args.results.glob("*/seed*/eval.csv"))
            for row in read_rows(path) if row["target"] == "reach_goal"]
    if not rows:
        raise SystemExit(f"No committed DoorKey evaluations in {args.results}")
    args.out.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(dict)
    for row in rows:
        key = row["split"], row["method"], int(row["ckpt_env_steps"])
        groups[key][int(row["seed"])] = float(row["success_rate"])
    summaries = []
    for (split, method, step), values in sorted(groups.items()):
        summaries.append(dict(
            split=split, method=method, ckpt_env_steps=step, n_seeds=len(values),
            seeds=" ".join(map(str, sorted(values))), mean_success=mean(values.values()),
            min_success=min(values.values()), max_success=max(values.values())))
    atomic_rows(args.out / "success_by_checkpoint.csv", summaries, list(summaries[0]))

    fig, ax = plt.subplots(figsize=(7.2, 4.0), layout="constrained")
    for index, (method, label) in enumerate(LABELS.items()):
        color = f"C{index}"
        by_seed = defaultdict(list)
        for row in rows:
            if row["split"] == "heldout" and row["method"] == method:
                by_seed[int(row["seed"])].append(
                    (int(row["ckpt_env_steps"]), float(row["success_rate"])))
        for points in by_seed.values():
            x, y = zip(*sorted(points))
            ax.plot(x, y, color=color, alpha=0.23, linewidth=1)
        points = [r for r in summaries if r["split"] == "heldout" and r["method"] == method]
        if points:
            ax.plot([r["ckpt_env_steps"] for r in points], [r["mean_success"] for r in points],
                    label=label, color=color, marker="o", markersize=3, linewidth=1.8)
    baseline = groups.get(("heldout", "random", 0))
    if baseline:
        ax.axhline(mean(baseline.values()), color="0.45", linestyle=":", label="Random")
    ax.set(xlabel="Training environment steps", ylabel="Goal success on held-out layouts",
           ylim=(-0.02, 1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="best")
    fig.savefig(args.out / "heldout_success.png", dpi=160)
    print(f"Wrote {args.out / 'heldout_success.png'} and success_by_checkpoint.csv")


if __name__ == "__main__":
    main()
