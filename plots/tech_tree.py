"""T38 / P4: success at each step of Crafter's pickaxe chain, per method (no new runs).

    .venv-sb3/bin/python plots/tech_tree.py

The chain and its requirements come from crafter/data.yaml (checked 2026-12-01 in .venv-sb3):
collect stone and coal need a wood pickaxe, iron needs a stone pickaxe, diamond an iron pickaxe,
and every pickaxe needs a nearby table. So each step below needs the one before it:

    collect_wood -> place_table -> make_wood_pickaxe -> collect_stone -> make_stone_pickaxe
                 -> collect_iron -> make_iron_pickaxe -> collect_diamond

Final = the last 2 eval checkpoints of every seed, pooled (same rule as summarize_results.py).
For each run, split and step it reports
  - success: share of episodes that reached the step (Wilson 95% CI);
  - conditional: share of the episodes that reached the previous step and also reached this one,
    i.e. where along the chain the method stops.
Each comparison stays on one setup (README, P7): the figure has one panel per budget/setup group.

Writes results/analysis/tech_tree/tech_tree.csv + tech_tree.md and figures/tech_tree.png.
Runs whose folder has no eval_episodes.csv yet are skipped.
"""

import csv
import glob
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from rlproj.eval.metrics import wilson_ci  # noqa: E402

CHAIN = ["collect_wood", "place_table", "make_wood_pickaxe", "collect_stone",
         "make_stone_pickaxe", "collect_iron", "make_iron_pickaxe", "collect_diamond"]
SHORT = ["wood", "table", "wood\npickaxe", "stone", "stone\npickaxe", "iron", "iron\npickaxe",
         "diamond"]

# (group, label, results dir relative to results/, run ID from the README run inventory)
RUNS = [
    ("250k, setup A", "PPO", "main/ppo_cnn", "R1"),
    ("250k, setup A", "PPO-LSTM", "main/ppo_lstm", "R2"),
    ("250k, setup A", "DQN", "main/dqn", "R3"),
    ("250k, setup A", "DQN 3-step", "main/dqn_nstep3", "R4"),
    ("250k, GPU setups", "DreamerV3 size1m (B)", "standard_cuda_250k/dreamerv3_r128", "R11"),
    ("250k, GPU setups", "DreamerV3 size12m (C)", "haozhe_stage1/dreamerv3_size12m_r128_crafter_250k", "R13"),
    ("500k, setup C", "PPO", "haozhe_stage2/ppo_cnn_500k", "R16"),
    ("500k, setup C", "DreamerV3 size1m", "haozhe_stage2/dreamerv3_size1m_r128_crafter_500k", "R15"),
    ("500k, setup C", "DreamerV3 size12m (resumed)", "haozhe_stage2/dreamerv3_size12m_r128_crafter_500k", "R14"),
    ("500k, setup A", "PPO", "worlds_500k/ppo_cnn_pool50", "R22"),
    ("500k, setup A", "PPO-LSTM", "main_500k/ppo_lstm", "R17"),
    ("500k, setup A", "DQN", "main_500k/dqn", "R19"),
    ("500k, setup A", "DQN 3-step", "main_500k/dqn_nstep3", "R18"),
]
SPLITS = ["train", "heldout"]
OUT_DIR = os.path.join(REPO_ROOT, "results", "analysis", "tech_tree")


def final_episodes(run_dir):
    """Episodes from the last 2 eval checkpoints of every seed; None if any seed is unfinished."""
    paths = sorted(glob.glob(os.path.join(run_dir, "seed*", "eval_episodes.csv")))
    if not paths:
        return None, 0
    episodes = []
    for path in paths:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        last2 = set(sorted({int(r["ckpt_env_steps"]) for r in rows})[-2:])
        episodes += [r for r in rows if int(r["ckpt_env_steps"]) in last2]
    return episodes, len(paths)


def chain_stats(episodes):
    out = []
    for split in SPLITS:
        eps = [e for e in episodes if e["split"] == split]
        reached_prev = eps
        for ach in CHAIN:
            reached = [e for e in reached_prev if int(e[f"first_{ach}"]) >= 0]
            k = sum(int(e[f"first_{ach}"]) >= 0 for e in eps)
            lo, hi = wilson_ci(k, len(eps))
            cond = len(reached) / len(reached_prev) if reached_prev else None
            out.append({"split": split, "step": ach, "n": len(eps), "successes": k,
                        "success": k / len(eps) if eps else 0.0, "ci_lo": lo, "ci_hi": hi,
                        "n_prev": len(reached_prev), "conditional": cond})
            reached_prev = reached
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, groups = [], defaultdict(list)
    for group, label, rel, run_id in RUNS:
        episodes, n_seeds = final_episodes(os.path.join(REPO_ROOT, "results", rel))
        if not episodes:
            print(f"skip {run_id} {label}: no eval_episodes.csv in results/{rel}")
            continue
        stats = chain_stats(episodes)
        for s in stats:
            rows.append({"group": group, "run": run_id, "method": label, "seeds": n_seeds, **s})
        groups[group].append((label, run_id, stats))

    with open(os.path.join(OUT_DIR, "tech_tree.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    pct = lambda x: "–" if x is None else f"{100 * x:.1f}"  # noqa: E731
    lines = ["# Tech-tree depth (T38 / P4)", "",
             "Success (%) at each step of the pickaxe chain, final = last 2 checkpoints x all "
             "seeds, pooled. In brackets: share of episodes that reached the previous step and "
             "also reached this one. Generated by `plots/tech_tree.py`.", ""]
    for split in SPLITS:
        lines += [f"## {'Training' if split == 'train' else 'Unseen'} worlds", "",
                  "| Group | Run | Method | n | " + " | ".join(CHAIN) + " |",
                  "|---|---|---|---|" + "---|" * len(CHAIN)]
        for r_group, members in groups.items():
            for label, run_id, stats in members:
                st = [s for s in stats if s["split"] == split]
                cells = [f"{pct(s['success'])} ({pct(s['conditional'])})" for s in st]
                lines.append(f"| {r_group} | {run_id} | {label} | {st[0]['n']} | "
                             + " | ".join(cells) + " |")
        lines.append("")
    with open(os.path.join(OUT_DIR, "tech_tree.md"), "w") as f:
        f.write("\n".join(lines))

    # Figure: one panel per group, success (log-free, %) vs chain step, training worlds solid,
    # unseen worlds dashed. Only the first 5 steps carry signal so far; the rest are drawn too.
    names = list(groups)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.8), sharey=True)
    axes = axes if len(names) > 1 else [axes]
    x = list(range(len(CHAIN)))
    for ax, group in zip(axes, names):
        for i, (label, run_id, stats) in enumerate(groups[group]):
            color = f"C{i}"
            for split, style in (("train", "-"), ("heldout", "--")):
                st = [s for s in stats if s["split"] == split]
                ax.plot(x, [100 * s["success"] for s in st], style, marker="o", ms=3,
                        color=color, label=f"{label} ({run_id})" if split == "train" else None)
        ax.set_title(group, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(SHORT, fontsize=7)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel("episodes reaching the step (%)")
    fig.suptitle("Pickaxe chain: success per step (solid = training worlds, dashed = unseen worlds)",
                 fontsize=10)
    fig.tight_layout()
    out = os.path.join(REPO_ROOT, "figures", "tech_tree.png")
    fig.savefig(out, dpi=150)
    print(f"wrote {out} and {OUT_DIR}/tech_tree.{{csv,md}}")


if __name__ == "__main__":
    main()
