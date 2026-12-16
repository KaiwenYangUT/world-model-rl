"""Figures and tables for the extension study (real-experience actor branch for DreamerV3).

    venv_baseline/bin/python plots/ext_sil_analysis.py

Reads only small result files (eval_episodes.csv, eval.csv, metrics.jsonl when present, and the
step-0 reward-head diagnostic JSON). New runs are picked up automatically once their results
exist. Writes figures to figures/extension/ and tables to results/analysis/extension/.
"""

import csv
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures", "extension")
TAB = os.path.join(ROOT, "results", "analysis", "extension")
EXT = "results/ext_sil_standard_250k"

RUNS = {  # label -> (glob of seed dirs, color, linestyle)
    "PPO (R16)": ("results/haozhe_stage2/ppo_cnn_500k/seed*", "#888780", "-"),
    "Dreamer 12m (R13)": ("results/haozhe_stage1/dreamerv3_size12m_r128_crafter_250k/seed*", "#185FA5", "-"),
    "Dreamer 12m + V1": (f"{EXT}/dreamerv3_size12m_r128_sil_v1/seed*", "#993C1D", "--"),
    "Dreamer 12m + V2": (f"{EXT}/dreamerv3_size12m_r128_sil_v2/seed*", "#993C1D", "-"),
    "Dreamer 1m (R15)": ("results/haozhe_stage2/dreamerv3_size1m_r128_crafter_500k/seed*", "#85B7EB", "-"),
    "Dreamer 1m + V1": (f"{EXT}/dreamerv3_size1m_r128_sil_v1/seed*", "#E8775A", "--"),
    "Dreamer 1m + V2": (f"{EXT}/dreamerv3_size1m_r128_sil_v2/seed*", "#E8775A", "-"),
}
MAX_STEP = 250000
ACH = ["collect_wood", "place_table", "collect_sapling", "place_plant", "collect_drink",
       "make_wood_pickaxe", "eat_cow", "defeat_zombie", "wake_up"]


def unlocked(row, name):
    v = row.get("first_" + name, "")
    return v not in ("", "-1", "nan")


def seed_dirs(pattern):
    return sorted(d for d in glob.glob(os.path.join(ROOT, pattern))
                  if os.path.isfile(os.path.join(d, "eval_episodes.csv")))


def episodes(d):
    rows = defaultdict(list)
    with open(os.path.join(d, "eval_episodes.csv")) as f:
        for r in csv.DictReader(f):
            s = int(float(r["ckpt_env_steps"]))
            if s <= MAX_STEP + 5000:
                rows[(s, r["split"])].append(r)
    return rows


def per_seed_curves(d):
    """step -> metrics, held-out split, one seed."""
    out = {}
    for (s, split), rs in episodes(d).items():
        if split != "heldout":
            continue
        wood = [r for r in rs if unlocked(r, "collect_wood")]
        out[s] = {
            "table": sum(unlocked(r, "place_table") for r in rs) / len(rs),
            "table_given_wood": (sum(unlocked(r, "place_table") for r in wood) / len(wood)) if wood else float("nan"),
            "n_wood": len(wood),
            "return": sum(float(r["crafter_return"]) for r in rs) / len(rs),
            **{a: sum(unlocked(r, a) for r in rs) / len(rs) for a in ACH},
        }
    return out


def collect():
    data = {}
    for label, (pat, color, ls) in RUNS.items():
        seeds = {os.path.basename(d): per_seed_curves(d) for d in seed_dirs(pat)}
        if seeds:
            data[label] = seeds
    return data


def mean_curve(seeds, key):
    steps = sorted(set.union(*[set(c) for c in seeds.values()]))  # mean over the seeds that reached each step
    xs, ys = [], []
    for s in steps:
        vals = [c[s][key] for c in seeds.values() if s in c and c[s][key] == c[s][key]]
        if vals:
            xs.append(s / 1000)
            ys.append(sum(vals) / len(vals))
    return xs, ys


def plot_main(data):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panels = [("table", "Place-table success (held-out)"),
              ("table_given_wood", "P(place table | collected wood)"),
              ("collect_wood", "Collect-wood success (held-out)")]
    for ax, (key, title) in zip(axes, panels):
        for label, seeds in data.items():
            _, color, ls = RUNS[label]
            xs, ys = mean_curve(seeds, key)
            if xs:
                ends = sorted({max(c) for c in seeds.values()})
                note = f"n={len(seeds)}" if len(ends) == 1 else f"n={len(seeds)} to {ends[0] // 1000}k"
                ax.plot(xs, ys, color=color, ls=ls, lw=1.8, label=f"{label} ({note})")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("environment steps (k)")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    axes[1].axhline(0.21, color="#444441", lw=0.8, ls=":")
    axes[1].text(2, 0.23, "random policy", fontsize=8, color="#444441")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    path = os.path.join(FIG, "ext_main_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_reward_head():
    """Step-0 diagnostic: reward-head prediction at real events vs. policy behaviour (R24)."""
    src = os.path.join(ROOT, "results/analysis/step0_reward_head/r24_size12m_reward_head.json")
    if not os.path.isfile(src):
        return None
    rows = json.load(open(src))["rows"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for cat, where, color, ls, lab in (("place_table", "post", "#993C1D", "-", "reward head: place_table event (posterior)"),
                                       ("place_table", "imag4", "#993C1D", ":", "reward head: place_table event (imagined, k=4)"),
                                       ("place_plant", "post", "#0F6E56", "-", "reward head: place_plant event (posterior)")):
        pts = sorted((r["ckpt"] / 1000, 1 - r["mae"]) for r in rows if r["cat"] == cat and r["where"] == where)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, ls=ls, marker="o", ms=3, label=lab)
    r24 = seed_dirs("results/standard_size12m_scratch_cuda_500k/*/seed0")
    if r24:
        c = per_seed_curves(r24[0])
        xs = sorted(s for s in c if s <= 200000)
        ax.plot([s / 1000 for s in xs], [c[s]["table"] for s in xs], color="#185FA5", lw=2,
                label="policy: place-table success (R24)")
        ax.plot([s / 1000 for s in xs], [c[s]["place_plant"] for s in xs], color="#5DCAA5", lw=2,
                label="policy: place-plant success (R24)")
    ax.set_xlabel("environment steps (k)")
    ax.set_ylabel("predicted reward at event (target 1)  /  success rate")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, 205)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("Policy behaviour runs ahead of the reward head (DreamerV3 12m, R24)", fontsize=10.5)
    fig.tight_layout()
    path = os.path.join(FIG, "ext_reward_head_vs_policy.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_probe():
    """Imagined-advantage probe at real place_table states (results/analysis/extension/probe_*.json)."""
    srcs = {"Dreamer 12m baseline (R24)": ("probe_r24_size12m.json", "#185FA5"),
            "Dreamer 12m + V2 (seed 0)": ("probe_v2s0_size12m.json", "#993C1D")}
    data = {k: json.load(open(os.path.join(TAB, f))) for k, (f, _) in srcs.items()
            if os.path.isfile(os.path.join(TAB, f))}
    if not data:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for label, d in data.items():
        color = srcs[label][1]
        xs = [r["ckpt"] / 1000 for r in d["rows"]]
        axes[0].plot(xs, [r["p_table"] for r in d["rows"]], marker="o", color=color, label=label)
        axes[1].plot(xs, [r["table_below_policy"] for r in d["rows"]], marker="o", color=color, label=label)
    axes[0].axhline(1 / 17, color="#444441", lw=0.8, ls=":")
    axes[0].text(150, 1 / 17 * 1.15, "uniform (1/17)", fontsize=8, color="#444441")
    axes[0].set_yscale("log")
    axes[0].set_title("Actor's pi(place_table | s) at real pre-table states", fontsize=10)
    axes[1].axhline(0.5, color="#444441", lw=0.8, ls=":")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Share of states where imagination rates place_table\nbelow the policy's expected advantage", fontsize=10)
    for ax in axes:
        ax.set_xlabel("environment steps (k)")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(FIG, "ext_imagined_advantage_probe.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


ALL22 = ["collect_wood", "place_table", "make_wood_pickaxe", "make_wood_sword", "collect_sapling", "place_plant",
         "eat_plant", "collect_drink", "eat_cow", "defeat_zombie", "defeat_skeleton", "wake_up", "collect_stone",
         "place_stone", "make_stone_pickaxe", "make_stone_sword", "place_furnace", "collect_coal", "collect_iron",
         "collect_diamond", "make_iron_pickaxe", "make_iron_sword"]


def pooled_by_step(pattern):
    """step -> held-out episode rows pooled over the seeds that reached that step."""
    by = defaultdict(list)
    for d in seed_dirs(pattern):
        for (s, split), rs in episodes(d).items():
            if split == "heldout":
                by[s].extend(rs)
    return by


def crafter_score(rs):
    import math
    rate = lambda a: sum(unlocked(r, a) for r in rs) / len(rs)
    return math.exp(sum(math.log(1 + 100 * rate(a)) for a in ALL22) / len(ALL22)) - 1


def plot_achievements():
    """Other achievements: resource-consuming placements/crafts vs a no-cost control, plus Crafter score."""
    groups = [("12m", [("PPO (R16)", "PPO"), ("Dreamer 12m (R13)", "baseline"), ("Dreamer 12m + V2", "+ V2 (RG-SI)")]),
              ("1m", [("Dreamer 1m (R15)", "baseline"), ("Dreamer 1m + V2", "+ V2 (RG-SI)")])]
    panels = [("place_plant", "Place plant (consumes a sapling)"),
              ("make_wood_sword", "Make wood sword (consumes wood)"),
              ("score", "Crafter score (all 22 achievements)"),
              ("collect_drink", "Collect drink (no cost: control)")]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.2))
    for row, (size, runs) in enumerate(groups):
        for col, (key, title) in enumerate(panels):
            ax = axes[row, col]
            for label, short in runs:
                pat, color, ls = RUNS[label]
                by = pooled_by_step(pat)
                xs = sorted(s for s in by if s <= MAX_STEP)
                if not xs:
                    continue
                ys = [crafter_score(by[s]) if key == "score" else
                      100 * sum(unlocked(r, key) for r in by[s]) / len(by[s]) for s in xs]
                ax.plot([x / 1000 for x in xs], ys, color=color, ls=ls, lw=1.8, label=short)
            ax.set_title(f"{size}: {title}", fontsize=10)
            ax.set_xlabel("environment steps (k)")
            ax.set_ylabel("Crafter score" if key == "score" else "success rate (%)")
            ax.grid(alpha=0.25)
            if col == 0:
                ax.legend(fontsize=8)
    fig.text(0.5, 0.005, "Held-out maps, seeds pooled. 12m + V2: 3 seeds to 150k, seed 0 only after 150k.",
             ha="center", fontsize=8.5, color="#444441")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    path = os.path.join(FIG, "ext_other_achievements.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def sil_metrics():
    """Gate and positive-advantage share over training, from the new runs' metrics.jsonl."""
    out = {}
    for d in glob.glob(os.path.join(ROOT, "runs/ext_sil_standard_250k/*/seed*/logdir/metrics.jsonl")):
        method = d.split(os.sep)[-4]
        seed = d.split(os.sep)[-3]
        pts = defaultdict(lambda: defaultdict(list))
        for line in open(d):
            r = json.loads(line)
            if "train/sil/gate" in r:
                b = int(r["step"] // 10000) * 10
                for k in ("train/sil/gate", "train/sil/pos_frac", "train/loss/sil", "train/loss/policy"):
                    if k in r:
                        pts[b][k].append(r[k])
        out[f"{method}/{seed}"] = {b: {k: sum(v) / len(v) for k, v in m.items()} for b, m in sorted(pts.items())}
    return out


def plot_sil(sm):
    if not sm:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, pts in sm.items():
        xs = sorted(pts)
        for ax, k in zip(axes, ("train/sil/gate", "train/sil/pos_frac")):
            ys = [pts[x].get(k, float("nan")) for x in xs]
            ax.plot(xs, ys, marker="o", ms=2.5, lw=1.3, label=name)
    axes[0].set_title("Gate g (reward-head error on real reward events)", fontsize=10)
    axes[1].set_title("Share of replay steps with R > V", fontsize=10)
    for ax in axes:
        ax.set_xlabel("environment steps (k)")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(FIG, "ext_sil_internals.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def tables(data):
    steps = [20000, 40000, 60000, 80000, 100000, 150000, 200000, 250000]
    lines = ["| run | metric | " + " | ".join(f"{s // 1000}k" for s in steps) + " |",
             "|---|---|" + "---|" * len(steps)]
    for label, seeds in data.items():
        for key, name in (("table", "place table"), ("table_given_wood", "P(table|wood)"),
                          ("collect_wood", "collect wood"), ("return", "Crafter return")):
            cells = []
            for s in steps:
                vals = [c[s][key] for c in seeds.values() if s in c and c[s][key] == c[s][key]]
                cells.append(f"{sum(vals) / len(vals):.2f}" if vals else "–")
            lines.append(f"| {label} (n={len(seeds)}) | {name} | " + " | ".join(cells) + " |")
    path = os.path.join(TAB, "ext_curves_table.md")
    open(path, "w").write("Held-out split, mean over available seeds, 50 episodes per seed and checkpoint.\n\n"
                          + "\n".join(lines) + "\n")
    # Per-seed sustained threshold: first step where place-table success >= 20% at 2 consecutive checkpoints.
    rows = ["| run | seed | first step with place-table >= 20% (2 consecutive) | mean success 20-100k | mean P(table|wood) 20-60k |",
            "|---|---|---|---|---|"]
    for label, seeds in data.items():
        for seed, c in seeds.items():
            xs = sorted(s for s in c if s <= MAX_STEP)
            first = next((xs[i] for i in range(len(xs) - 1)
                          if c[xs[i]]["table"] >= 0.2 and c[xs[i + 1]]["table"] >= 0.2), None)
            early = [c[s]["table"] for s in xs if 20000 <= s <= 100000]
            avoid = [c[s]["table_given_wood"] for s in xs if 20000 <= s <= 60000 and c[s]["table_given_wood"] == c[s]["table_given_wood"]]
            rows.append(f"| {label} | {seed} | {first // 1000 if first else '>' + str(xs[-1] // 1000)}k | "
                        f"{sum(early) / len(early):.3f} | {sum(avoid) / len(avoid) if avoid else float('nan'):.3f} |")
    path2 = os.path.join(TAB, "ext_seed_summary.md")
    open(path2, "w").write("\n".join(rows) + "\n")
    return path, path2


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    data = collect()
    print("runs with results:", {k: len(v) for k, v in data.items()})
    print(plot_main(data))
    print(plot_reward_head())
    print(plot_probe())
    print(plot_achievements())
    sm = sil_metrics()
    if sm:
        json.dump(sm, open(os.path.join(TAB, "ext_sil_internals.json"), "w"), indent=1)
    print(plot_sil(sm))
    print(tables(data))


if __name__ == "__main__":
    main()
