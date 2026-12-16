"""Rebuild the T43, T43b, T44 and T45 tables and figures from shared episode records."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"ppo_cnn": "PPO", "ppo_lstm": "PPO-LSTM", "ppo_residual_cnn": "PPO + residual",
           "dreamerv3_size12m": "DreamerV3 12M"}
COLORS = ["#195FC1", "#CB501C", "#007F70", "#7136A4"]
MARKS = "os^D"
SPLITS = ("train", "heldout")
TARGETS = ("pick_up_key", "unlock_door", "reach_goal")
STEPS = np.arange(0, 100001, 10000)
INK, MUTED = "#142e40", "#435b6e"


def batches(exp, method, seed):
    directory = ROOT / "results" / exp / method / f"seed{seed}"
    groups = defaultdict(list)
    with (directory / "eval_episodes.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            groups[row["split"], int(row["ckpt_env_steps"])].append(row)
    return groups


def success(rows, target, n):
    if len(rows) != n or [int(r["episode"]) for r in rows] != list(range(n)):
        raise ValueError("Incomplete or duplicate episode group")
    return sum(int(row["first_" + target]) > 0 for row in rows) * 100 / n


def stats(values):
    return {key: round(float(val), 5) for key, val in zip(
        ("seed0", "seed1", "seed2", "mean", "sd"), [*values, values.mean(), values.std(ddof=1)])}


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def panels(n, title, subtitle, handles=None):
    fig, axes = plt.subplots(1, n, figsize=(12.5, 6.1))
    fig.subplots_adjust(left=.076, right=.968, top=.69 if handles else .75, bottom=.22, wspace=.25)
    fig.text(.076, .943, title, va="top", fontsize=18, weight="bold")
    fig.text(.076, .87, subtitle, va="top", fontsize=10.5, color=MUTED)
    if handles:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.066, .813),
                   frameon=False, ncol=len(handles), columnspacing=2)
    for ax in axes:
        ax.grid(axis="y", color="#dfe7ed", lw=.8)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes


def save(fig, path, note, dpi=190):
    fig.text(.076, .058, note, fontsize=9.5, color=MUTED)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def check_layouts(groups, ref):
    """Each run must cover the full grid with the same ordered layouts as random."""
    if set(groups) != {(s, k) for s in SPLITS for k in STEPS}:
        raise ValueError("Incomplete or unexpected DoorKey step grid")
    for (split, _), rows in groups.items():
        if [r["world_seed"] for r in rows] != [r["world_seed"] for r in ref[split, 0]]:
            raise ValueError(f"Mismatched DoorKey layouts on {split}")
        for row in rows:
            key, door, goal = [int(row["first_" + t]) for t in TARGETS]
            if (door > 0 and not 0 < key < door) or (goal > 0 and not 0 < door < goal):
                raise ValueError("Invalid DoorKey milestone order")


def report_panel(rates, random_pct, path):
    """Compare methods on the same 12 layouts with 72 episodes per checkpoint."""
    fig, (curve, bars) = plt.subplots(1, 2, figsize=(10.4, 4.05), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(left=.064, right=.978, top=.75, bottom=.177, wspace=.26)
    handles = []
    for method, color, mark in zip(METHODS, COLORS, MARKS):
        y = rates[method, "heldout", "reach_goal"].mean(axis=0)
        line, = curve.plot(STEPS / 1000, y, color=color, marker=mark, lw=2, ms=4.8,
                           markeredgecolor="white", markeredgewidth=.5, label=METHODS[method])
        handles.append(line)
    handles.append(curve.axhline(random_pct, ls=":", color=MUTED, lw=1.5, label="Random"))
    curve.set(xticks=range(0, 101, 20), xlim=(-2, 102), ylim=(-4, 104), yticks=range(0, 101, 20),
              xlabel="Training action steps (thousands)")
    curve.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    curve.grid(axis="y", color="#dfe7ed", lw=.8)
    curve.set_axisbelow(True)
    curve.spines[["top", "right"]].set_visible(False)
    curve.set_title("A   Held-out goal success", loc="left", weight="bold", pad=12)
    mid = rates["dreamerv3_size12m", "heldout", "reach_goal"][:, STEPS == 50000].mean()
    curve.annotate(f"{round(mid * 72 / 100)}/72", (50, mid), xytext=(50, 72), ha="center", color=COLORS[-1],
                   weight="bold", arrowprops=dict(arrowstyle="-", color=COLORS[-1], shrinkB=5))
    bars.set_title("B   Held-out milestones at 100k", loc="left", weight="bold", pad=12)
    for i, (method, color) in enumerate(zip(METHODS, COLORS)):
        counts = [round(rates[method, "heldout", t][:, -1].mean() * 72 / 100) for t in TARGETS]
        x = np.arange(3) + (i - 1.5) * .205
        rects = bars.bar(x, counts, color=color, width=.18)
        bars.bar_label(rects, padding=2, color=color, fontsize=9, weight="bold")
    bars.set(xticks=[0, 1, 2], xticklabels=["Picked up key", "Unlocked door", "Reached goal"],
             xlabel="Episodes reaching each milestone (out of 72)", ylim=(0, 78), yticks=[0, 24, 48, 72])
    bars.spines[["top", "right"]].set_visible(False)
    bars.grid(axis="y", color="#dfe7ed", lw=.8)
    bars.set_axisbelow(True)
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(.5, .99),
               ncol=len(handles), columnspacing=1.65, fontsize=10)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None}, backend="pdf")
    plt.close(fig)


def doorkey(tables, figures, report):
    ref = batches("doorkey_overnight", "random", 0)
    rates, rows, checkpoints = {}, [], []
    for method in METHODS:
        groups = [batches("doorkey_overnight", method, s) for s in range(3)]
        for group in groups:
            check_layouts(group, ref)
        for split in SPLITS:
            for target in TARGETS:
                y = np.array([[success(g[split, k], target, 24) for k in STEPS] for g in groups])
                rates[method, split, target] = y
                # Equal 10k intervals, trapezoidal integral divided by the full 100k.
                auc = ((y[:, 1:] + y[:, :-1]) / 2).mean(axis=1)
                for measure, v in (("final_pct", y[:, -1]), ("auc_pct", auc)):
                    rows.append(dict(method=method, split=split, target=target, measure=measure, **stats(v)))
            for k in STEPS:
                episodes = [row for g in groups for row in g[split, k]]
                counts = {t: sum(int(r["first_" + t]) > 0 for r in episodes) for t in TARGETS}
                checkpoints.append(dict(method=method, split=split, ckpt_env_steps=k,
                                        n_seeds=len(groups), n_episodes=len(episodes), **counts))
    write(tables / "doorkey_summary.csv", rows)
    write(tables / "doorkey_checkpoints.csv", checkpoints)
    report_panel(rates, success(ref["heldout", 0], "reach_goal", 24), report / "05-method-comparison.pdf")
    handles = [Line2D([], [], lw=2, color=c, marker=m, label=n)
               for n, c, m in zip(METHODS.values(), COLORS, MARKS)]
    handles.append(Line2D([], [], ls=":", color=MUTED, label="Random policy"))

    def draw(ax, split, target, label, seeds, limit):
        ax.set_title(label, loc="left", pad=10, weight="bold")
        ax.axhline(success(ref[split, 0], target, 24), ls=":", color=MUTED, lw=1.7)
        for method, color, mark in zip(METHODS, COLORS, MARKS):
            y = rates[method, split, target]
            if seeds:
                ax.plot(STEPS / 1000, y.T, color=color, alpha=.25, lw=.9)
            ax.plot(STEPS / 1000, y.mean(axis=0), color=color, marker=mark, lw=2.2,
                    ms=5, markeredgecolor="white", markeredgewidth=.6)
        ax.set(xlim=(-2, 102), ylim=(-.03 * limit, 1.03 * limit), xticks=range(0, 101, 20),
               yticks=range(0, limit + 1, 20), xlabel="Environment steps (thousands)")

    fig, axes = panels(2, "DoorKey 6×6   /   Reaching the goal",
                       "Partial RGB observations    •    Native reward    •    Three seeds per method"
                       "    •    24 episodes per split and checkpoint", handles)
    for ax, split, title in zip(axes, SPLITS, ["A    Training layouts", "B    Held-out layouts"]):
        draw(ax, split, "reach_goal", title, True, 100)
    axes[0].set_ylabel("Goal success")
    save(fig, figures / "doorkey_success.png",
         "Thick lines show means and thin lines show individual seeds. Each checkpoint tests 24 training layouts once and 12 held-out layouts twice.",
         dpi=180)
    fig, axes = panels(3, "DoorKey 6×6   /   Where does progress stop?",
                       "Held-out layouts    •    Fraction of all episodes reaching each milestone"
                       "    •    Means across seeds 0, 1 and 2", handles)
    for ax, target, title in zip(axes, TARGETS, ["A    Pick up key", "B    Unlock door", "C    Reach goal"]):
        draw(ax, "heldout", target, title, False, 100)
    axes[0].set_ylabel("Success rate")
    save(fig, figures / "doorkey_milestones.png",
         "Key pickup and unlocking earn no separate reward. Each point uses 24 episodes per seed. The dotted line shows one random-policy evaluation.")


def shift(tables, figures):
    with (ROOT / "results/analysis/setup_b/t45_layouts.json").open() as f:
        exposed = {int(key) for key, record in json.load(f).items() if record["visible"]}
    values, rows = {}, []
    pairs = {}
    for pool in (1, 50):
        for arm in ("original", "shifted"):
            method = f"dreamerv3_size12m_pool{pool}_{arm}"
            groups = [batches("crafter_shift_dec16", method, s) for s in range(3)]
            for k in (490000, 500000):
                for seed, group in enumerate(groups):
                    batch = group["heldout", k]
                    pairing = [(int(r["world_seed"]), r["wave"], r["slot"], r["action_counter_start"])
                               for r in batch]
                    if len(exposed) != 31 or {p[0] for p in pairing} != exposed:
                        raise ValueError(f"Unexpected T45 layouts for {method} seed {seed} at {k}")
                    if pairs.setdefault((pool, seed, k), pairing) != pairing:
                        raise ValueError(f"Unmatched T45 episodes for {method} seed {seed} at {k}")
                values[pool, arm, k] = np.array([success(g["heldout", k], "place_table", 31)
                                                 for g in groups])
            values[pool, arm, "both"] = (values[pool, arm, 490000] + values[pool, arm, 500000]) / 2
    for k in (490000, 500000, "both"):
        change = {}
        for pool in (1, 50):
            a, b = [values[pool, arm, k] for arm in ("original", "shifted")]
            change[pool] = b - a
            for measure, v in (("original_pct", a), ("shifted_pct", b), ("change_pp", b - a)):
                rows.append(dict(window=k, train_layouts=pool, measure=measure, **stats(v)))
        rows.append(dict(window=k, train_layouts="50_minus_1", measure="change_pp",
                         **stats(change[50] - change[1])))
    write(tables / "t45_resource_shift.csv", rows)
    fig, axes = panels(2, "Crafter   /   Moving trees beyond the initial view",
                       "DreamerV3 12M    •    Standard reward    •    31 paired held-out layouts"
                       "    •    490k and 500k averaged within each seed")
    for ax, pool, color in zip(axes, (1, 50), COLORS[::2]):
        a, b = [values[pool, arm, "both"] for arm in ("original", "shifted")]
        ax.set_title("A    Trained on 1 layout" if pool == 1 else "B    Trained on 50 layouts",
                     loc="left", pad=10, weight="bold")
        for x, y, marker in zip(a, b, "os^"):
            ax.plot([0, 1], [x, y], color=color, lw=1.1, alpha=.5, marker=marker)
        ax.plot([0, 1], [a.mean(), b.mean()], color=color, lw=3, marker="D", ms=8, mec="white")
        for i, v in enumerate([a.mean(), b.mean()]):
            ax.annotate(f"{v:.1f}%", (i, v), xytext=(12 if i else -12, 0), textcoords="offset points",
                        ha="left" if i else "right", va="center", color=color, fontsize=12, weight="bold")
        ax.set(xticks=[0, 1], xticklabels=["Original", "Trees moved"], xlim=(-.52, 1.52),
               ylim=(-3, 103), yticks=range(0, 101, 20))
        ax.set_xlabel(f"Mean change   {(b-a).mean():+.2f} pp", labelpad=9, color=color, weight="bold")
    axes[0].set_ylabel("Place-table success")
    save(fig, figures / "resource_shift.png",
         "Diamonds show means. Thin lines connect the same seed. Relocation preserves tree count but also changes access paths. The 19 controls are excluded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT, help="Output root for results/, figures/ and report/")
    output = parser.parse_args().out
    tables, figures = output / "results/analysis", output / "figures"
    report = output / "report/doorkey-figures"
    for directory in [tables / "setup_b", figures, report]:
        directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.edgecolor": "#c8d4dd", "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    with plt.rc_context({"pdf.fonttype": 42}):
        doorkey(tables, figures, report)
    shift(tables / "setup_b", figures)
