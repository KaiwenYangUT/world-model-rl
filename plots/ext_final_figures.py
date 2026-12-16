"""Final figures and summary table for the RG-SI extension study.

    venv_baseline/bin/python plots/ext_final_figures.py

Reads only small result files. Writes figures/extension/final/*.png and
results/analysis/extension/summary_table.md. One naming scheme and colour system everywhere:
one colour family per algorithm. For DreamerV3 the original model is dashed, + RG-SI is solid and
+ SI (fixed weight, the gate ablation) is dash-dot, all in the same colour (12M dark blue, 1M light blue).
Model-free baselines are solid: PPO dark grey, PPO-LSTM green, DQN (3-step) amber. The recap figure
(figure 0) compares algorithms only and draws every line solid.
"""

import csv
import glob
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures", "extension", "final")
TAB = os.path.join(ROOT, "results", "analysis", "extension")
EXT = "results/ext_sil_standard_250k"
MAX_STEP = 250000

# name -> (seed-dir glob, colour, linestyle, linewidth)
M = {
    "PPO": ("results/haozhe_stage2/ppo_cnn_500k/seed*", "#444441", "-", 1.7),
    "PPO-LSTM": ("results/main_500k/ppo_lstm/seed*", "#3B8C5A", "-", 1.5),
    "DQN (3-step)": ("results/main_500k/dqn_nstep3/seed*", "#C98A1B", "-", 1.6),
    "DreamerV3-12M": ("results/haozhe_stage1/dreamerv3_size12m_r128_crafter_250k/seed*", "#185FA5", "--", 2.0),
    "DreamerV3-12M + SI": (f"{EXT}/dreamerv3_size12m_r128_sil_v1/seed*", "#185FA5", "-.", 1.8),
    "DreamerV3-12M + RG-SI": (f"{EXT}/dreamerv3_size12m_r128_sil_v2/seed*", "#185FA5", "-", 2.3),
    "DreamerV3-1M": ("results/haozhe_stage2/dreamerv3_size1m_r128_crafter_500k/seed*", "#85B7EB", "--", 2.2),
    "DreamerV3-1M + SI": (f"{EXT}/dreamerv3_size1m_r128_sil_v1/seed*", "#85B7EB", "-.", 2.0),
    "DreamerV3-1M + RG-SI": (f"{EXT}/dreamerv3_size1m_r128_sil_v2/seed*", "#85B7EB", "-", 2.4),
    # Sparse reward (target-only reward + success termination), from the main project.
    "PPO (Sparse)": ("results/ablation_sparse_sb3_cuda_500k/ppo_cnn/seed*", "#444441", "-", 1.7),
    "PPO-LSTM (Sparse)": ("results/ablation_sparse_sb3_cuda_500k/ppo_lstm/seed*", "#3B8C5A", "-", 1.5),
    "DQN (3-step) (Sparse)": ("results/ablation_sparse_sb3_cuda_500k/dqn_nstep3/seed*", "#C98A1B", "-", 1.6),
    "DreamerV3-12M (Sparse)": ("results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed*", "#185FA5", "--", 2.0),
}
ALL22 = ["collect_wood", "place_table", "make_wood_pickaxe", "make_wood_sword", "collect_sapling", "place_plant",
         "eat_plant", "collect_drink", "eat_cow", "defeat_zombie", "defeat_skeleton", "wake_up", "collect_stone",
         "place_stone", "make_stone_pickaxe", "make_stone_sword", "place_furnace", "collect_coal", "collect_iron",
         "collect_diamond", "make_iron_pickaxe", "make_iron_sword"]
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------- data
def unlocked(r, a):
    return r.get("first_" + a, "") not in ("", "-1", "nan")


_cache = {}
LIMIT = {"max": MAX_STEP}
# The main project's 500k DreamerV3-12M curve: R13 (0-240k) continued by R14 (250k-500k, resumed from R13).
COMBO = {"DreamerV3-12M (R13→R14)": [("results/haozhe_stage1/dreamerv3_size12m_r128_crafter_250k/seed*", 0, 249999),
                                      ("results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed*", 250000, 10 ** 9)]}
M["DreamerV3-12M (R13→R14)"] = ("", "#185FA5", "--", 2.0)


def seeds(name, split="heldout"):
    """{seed: {step: [rows]}} for one method, up to LIMIT['max'] steps."""
    key = (name, split, LIMIT["max"])
    if key in _cache:
        return _cache[key]
    out = {}
    parts = COMBO.get(name, [(M[name][0], 0, 10 ** 9)])
    for pattern, lo, hi in parts:
        for d in sorted(glob.glob(os.path.join(ROOT, pattern))):
            f = os.path.join(d, "eval_episodes.csv")
            if not os.path.isfile(f):
                continue
            by = out.setdefault(os.path.basename(d), defaultdict(list))
            for r in csv.DictReader(open(f)):
                s = int(float(r["ckpt_env_steps"]))
                if r["split"] == split and lo <= s <= hi and s <= LIMIT["max"]:
                    by[s].append(r)
    _cache[key] = out
    return out


def value(rows, key):
    if not rows:
        return float("nan")
    if key == "table":
        return sum(unlocked(r, "place_table") for r in rows) / len(rows)
    if key == "table|wood":
        w = [r for r in rows if unlocked(r, "collect_wood")]
        return sum(unlocked(r, "place_table") for r in w) / len(w) if w else float("nan")
    if key == "score":  # Crafter score (Hafner 2021): exp(mean ln(1 + 100 s_i)) - 1, s in [0, 1]
        return math.exp(sum(math.log(1 + 100 * value(rows, a)) for a in ALL22) / len(ALL22)) - 1
    if key == "return":
        return sum(float(r["crafter_return"]) for r in rows) / len(rows)
    return sum(unlocked(r, key) for r in rows) / len(rows)


def curve(name, key, pooled=True):
    """steps, mean over seeds (or pooled), min and max over seeds; only seeds that reached the step."""
    ss = seeds(name)
    steps = sorted(set().union(*[set(c) for c in ss.values()])) if ss else []
    xs, mean, lo, hi = [], [], [], []
    for s in steps:
        have = [c[s] for c in ss.values() if s in c]
        per = [value(rows, key) for rows in have]
        per = [p for p in per if p == p]
        if not per:
            continue
        xs.append(s / 1000)
        mean.append(value([r for rows in have for r in rows], key) if pooled else sum(per) / len(per))
        lo.append(min(per))
        hi.append(max(per))
    return xs, mean, lo, hi


def line(ax, name, key, band=False, scale=100, label=None, **kw):
    xs, ys, lo, hi = curve(name, key)
    if not xs:
        return
    _, color, ls, lw = M[name]
    ax.plot(xs, [y * scale for y in ys], color=color, ls=ls, lw=lw, label=label or name, **kw)
    if band and len(seeds(name)) > 1:
        ax.fill_between(xs, [y * scale for y in lo], [y * scale for y in hi], color=color, alpha=0.12, lw=0)


def untrained(key):
    rows = []
    for name in ("PPO", "DreamerV3-12M", "DreamerV3-1M"):
        for c in seeds(name).values():
            rows += c.get(0, [])
    return value(rows, key)


def legend_below(fig, handles, ncol, y=0.0):
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y), fontsize=9.5)


def handle(name, label=None):
    _, color, ls, lw = M[name]
    if label is None:
        label = name + (" original" if name in ("DreamerV3-12M", "DreamerV3-1M") else "")
    return Line2D([0], [0], color=color, ls=ls, lw=lw, label=label)


def ref_handle(label, ls=":"):
    return Line2D([0], [0], color="#5F5E5A", ls=ls, lw=1.0, label=label)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, name)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(path)


# ---------------------------------------------------------------- figure 0: recap of the base study
def fig0_recap():
    LIMIT["max"] = 500000
    std = ["PPO", "PPO-LSTM", "DQN (3-step)", "DreamerV3-12M (R13→R14)", "DreamerV3-1M"]
    sparse = ["PPO (Sparse)", "PPO-LSTM (Sparse)", "DQN (3-step) (Sparse)", "DreamerV3-12M (Sparse)"]
    saved = {n: M[n] for n in std + sparse}
    for n in std + sparse:  # the recap compares algorithms only: every line solid
        M[n] = (M[n][0], M[n][1], "-", 1.9)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for n in std:
        line(axes[0], n, "table", label=n)
    for n in sparse:
        line(axes[1], n, "table")
    axes[0].set_title("(a) Standard reward (22 achievements)")
    axes[1].set_title("(b) Sparse reward (place table only, ends at success)")
    for ax in axes[:2]:
        ax.set_xlabel("environment steps (k)")
        ax.set_ylabel("held-out place-table success (%)")
        ax.set_xlim(0, 500)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
    # (c) final success, Standard vs Sparse
    pairs = [("PPO", "PPO", "PPO (Sparse)"), ("PPO-LSTM", "PPO-LSTM", "PPO-LSTM (Sparse)"),
             ("DQN (3-step)", "DQN (3-step)", "DQN (3-step) (Sparse)"),
             ("DreamerV3-12M", "DreamerV3-12M (R13→R14)", "DreamerV3-12M (Sparse)"),
             ("DreamerV3-1M", "DreamerV3-1M", None)]
    ax = axes[2]
    for i, (lab, a, b) in enumerate(pairs):
        for j, (n, hatch) in enumerate(((a, None), (b, "///"))):
            if n is None:
                continue
            rows = [r for c in seeds(n).values() for st, rs in c.items() if st in (490000, 500000) for r in rs]
            v = 100 * value(rows, "table")
            lo, hi = wilson(sum(unlocked(r, "place_table") for r in rows), len(rows))
            color = M[n][1]
            ax.bar(i + (j - 0.5) * 0.38, v, width=0.36, color=color if hatch is None else "white", edgecolor=color,
                   hatch=hatch, lw=1.2)
            ax.errorbar(i + (j - 0.5) * 0.38, v, yerr=[[v - 100 * lo], [100 * hi - v]], color="#2C2C2A", lw=0.8,
                        capsize=2)
            ax.text(i + (j - 0.5) * 0.38, 100 * hi + 1.5, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([p[0].replace("DreamerV3-", "DreamerV3\n") for p in pairs], fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("held-out success at 490–500k (%)")
    ax.set_title("(c) Final success: Standard (solid) vs Sparse (hatched)")
    ax.grid(alpha=0.25, axis="y")
    hs = [handle(n, n.replace(" (R13→R14)", "")) for n in std]
    legend_below(fig, hs, ncol=5, y=-0.08)
    fig.text(0.5, -0.13, "Base study (main project), held-out maps, 3 seeds per method. DreamerV3-12M Standard: "
             "0–240k from R13, 250–500k from R14 (resumed from R13). DreamerV3-1M has no Sparse run at 500k. "
             "Error bars: 95% Wilson intervals.", ha="center", fontsize=8.5, color="#444441")
    save(fig, "fig0_recap_base_study.png")
    M.update(saved)
    LIMIT["max"] = MAX_STEP


# ---------------------------------------------------------------- figure 1: the problem
def fig1_problem():
    std = ["PPO", "PPO-LSTM", "DQN (3-step)", "DreamerV3-12M", "DreamerV3-1M"]
    sparse = ["PPO (Sparse)", "PPO-LSTM (Sparse)", "DQN (3-step) (Sparse)", "DreamerV3-12M (Sparse)"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for n in std:
        line(axes[0], n, "table")
        line(axes[1], n, "table|wood")
    for n in sparse:
        line(axes[2], n, "table", label=n.replace(" (Sparse)", ""))
    axes[0].axhline(100 * untrained("table"), color="#5F5E5A", ls=":", lw=1)
    axes[1].axhline(100 * untrained("table|wood"), color="#5F5E5A", ls=":", lw=1)
    axes[0].set_title("(a) Standard reward: place-table success")
    axes[1].set_title("(b) Standard reward: P(place table | collected wood)")
    axes[2].set_title("(c) Sparse reward (target only): place-table success")
    for ax in axes:
        ax.axvspan(20, 60, color="#FAC775", alpha=0.18, lw=0)
        ax.set_xlabel("environment steps (k)")
        ax.set_ylabel("held-out success (%)" if ax is not axes[1] else "share of episodes with wood (%)")
        ax.set_xlim(0, 250)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
    hs = [handle(n) for n in std] + [ref_handle("untrained policy (0k)"),
                                      matplotlib.patches.Patch(color="#FAC775", alpha=0.4, label="early phase 20–60k")]
    legend_below(fig, hs, ncol=7, y=-0.08)
    fig.text(0.5, -0.13, "Held-out maps, 3 seeds per method, 50 episodes per seed and checkpoint (seeds pooled). "
             "DreamerV3 lines are dashed: original algorithm. Panel (c) uses the same colours; DreamerV3-1M has no Sparse run.",
             ha="center", fontsize=8.5, color="#444441")
    save(fig, "fig1_problem.png")


# ---------------------------------------------------------------- figure 2: architecture
def box(ax, x, y, w, h, text, fc, ec, fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#2C2C2A", wrap=True)


def arrow(ax, p, q, color="#5F5E5A", ls="-", lw=1.4, text=None, tpos=0.5, toff=(0, 0.12), rad=0.0, fs=8.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if text:
        tx = p[0] + (q[0] - p[0]) * tpos + toff[0]
        ty = p[1] + (q[1] - p[1]) * tpos + toff[1]
        ax.text(tx, ty, text, ha="center", va="bottom", fontsize=fs, color=color)


def poly(ax, pts, color="#5F5E5A", ls="-", lw=1.4, text=None, tseg=0, toff=(0, 0.1), fs=8.5, ha="center"):
    """Orthogonal connector: straight segments, arrow head on the last one."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, ls=ls, lw=lw, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=12, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=2))
    if text:
        a, b = pts[tseg], pts[tseg + 1]
        ax.text((a[0] + b[0]) / 2 + toff[0], (a[1] + b[1]) / 2 + toff[1], text, ha=ha, va="bottom",
                fontsize=fs, color=color)


def fig2_architecture():
    G_FC, G_EC = "#F1EFE8", "#888780"      # DreamerV3 original
    N_FC, N_EC = "#FAECE7", "#993C1D"      # this work
    fig, ax = plt.subplots(figsize=(15, 7.6))
    ax.set_xlim(0, 15)
    ax.set_ylim(-0.6, 7.9)
    ax.axis("off")
    box(ax, 0.3, 5.2, 2.0, 1.1, "Environment\n(Crafter)", G_FC, G_EC, bold=True)
    box(ax, 0.3, 2.8, 2.0, 1.2, "Replay buffer\nreal (o, a, r)", G_FC, G_EC, bold=True)
    box(ax, 3.6, 4.9, 3.2, 1.6, "World model (RSSM)\nencoder · dynamics · decoder\nreward head r̂ · continue head",
        G_FC, G_EC, bold=True)
    box(ax, 7.8, 5.1, 2.4, 1.2, "Imagined rollouts\n15 steps, rewards r̂", G_FC, G_EC, bold=True)
    box(ax, 11.6, 5.1, 2.2, 1.2, "Actor π (policy)", G_FC, G_EC, bold=True)
    box(ax, 11.6, 2.8, 2.2, 1.2, "Critic V", G_FC, G_EC, bold=True)
    box(ax, 3.6, 0.3, 3.2, 1.6, "Reliability gate g  (new, RG-SI)\ng = mean |r̂ − r| over real\nreward events in the batch",
        N_FC, N_EC, fs=9)
    box(ax, 7.3, 0.3, 4.1, 1.6, "SI branch  (new)\nimitate replayed a_t whose real return beat V:\n"
        "loss = −g · log π(a_t|s_t) · max(R_t − V(s_t), 0)", N_FC, N_EC, fs=9)
    # original flow (grey)
    poly(ax, [(1.3, 5.2), (1.3, 4.0)], text="collect", toff=(0.45, -0.05))
    poly(ax, [(2.3, 3.75), (3.6, 5.2)], text="train", toff=(-0.45, 0.0))
    poly(ax, [(6.8, 5.7), (7.8, 5.7)], text="imagine", toff=(0, 0.08))
    poly(ax, [(10.2, 5.7), (11.6, 5.7)], text="policy gradient\n(REINFORCE)", toff=(0, 0.08))
    poly(ax, [(9.8, 5.1), (11.9, 4.0)], text="λ-return", toff=(-0.55, -0.25))
    poly(ax, [(2.3, 3.4), (11.6, 3.4)], text="repval: the critic also learns from real λ-returns (original)",
         toff=(0.6, 0.06))
    poly(ax, [(12.7, 6.3), (12.7, 7.4), (1.3, 7.4), (1.3, 6.3)], text="act in the environment", tseg=1,
         toff=(0, 0.06))
    # this work (coral)
    poly(ax, [(1.6, 2.8), (1.6, 1.1), (3.6, 1.1)], color=N_EC, lw=1.6, text="real r", tseg=1, toff=(0, 0.06))
    poly(ax, [(1.0, 2.8), (1.0, -0.25), (9.4, -0.25), (9.4, 0.3)], color=N_EC, lw=1.6,
         text="real sequences: λ-return R_t, replayed action a_t", tseg=1, toff=(0.6, 0.05))
    poly(ax, [(5.2, 4.9), (5.2, 1.9)], color=N_EC, ls="--", lw=1.5, text="r̂  (no gradient)", toff=(0.95, 0.45))
    poly(ax, [(6.8, 1.1), (7.3, 1.1)], color=N_EC, lw=1.8, text="g", toff=(0, 0.06))
    poly(ax, [(12.4, 2.8), (12.4, 1.5), (11.4, 1.5)], color=N_EC, ls="--", lw=1.5, text="V(s_t)\n(no gradient)",
         tseg=0, toff=(0.65, -0.3))
    poly(ax, [(11.4, 0.8), (14.4, 0.8), (14.4, 5.7), (13.8, 5.7)], color=N_EC, lw=2.4,
         text="extra actor\ngradient", tseg=1, toff=(0.12, 0.0), ha="left")
    hs = [matplotlib.patches.Patch(fc=G_FC, ec=G_EC, label="DreamerV3 original (unchanged)"),
          matplotlib.patches.Patch(fc=N_FC, ec=N_EC, label="This work: SI branch (V1); SI + reliability gate = RG-SI (V2)"),
          Line2D([0], [0], color=G_EC, lw=1.4, label="original data / gradient flow"),
          Line2D([0], [0], color=N_EC, lw=2.2, label="new gradient path (policy head only)"),
          Line2D([0], [0], color=N_EC, lw=1.5, ls="--", label="new read-only signals (no gradient)")]
    fig.legend(handles=hs, loc="lower center", fontsize=9.5, frameon=False, ncol=3, bbox_to_anchor=(0.5, -0.04))
    save(fig, "fig2_architecture.png")


# ---------------------------------------------------------------- figure 3: mechanism
def fig3_mechanism():
    rh_b = json.load(open(os.path.join(ROOT, "results/analysis/step0_reward_head/r24_size12m_reward_head.json")))["rows"]
    rh_n = json.load(open(os.path.join(TAB, "reward_head_v2s0_size12m.json")))["rows"]
    pr_b = json.load(open(os.path.join(TAB, "probe_r24_size12m.json")))["rows"]
    pr_n = json.load(open(os.path.join(TAB, "probe_v2s0_size12m.json")))["rows"]
    C = M["DreamerV3-12M"][1]
    B, N = dict(color=C, ls="--", lw=1.9), dict(color=C, ls="-", lw=2.3)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))

    def rh(rows, key):
        pts = sorted((r["ckpt"] / 1000, r[key]) for r in rows
                     if r["cat"] == "place_table" and r["where"] == "post" and r["ckpt"] <= 150000)
        return [p[0] for p in pts], [p[1] for p in pts]

    for rows, st in ((rh_b, B), (rh_n, N)):
        xs, mae = rh(rows, "mae")
        axes[0].plot(xs, [1 - m for m in mae], marker="o", ms=3.5, **st)
        xs, ev = rh(rows, "replay_events_before")
        axes[1].plot(xs, ev, marker="o", ms=3.5, **st)
    for rows, st in ((pr_b, B), (pr_n, N)):
        xs = [r["ckpt"] / 1000 for r in rows]
        axes[2].plot(xs, [r["p_table"] for r in rows], marker="o", ms=3.5, **st)
        axes[3].plot(xs, [100 * r["table_below_policy"] for r in rows], marker="o", ms=3.5, **st)
    axes[0].set_title("(a) Reward head: predicted r̂ at real\nplace-table events (target 1)")
    axes[0].set_ylim(0, 1)
    axes[1].set_title("(b) Data: place-table events\nin the replay buffer so far")
    axes[2].set_title("(c) Actor: π(place_table | s) at real\npre-placement states (log scale)")
    axes[2].set_yscale("log")
    axes[2].axhline(1 / 17, color="#5F5E5A", ls=":", lw=1)
    axes[3].set_title("(d) Imagination: states where place_table's\nadvantage < policy's expected advantage (%)")
    axes[3].axhline(50, color="#5F5E5A", ls=":", lw=1)
    axes[3].set_ylim(0, 100)
    for ax in axes:
        ax.set_xlabel("environment steps (k)")
        ax.grid(alpha=0.25)
        ax.axvspan(20, 60, color="#FAC775", alpha=0.18, lw=0)
    hs = [Line2D([0], [0], marker="o", ms=3.5, label="DreamerV3-12M original (1 run: R24)", **B),
          Line2D([0], [0], marker="o", ms=3.5, label="DreamerV3-12M + RG-SI (1 run: seed 0)", **N),
          ref_handle("(c) uniform policy 1/17   (d) 50%"),
          matplotlib.patches.Patch(color="#FAC775", alpha=0.4, label="early phase 20–60k")]
    legend_below(fig, hs, ncol=4, y=-0.1)
    fig.text(0.5, -0.15, "All panels use the same fixed set of real place-table events from run R24's replay "
             "(48 events for a–b, 64 states for c–d); (b) counts each run's own replay.",
             ha="center", fontsize=8.5, color="#444441")
    save(fig, "fig3_mechanism.png")


# ---------------------------------------------------------------- figure 4: main result
def fig4_main():
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.2))
    rows = [("12M", ["PPO", "DreamerV3-12M", "DreamerV3-12M + RG-SI"]),
            ("1M", ["PPO", "DreamerV3-1M", "DreamerV3-1M + RG-SI"])]
    cols = [("table", "place-table success (%)", 100), ("table|wood", "P(place table | collected wood) (%)", 100),
            ("score", "Crafter score (22 achievements)", 1)]
    for i, (size, names) in enumerate(rows):
        for j, (key, title, scale) in enumerate(cols):
            ax = axes[i, j]
            for n in names:
                line(ax, n, key, scale=scale)
            if i == 0:
                ax.axvline(150, color="#185FA5", ls=(0, (1, 3)), lw=0.9)
            ax.set_title(f"DreamerV3-{size}: {title}")
            ax.set_xlabel("environment steps (k)")
            ax.set_xlim(0, 250)
            if scale == 100:
                ax.set_ylim(0, 100)
            ax.grid(alpha=0.25)
    hs = [handle("PPO"), handle("DreamerV3-12M"), handle("DreamerV3-12M + RG-SI"),
          handle("DreamerV3-1M"), handle("DreamerV3-1M + RG-SI"),
          Line2D([0], [0], color="#185FA5", ls=(0, (1, 3)), lw=0.9, label="12M + RG-SI: 3 seeds ≤150k, seed 0 only after")]
    legend_below(fig, hs, ncol=3, y=-0.09)
    fig.text(0.5, -0.12, "Held-out maps; lines pool the seeds available at each checkpoint (3 per method, "
             "except as marked). Dashed = original, solid = + RG-SI, same colour per model size. "
             "PPO (grey) is a background reference.",
             ha="center", fontsize=8.5, color="#444441")
    fig.tight_layout()
    save(fig, "fig4_main_results.png")


# ---------------------------------------------------------------- figure 5: gate ablation
def fig5_gate():
    internals = json.load(open(os.path.join(TAB, "ext_sil_internals.json")))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))

    def seed0(name, key):
        c = seeds(name).get("seed0", {})
        xs = sorted(c)
        return [x / 1000 for x in xs], [100 * value(c[x], key) for x in xs]

    for ax, names in ((axes[0], ["DreamerV3-12M", "DreamerV3-12M + SI", "DreamerV3-12M + RG-SI"]),
                      (axes[1], ["DreamerV3-1M", "DreamerV3-1M + SI", "DreamerV3-1M + RG-SI"])):
        for n in names:
            xs, ys = seed0(n, "table")
            _, color, ls, lw = M[n]
            ax.plot(xs, ys, color=color, ls=ls, lw=lw, label=n)
        ax.set_xlabel("environment steps (k)")
        ax.set_ylabel("held-out success (%)")
        ax.set_ylim(0, 100)
        ax.set_xlim(0, 250)
        ax.grid(alpha=0.25)
    axes[0].set_title("(a) 12M, seed 0: place-table success")
    axes[1].set_title("(b) 1M, seed 0: place-table success")
    for key, name in (("dreamerv3_size12m_r128_sil_v2/seed0", "DreamerV3-12M + RG-SI"),
                      ("dreamerv3_size1m_r128_sil_v2/seed0", "DreamerV3-1M + RG-SI")):
        pts = internals.get(key, {})
        xs = sorted(pts, key=int)
        _, color, ls, lw = M[name]
        axes[2].plot([int(x) for x in xs], [pts[x]["train/sil/gate"] for x in xs], color=color, lw=lw)
    axes[2].axhline(1.0, color="#5F5E5A", ls="-.", lw=1.6)
    axes[2].text(248, 0.965, "SI (both sizes): fixed at 1", ha="right", va="top", fontsize=8.5, color="#5F5E5A")
    axes[2].set_title("(c) Gate g during training (SI = constant 1)")
    axes[2].set_xlabel("environment steps (k)")
    axes[2].set_ylabel("g")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_xlim(0, 250)
    axes[2].grid(alpha=0.25)
    hs = [handle("DreamerV3-12M", "DreamerV3-12M original"),
          handle("DreamerV3-12M + SI", "DreamerV3-12M + SI (fixed weight g = 1)"),
          handle("DreamerV3-12M + RG-SI"), handle("DreamerV3-1M", "DreamerV3-1M original"),
          handle("DreamerV3-1M + SI", "DreamerV3-1M + SI (fixed weight g = 1)"), handle("DreamerV3-1M + RG-SI")]
    legend_below(fig, hs, ncol=3, y=-0.16)
    fig.text(0.5, -0.2, "Seed 0 only for every curve (the SI ablation has one seed per model size); "
             "the baselines' seed 0 is used for a paired comparison.", ha="center", fontsize=8.5, color="#444441")
    save(fig, "fig5_gate_ablation.png")


# ---------------------------------------------------------------- figure 6: other achievements
def fig6_generality():
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.0))
    cols = [("place_plant", "place plant (consumes a sapling)"),
            ("make_wood_sword", "make wood sword (consumes wood)"),
            ("collect_drink", "collect drink (no resource cost, control)")]
    rows = [("12M", ["PPO", "DreamerV3-12M", "DreamerV3-12M + RG-SI"]),
            ("1M", ["PPO", "DreamerV3-1M", "DreamerV3-1M + RG-SI"])]
    for i, (size, names) in enumerate(rows):
        for j, (key, title) in enumerate(cols):
            ax = axes[i, j]
            for n in names:
                line(ax, n, key, band=False)
            if i == 0:
                ax.axvline(150, color="#185FA5", ls=(0, (1, 3)), lw=0.9)
            ax.set_title(f"DreamerV3-{size}: {title}")
            ax.set_xlabel("environment steps (k)")
            ax.set_ylabel("held-out success (%)")
            ax.set_xlim(0, 250)
            ax.grid(alpha=0.25)
    hs = [handle("PPO"), handle("DreamerV3-12M"), handle("DreamerV3-12M + RG-SI"),
          handle("DreamerV3-1M"), handle("DreamerV3-1M + RG-SI"),
          Line2D([0], [0], color="#185FA5", ls=(0, (1, 3)), lw=0.9, label="12M + RG-SI: 3 seeds ≤150k, seed 0 only after")]
    legend_below(fig, hs, ncol=3, y=-0.08)
    fig.text(0.5, -0.12, "Held-out maps, seeds pooled. Dashed = original, solid = + RG-SI, same colour per model "
             "size; PPO (grey) is a background reference.", ha="center", fontsize=8.5, color="#444441")
    fig.tight_layout()
    save(fig, "fig6_other_achievements.png")


# ---------------------------------------------------------------- summary table
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pooled(name, lo, hi, final=False):
    rows = []
    for c in seeds(name).values():
        for s, rs in c.items():
            if lo <= s <= hi:
                rows += rs
    return rows


def first_sustained(c, thr=0.2):
    xs = sorted(c)
    for a, b in zip(xs, xs[1:]):
        if value(c[a], "table") >= thr and value(c[b], "table") >= thr:
            return f"{a // 1000}k"
    return f">{xs[-1] // 1000}k" if xs else "–"


def summary_table():
    names = ["PPO", "PPO-LSTM", "DQN (3-step)", "DreamerV3-12M", "DreamerV3-12M + SI", "DreamerV3-12M + RG-SI",
             "DreamerV3-1M", "DreamerV3-1M + SI", "DreamerV3-1M + RG-SI"]
    head = ("| Method | seeds | first step with ≥20% success (each seed) | early success 20–100k | "
            "P(table \\| wood) 20–60k | final success 240–250k | Crafter score early → final |")
    lines = [head, "|---|---|---|---|---|---|---|"]
    for n in names:
        ss = seeds(n)
        if not ss:
            continue
        early = pooled(n, 20000, 100000)
        wood = [r for r in pooled(n, 20000, 60000) if unlocked(r, "collect_wood")]
        fin = pooled(n, 240000, 250000)
        k = sum(unlocked(r, "place_table") for r in early)
        elo, ehi = wilson(k, len(early))
        kw = sum(unlocked(r, "place_table") for r in wood)
        kf = sum(unlocked(r, "place_table") for r in fin)
        flo, fhi = wilson(kf, len(fin))
        nfin = len({sd for sd, c in ss.items() if 250000 in c})
        fin_txt = (f"{100 * kf / len(fin):.1f}% [{100 * flo:.0f}–{100 * fhi:.0f}]"
                   + (f" (n={nfin} seed)" if nfin < len(ss) else "")) if fin else "–"
        lines.append(
            f"| {n} | {len(ss)} | {' / '.join(first_sustained(c) for c in ss.values())} | "
            f"{100 * k / len(early):.1f}% [{100 * elo:.0f}–{100 * ehi:.0f}] | "
            f"{100 * kw / len(wood):.0f}% | {fin_txt} | "
            f"{value(early, 'score'):.1f} → {value(fin, 'score'):.1f} |")
    path = os.path.join(TAB, "summary_table.md")
    open(path, "w").write(
        "Held-out maps. Brackets: 95% Wilson intervals over pooled episodes (50 per seed and checkpoint).\n"
        "'early' pools checkpoints 20k–100k; 'final' pools 240k and 250k. PPO-LSTM and DQN (3-step) ran on setup A,\n"
        "all other runs on setup C. 12M + RG-SI seeds 1–2 stop at 150k, so its final value is seed 0 only.\n\n"
        + "\n".join(lines) + "\n")
    print(path)
    print("\n".join(lines))


# ---------------------------------------------------------------- supplementary tables (per seed, diagnostics)
def supplementary_tables():
    """Per-seed table (md + csv) and the diagnostic data behind figure 3 and figure 5 as csv."""
    names = ["PPO", "DreamerV3-12M", "DreamerV3-12M + SI", "DreamerV3-12M + RG-SI",
             "DreamerV3-1M", "DreamerV3-1M + SI", "DreamerV3-1M + RG-SI"]
    head = ["method", "seed", "last checkpoint", "first step with >=20% at two consecutive checkpoints",
            "success 20-100k", "P(table given wood) 20-60k", "success 240-250k", "Crafter score 20-100k",
            "Crafter score 240-250k"]
    rows = []
    for n in names:
        for sd, c in sorted(seeds(n).items()):
            early = [r for s, rs in c.items() if 20000 <= s <= 100000 for r in rs]
            wood = [r for s, rs in c.items() if 20000 <= s <= 60000 for r in rs if unlocked(r, "collect_wood")]
            fin = [r for s, rs in c.items() if 240000 <= s <= 250000 for r in rs]

            def frac(rs, sub):
                k = sum(unlocked(r, "place_table") for r in rs)
                return f"{100 * k / len(rs):.1f}% ({k}/{len(rs)} {sub})" if rs else "–"
            rows.append([n, sd, f"{max(c) // 1000}k", first_sustained(c), frac(early, "episodes"),
                         frac(wood, "episodes with wood"), frac(fin, "episodes") if 250000 in c else "–",
                         f"{value(early, 'score'):.2f}", f"{value(fin, 'score'):.2f}" if 250000 in c else "–"])
    note = ("Held-out maps, one episode per map, 50 maps per checkpoint (every 10k steps). Percentages pool the "
            "checkpoints in the stated range for one seed; brackets give the counts.\n\n")
    md = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join(
        "| " + " | ".join(str(x) for x in r) + " |" for r in rows) + "\n"
    open(os.path.join(TAB, "per_seed_table.md"), "w").write(note + md)
    with open(os.path.join(TAB, "per_seed_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)

    # actor probe (figure 3c-d)
    with open(os.path.join(TAB, "diag_actor_probe.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "ckpt", "n_states", "p_table", "table_below_policy", "adv_table_minus_policy",
                    "rank_table"])
        for run, fn in (("DreamerV3-12M original (R24)", "probe_r24_size12m.json"),
                        ("DreamerV3-12M + RG-SI (seed 0)", "probe_v2s0_size12m.json")):
            for r in json.load(open(os.path.join(TAB, fn)))["rows"]:
                w.writerow([run, r["ckpt"], r["n"], r["p_table"], r["table_below_policy"],
                            r["adv_table_minus_policy"], r["rank_table"]])
    # reward head on real place-table events (figure 3a-b)
    with open(os.path.join(TAB, "diag_reward_head_place_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "ckpt", "n_events", "mean_abs_error", "predicted_r_hat (=1-error)",
                    "recall (r_hat > 0.5)", "place_table_events_in_own_replay"])
        for run, fn in (("DreamerV3-12M original (R24)",
                         os.path.join(ROOT, "results/analysis/step0_reward_head/r24_size12m_reward_head.json")),
                        ("DreamerV3-12M + RG-SI (seed 0)", os.path.join(TAB, "reward_head_v2s0_size12m.json"))):
            for r in json.load(open(fn))["rows"]:
                if r["cat"] == "place_table" and r["where"] == "post":
                    w.writerow([run, r["ckpt"], r["n"], r["mae"], round(1 - r["mae"], 3), r["recall"],
                                r["replay_events_before"]])
    # gate and loss internals (figure 5c)
    internals = json.load(open(os.path.join(TAB, "ext_sil_internals.json")))
    with open(os.path.join(TAB, "diag_gate_internals.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "seed", "step_k", "gate_g", "share_of_steps_with_positive_advantage", "loss_sil",
                    "loss_policy"])
        label = {"dreamerv3_size12m_r128_sil_v1": "DreamerV3-12M + SI", "dreamerv3_size12m_r128_sil_v2":
                 "DreamerV3-12M + RG-SI", "dreamerv3_size1m_r128_sil_v1": "DreamerV3-1M + SI",
                 "dreamerv3_size1m_r128_sil_v2": "DreamerV3-1M + RG-SI"}
        for key in sorted(internals):
            run, sd = key.split("/")
            for step in sorted(internals[key], key=int):
                m = internals[key][step]
                w.writerow([label[run], sd, step, m["train/sil/gate"], m["train/sil/pos_frac"],
                            m["train/loss/sil"], m["train/loss/policy"]])
    print(os.path.join(TAB, "per_seed_table.md"))


def main():
    fig0_recap()
    fig1_problem()   # architecture diagrams: plots/ext_architecture.py
    fig3_mechanism()
    fig4_main()
    fig5_gate()
    fig6_generality()
    summary_table()
    supplementary_tables()


if __name__ == "__main__":
    main()
