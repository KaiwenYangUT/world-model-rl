"""Figures for the team brief (report/rgsi/extension_research_doc_brief.md).

    venv_baseline/bin/python plots/ext_brief_figures.py

Reuses the data loaders of plots/ext_final_figures.py and writes only to figures/extension/brief/;
the figures in figures/extension/final/ are not touched.

Line style rule for every brief figure: one colour per algorithm. An original DreamerV3 model is a
dashed line, the same model with RG-SI is a solid line of the same colour, and the ungated SI
variant is a dash-dot line of the same colour. Model-free baselines are solid (PPO grey, PPO-LSTM
green, DQN amber), the same colours as plots/ext_final_figures.py.

figB0_standard_recap.png     the main project's Standard-reward experiment, all algorithms
figB1_main_results.png       learning curves plus every seed's value in the window each claim uses
figB2_mechanism_loop.png     behaviour -> actor -> replay data -> reward head, the measured chain
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import ext_final_figures as F  # noqa: E402
from ext_final_figures import M, ROOT, TAB, line, seeds, unlocked, untrained, value, wilson  # noqa: E402

OUT = os.path.join(ROOT, "figures", "extension", "brief")
WINDOW = "#FAC775"
INK = "#444441"
REF = "#5F5E5A"
BLUE12, BLUE1 = "#185FA5", "#85B7EB"
GATE = "#BA7517"

# Brief styles: (colour, linestyle, linewidth). Same colour per model, dashed = original, solid = + RG-SI.
STYLE = {
    "PPO": ("#444441", "-", 1.7),
    "PPO-LSTM": ("#3B8C5A", "-", 1.5),
    "DQN (3-step)": ("#C98A1B", "-", 1.6),
    "DreamerV3-12M": (BLUE12, "--", 2.0),
    "DreamerV3-12M (R13→R14)": (BLUE12, "--", 2.0),
    "DreamerV3-12M + RG-SI": (BLUE12, "-", 2.3),
    "DreamerV3-12M + SI": (BLUE12, "-.", 1.9),
    "DreamerV3-1M": (BLUE1, "--", 2.0),
    "DreamerV3-1M + RG-SI": (BLUE1, "-", 2.3),
    "DreamerV3-1M + SI": (BLUE1, "-.", 2.0),
}
for _n, (_c, _ls, _lw) in STYLE.items():
    M[_n] = (M[_n][0], _c, _ls, _lw)  # in-process only; ext_final_figures.py keeps its own styles

LABEL = {"DreamerV3-12M": "DreamerV3-12M (original)", "DreamerV3-12M (R13→R14)": "DreamerV3-12M",
         "DreamerV3-1M": "DreamerV3-1M (original)"}


def handle(name, label=None):
    c, ls, lw = STYLE[name]
    return Line2D([0], [0], color=c, ls=ls, lw=lw, label=label or LABEL.get(name, name))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(path)


def window_rows(c, lo, hi):
    return [r for s, rs in c.items() if lo <= s <= hi for r in rs]


def table_rate(rows):
    return sum(unlocked(r, "place_table") for r in rows), len(rows)


def bar(ax, x, name, k, n, width, kind):
    """A pooled bar with its 95% Wilson interval.

    kind: 'filled' (model-free / + RG-SI), 'hatched' (original DreamerV3, matches its dashed line),
    'outline' (recap figure: early window, as opposed to the filled end window)."""
    c = STYLE[name][0]
    p = 100 * k / n
    lo, hi = wilson(k, n)
    if kind == "filled":
        ax.bar(x, p, width=width, color=c, alpha=0.35, edgecolor=c, lw=1.2)
    elif kind == "hatched":
        ax.bar(x, p, width=width, color="white", edgecolor=c, hatch="///", lw=1.2, ls="--")
    else:
        ax.bar(x, p, width=width, color="white", edgecolor=c, lw=1.6)
    ax.errorbar(x, p, yerr=[[p - 100 * lo], [100 * hi - p]], color=INK, lw=1.1, capsize=3)
    return p, 100 * hi


# ---------------------------------------------------------------- B0: Standard-reward recap, all algorithms
# The recap compares algorithms, not original vs improved, so every line is solid and each algorithm
# gets its own colour (checked with the dataviz palette validator: CVD and normal-vision separation pass).
RECAP = {"PPO": "#444441", "PPO-LSTM": "#3B8C5A", "DQN (3-step)": "#C98A1B",
         "DreamerV3-12M (R13→R14)": BLUE12, "DreamerV3-1M": BLUE1}


def figB0_recap():
    F.LIMIT["max"] = 500000
    names = ["PPO", "PPO-LSTM", "DQN (3-step)", "DreamerV3-12M (R13→R14)", "DreamerV3-1M"]
    saved = {n: (M[n], STYLE[n]) for n in names}
    for n in names:
        M[n] = (M[n][0], RECAP[n], "-", 1.9)
        STYLE[n] = (RECAP[n], "-", 1.9)
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6), gridspec_kw={"width_ratios": [1.25, 1, 1.05]})
    # (a) success over 500k
    ax = axes[0]
    ax.axvspan(20, 100, color=WINDOW, alpha=0.22, lw=0)
    for n in names:
        line(ax, n, "table", label=n)
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 100)
    ax.set_xlabel("environment steps (k)")
    ax.set_ylabel("held-out place-table success (%)")
    ax.set_title("(a) Place-table success during training")
    # (b) early vs final, pooled over 3 seeds
    ax = axes[1]
    print("recap: early 20-100k | final 490-500k")
    for i, n in enumerate(names):
        rows = [r for c in seeds(n).values() for r in window_rows(c, 20000, 100000)]
        k, m = table_rate(rows)
        p, top = bar(ax, i - 0.2, n, k, m, 0.36, "outline")
        ax.text(i - 0.2, top + 1.5, f"{p:.0f}", ha="center", fontsize=8.5, color=INK)
        rows2 = [r for c in seeds(n).values() for r in window_rows(c, 490000, 500000)]
        k2, m2 = table_rate(rows2)
        p2, top2 = bar(ax, i + 0.2, n, k2, m2, 0.36, "filled")
        ax.text(i + 0.2, top2 + 1.5, f"{p2:.0f}", ha="center", fontsize=8.5, color=INK)
        print(f"  {n}: {p:.1f}% (n={m}) | {p2:.1f}% (n={m2})")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(["PPO", "PPO-LSTM", "DQN\n(3-step)", "DreamerV3\n12M", "DreamerV3\n1M"], fontsize=8.3)
    ax.set_ylim(0, 100)
    ax.set_ylabel("held-out place-table success (%)")
    ax.set_title("(b) Early 20–100k (outline) vs end 490–500k (filled)")
    # (c) avoidance: P(table | wood), first 150k
    F.LIMIT["max"] = 150000
    F._cache.clear()
    ax = axes[2]
    ax.axvspan(20, 60, color=WINDOW, alpha=0.22, lw=0)
    for n in names:
        line(ax, n, "table|wood")
    ax.axhline(100 * untrained("table|wood"), color=REF, ls=":", lw=1)
    ax.text(148, 100 * untrained("table|wood") + 2, "untrained policy", ha="right", fontsize=8, color=REF)
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 100)
    ax.set_xlabel("environment steps (k)")
    ax.set_ylabel("%")
    ax.set_title("(c) Episodes that collected wood:\nshare that also placed a table")
    for a in axes:
        a.grid(alpha=0.25)
    hs = [handle(n, n.replace(" (R13→R14)", "")) for n in names] + [
        Patch(color=WINDOW, alpha=0.4, label="early window: 20–100k in (a), 20–60k in (c)")]
    F.legend_below(fig, hs, ncol=6, y=-0.1)
    fig.text(0.5, -0.15, "Main project, Standard reward, 3 seeds per method, 50 held-out maps per evaluation. "
             "Lines and bars pool the 3 seeds; error bars are 95% Wilson intervals. DreamerV3 here is the "
             "original algorithm.", ha="center", fontsize=8.5, color=INK)
    save(fig, "figB0_standard_recap.png")
    for n, (m, st) in saved.items():
        M[n], STYLE[n] = m, st
    F.LIMIT["max"] = F.MAX_STEP
    F._cache.clear()


# ---------------------------------------------------------------- B1: main results
def seed_panel(ax, names, labels, lo, hi, title):
    """One column per method: pooled bar with 95% Wilson interval, one dot per seed."""
    for i, n in enumerate(names):
        c = STYLE[n][0]
        per, K, N = [], 0, 0
        for sd, cc in sorted(seeds(n).items()):
            if hi not in cc:
                continue
            k, m = table_rate(window_rows(cc, lo, hi))
            per.append(100 * k / m)
            K, N = K + k, N + m
        p, top = bar(ax, i, n, K, N, 0.6, "hatched" if STYLE[n][1] == "--" else "filled")
        offs = [-0.13, 0.0, 0.13][:len(per)] if len(per) > 1 else [0.0]
        ax.scatter([i + o for o in offs], per, s=42, color=c, edgecolor="white", lw=1.2, zorder=3)
        ax.text(i, max([top] + per) + 3, f"{p:.1f}%", ha="center", va="bottom", fontsize=9.5, color=INK)
        ax.text(i, -0.115, f"{len(per)} seed" + ("s" if len(per) > 1 else ""), transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color="#888780")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_ylabel("held-out success (%)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)


def figB1_main():
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0, 0]
    ax.axvspan(20, 100, color=WINDOW, alpha=0.22, lw=0)
    for n in ["PPO", "DreamerV3-12M", "DreamerV3-12M + RG-SI"]:
        line(ax, n, "table")
    total, full, cut = F.coverage("DreamerV3-12M + RG-SI")
    if 0 < full < total:  # only while some seeds stop before 250k
        ax.axvline(cut / 1000, color=BLUE12, ls=(0, (1, 3)), lw=0.9)
        ax.text(cut / 1000 + 2, 4, f"after {cut // 1000}k: RG-SI {full} of {total} seeds", fontsize=8, color=BLUE12)
    ax.set_title("(a) DreamerV3-12M: place-table success")
    seed_panel(axes[0, 1], ["PPO", "DreamerV3-12M", "DreamerV3-12M + RG-SI"], ["PPO", "12M original", "12M + RG-SI"],
               20000, 100000, "(b) 12M, early window 20–100k")
    ax = axes[1, 0]
    ax.axvspan(240, 250, color=WINDOW, alpha=0.45, lw=0)
    for n in ["PPO", "DreamerV3-1M", "DreamerV3-1M + RG-SI"]:
        line(ax, n, "table")
    ax.set_title("(c) DreamerV3-1M: place-table success")
    seed_panel(axes[1, 1], ["PPO", "DreamerV3-1M", "DreamerV3-1M + RG-SI"], ["PPO", "1M original", "1M + RG-SI"],
               240000, 250000, "(d) 1M, final window 240–250k")
    for ax in (axes[0, 0], axes[1, 0]):
        ax.set_xlim(0, 250)
        ax.set_ylim(0, 100)
        ax.set_xlabel("environment steps (k)")
        ax.set_ylabel("held-out success (%)")
        ax.grid(alpha=0.25)
    hs = [handle("PPO"), handle("DreamerV3-12M"), handle("DreamerV3-12M + RG-SI"),
          handle("DreamerV3-1M"), handle("DreamerV3-1M + RG-SI"),
          Patch(color=WINDOW, alpha=0.4, label="window used in (b) / (d)"),
          Line2D([0], [0], color=INK, marker="o", ls="", ms=6, label="dot = one seed; bar = pooled, 95% Wilson CI")]
    F.legend_below(fig, hs, ncol=4, y=-0.06)
    fig.tight_layout(h_pad=2.5)
    save(fig, "figB1_main_results.png")


# ---------------------------------------------------------------- B2: mechanism chain
def figB2_mechanism():
    rh_b = json.load(open(os.path.join(ROOT, "results/analysis/step0_reward_head/r24_size12m_reward_head.json")))["rows"]
    rh_n = json.load(open(os.path.join(TAB, "reward_head_v2s0_size12m.json")))["rows"]
    pr_b = json.load(open(os.path.join(TAB, "probe_r24_size12m.json")))["rows"]
    pr_n = json.load(open(os.path.join(TAB, "probe_v2s0_size12m.json")))["rows"]
    gate = json.load(open(os.path.join(TAB, "ext_sil_internals.json")))["dreamerv3_size12m_r128_sil_v2/seed0"]
    base = dict(color=BLUE12, ls="--", lw=2.0, marker="o", ms=4)
    ours = dict(color=BLUE12, ls="-", lw=2.3, marker="o", ms=4)
    XMAX = 150
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))

    ax = axes[0]
    for n in ["PPO", "DreamerV3-12M", "DreamerV3-12M + RG-SI"]:
        line(ax, n, "table|wood")
    ax.axhline(100 * untrained("table|wood"), color=REF, ls=":", lw=1)
    ax.set_ylim(0, 100)
    ax.set_ylabel("%")
    ax.set_title("(a) Behaviour (3 seeds): P(place table |\ncollected wood in the episode)")

    def rh(rows, key):
        pts = sorted((r["ckpt"] / 1000, r[key]) for r in rows
                     if r["cat"] == "place_table" and r["where"] == "post" and r["ckpt"] <= XMAX * 1000)
        return [p[0] for p in pts], [p[1] for p in pts]

    ax = axes[1]
    for rows, st in ((pr_b, base), (pr_n, ours)):
        rows = [r for r in rows if r["ckpt"] <= XMAX * 1000]
        ax.plot([r["ckpt"] / 1000 for r in rows], [r["p_table"] for r in rows], **st)
    ax.set_yscale("log")
    ax.axhline(1 / 17, color=REF, ls=":", lw=1)
    ax.text(3, 1 / 17 * 1.15, "uniform 1/17", ha="left", va="bottom", fontsize=8, color=REF)
    ax.set_title("(b) Actor (1 run each): π(place_table | s)\nat real states just before a placement")

    ax = axes[2]
    for rows, st in ((rh_b, base), (rh_n, ours)):
        xs, ev = rh(rows, "replay_events_before")
        ax.plot(xs, ev, **st)
    ax.set_title("(c) Data (1 run each): place-table\nevents in the replay buffer so far")

    ax = axes[3]
    for rows, st in ((rh_b, base), (rh_n, ours)):
        xs, mae = rh(rows, "mae")
        ax.plot(xs, [1 - m for m in mae], **st)
    gx = sorted((int(x) for x in gate if int(x) <= XMAX))
    ax.plot(gx, [gate[str(x)]["train/sil/gate"] for x in gx], color=GATE, ls=(0, (1, 1.5)), lw=1.8)
    ax.text(103, 0.24, "weight g (RG-SI)", fontsize=8.5, color=GATE)
    ax.set_ylim(0, 1)
    ax.set_title("(d) Reward head (1 run each): predicted r̂\nat real place-table events (target 1)")

    for ax in axes:
        ax.set_xlim(0, XMAX + 5)
        ax.set_xlabel("environment steps (k)")
        ax.grid(alpha=0.25)
        ax.axvspan(20, 60, color=WINDOW, alpha=0.22, lw=0)
    hs = [handle("PPO"), handle("DreamerV3-12M", "DreamerV3-12M original (b–d: run R24)"),
          handle("DreamerV3-12M + RG-SI", "DreamerV3-12M + RG-SI (b–d: seed 0)"),
          Line2D([0], [0], color=GATE, lw=1.8, ls=(0, (1, 1.5)), label="weight g: mean error over all reward events"),
          Line2D([0], [0], color=REF, ls=":", lw=1, label="untrained policy (a) / uniform policy (b)"),
          Patch(color=WINDOW, alpha=0.4, label="early phase 20–60k")]
    F.legend_below(fig, hs, ncol=3, y=-0.17)
    fig.text(0.5, -0.22, "(b)–(d) use the same fixed real place-table events and pre-placement states from run R24's "
             "replay (48 events, 64 states); (c) counts each run's own replay.", ha="center", fontsize=8.5, color=INK)
    save(fig, "figB2_mechanism_loop.png")


if __name__ == "__main__":
    figB0_recap()
    figB1_main()
    figB2_mechanism()
