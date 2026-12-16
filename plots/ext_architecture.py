"""Architecture diagrams for the RG-SI extension.

    venv_baseline/bin/python plots/ext_architecture.py

fig2a_dreamerv3_original.png : DreamerV3 learning pathways (unchanged parts only).
fig2b_dreamerv3_rgsi.png     : the same layout plus the new real-experience actor branch (RG-SI).
Both figures share every coordinate, so the reader can compare them directly.

Notation follows the DreamerV3 paper (Hafner et al.): observation x_t, action a_t, reward r_t,
continue flag c_t, model state s_t = (h_t, z_t), encoder q_phi, reward head r̂_t, continue head ĉ_t,
decoder x̂_t, actor pi_theta, critic v_psi, imagined lambda-return R^lambda_t, return scale S.
R^rep_t is the lambda-return of real rewards on a replay sequence that the official code computes
for its replay value loss (repval); it bootstraps with the imagined R^lambda at each replay state.
Colours: original DreamerV3 in slate blue-grey, the new RG-SI branch in burnt orange.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures", "extension", "final")

# original DreamerV3: cool slate
G_FC, G_EC, G_TX = "#E9EEF4", "#6A7F96", "#1F2A37"
P_FC, P_EC, P_TX = "#F6F8FB", "#8CA0B5", "#3E5066"
ARROW = "#4F6379"
# new in this work (RG-SI): warm burnt orange
N_FC, N_EC = "#FCE9DA", "#C2571A"
N_PFC, N_TX = "#FFF7F0", "#A9470F"
SUB = "#3D4650"


def box(ax, x, y, w, h, title, sub=None, fc=G_FC, ec=G_EC, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.3,
                                zorder=3))
    if sub:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=fs, fontweight="bold",
                color=G_TX, zorder=4)
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=fs - 1.3, color=SUB,
                zorder=4, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=G_TX,
                zorder=4, linespacing=1.3)


def panel(ax, x0, y0, x1, y1, title, ec=P_EC, fc=P_FC, tc=P_TX):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=fc, ec=ec, lw=1.0, ls=(0, (4, 3)), zorder=1))
    ax.text(x0 + 0.15, y0 + 0.12, title, ha="left", va="bottom", fontsize=10.5, fontweight="bold", color=tc, zorder=2)


def path(ax, pts, color=ARROW, ls="-", lw=1.5, label=None, seg=0, off=(0, 0.08), ha="center", va="bottom", fs=8.8):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, ls=ls, lw=lw, solid_capstyle="butt", zorder=2)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=1, zorder=2))
    if label:
        a, b = pts[seg], pts[seg + 1]
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], label, ha=ha, va=va, fontsize=fs,
                color=color, zorder=5, linespacing=1.3,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))


def draw_original(ax):
    # ① interaction
    box(ax, 0.6, 6.4, 2.4, 1.1, "Environment", "Crafter")
    box(ax, 0.6, 3.6, 2.4, 1.4, "Replay buffer", "real sequences\n$(x_t,\\ a_t,\\ r_t,\\ c_t)$")
    # ② world-model learning
    panel(ax, 3.6, 2.8, 9.3, 8.3, "② World-model learning (real replay sequences)")
    box(ax, 3.9, 5.2, 1.6, 1.3, "Encoder", "$q_\\phi(z_t \\mid h_t, x_t)$")
    box(ax, 5.9, 5.0, 1.6, 1.7, "RSSM", "model state\n$s_t = (h_t, z_t)$")
    box(ax, 7.8, 6.6, 1.3, 0.8, "Decoder $\\hat{x}_t$", None, fs=9)
    box(ax, 7.8, 5.45, 1.3, 0.8, "Continue\nhead $\\hat{c}_t$", None, fs=9)
    box(ax, 7.8, 4.3, 1.3, 0.8, "Reward\nhead $\\hat{r}_t$", None, fs=9)
    ax.text(6.45, 3.95, "loss: $\\mathcal{L}_{\\mathrm{pred}}(\\hat{x}_t, \\hat{r}_t, \\hat{c}_t)"
            " + \\mathcal{L}_{\\mathrm{dyn}} + \\mathcal{L}_{\\mathrm{rep}}$", ha="center", fontsize=9, color=SUB)
    path(ax, [(5.5, 5.85), (5.9, 5.85)])
    path(ax, [(7.5, 6.3), (7.8, 7.0)])
    path(ax, [(7.5, 5.85), (7.8, 5.85)])
    path(ax, [(7.5, 5.3), (7.8, 4.7)])
    # ③ behaviour learning in imagination
    panel(ax, 9.7, 2.8, 15.7, 8.3, "③ Behaviour learning in imagination")
    box(ax, 10.0, 6.1, 2.9, 1.4, "Imagined rollouts",
        "$H = 15$ steps from every $s_t$\nRSSM prior, $\\hat{r}_t$, $\\hat{c}_t$")
    box(ax, 10.0, 3.6, 2.9, 1.3, "Imagined λ-returns", "$R^{\\lambda}_t$ from $\\hat{r}_t$, $\\hat{c}_t$, $v_\\psi$")
    box(ax, 13.4, 6.1, 2.0, 1.4, "Actor $\\pi_\\theta$", "$a_t \\sim \\pi_\\theta(a_t \\mid s_t)$")
    box(ax, 13.4, 3.6, 2.0, 1.3, "Critic $v_\\psi$",
        "regresses $R^{\\lambda}_t$ (imagined)\nand $R^{\\mathrm{rep}}_t$ (replay)")
    path(ax, [(11.45, 6.1), (11.45, 4.9)])
    path(ax, [(13.4, 6.8), (12.9, 6.8)], label="actions\n$a_t \\sim \\pi_\\theta$", off=(0.0, 0.08))
    path(ax, [(12.9, 4.25), (13.4, 4.25)])
    path(ax, [(12.9, 4.75), (13.6, 6.1)],
         label="REINFORCE, advantage\n$(R^{\\lambda}_t - v_\\psi(s_t))\\,/\\,\\max(1, S)$",
         seg=0, off=(0.45, -0.34), ha="left", va="bottom", fs=8.5)
    # flows between stages
    path(ax, [(1.8, 6.4), (1.8, 5.0)], label="$x_t,\\ r_t,\\ c_t$", off=(0.5, -0.1))
    path(ax, [(3.0, 4.6), (3.45, 4.6), (3.45, 5.85), (3.9, 5.85)], label="train", seg=0, off=(0.0, 0.05))
    path(ax, [(6.7, 6.7), (6.7, 8.7), (11.45, 8.7), (11.45, 7.5)], label="start states $s_t$", seg=1, off=(0, 0.05))
    path(ax, [(2.4, 3.6), (2.4, 2.4), (14.4, 2.4), (14.4, 3.6)])
    ax.text(2.65, 2.32, "repval (original): the critic also regresses $R^{\\mathrm{rep}}_t$,\n"
            "the λ-return of real rewards on the replay states $s_t$", ha="left", va="top", fontsize=8.8,
            color=ARROW, linespacing=1.35, zorder=5)
    path(ax, [(14.4, 7.5), (14.4, 9.2), (0.25, 9.2), (0.25, 6.95), (0.6, 6.95)],
         label="① act in the environment with $\\pi_\\theta$, store transitions", seg=1, off=(0, 0.05))


def draw_rgsi(ax):
    draw_original(ax)
    panel(ax, 3.6, -3.6, 15.7, 1.5, "④ NEW (RG-SI): behaviour learning from real experience",
          ec=N_EC, fc=N_PFC, tc=N_TX)
    box(ax, 4.0, -0.75, 3.1, 1.25, "Replay return $R^{\\mathrm{rep}}_t$", "reused from repval\n(real rewards $r_t$)",
        fc=N_FC, ec=N_EC, fs=9.5)
    box(ax, 4.0, -2.9, 3.1, 1.25, "Critic value $v_\\psi(s_t)$", "same critic, replay state $s_t$\n(no gradient)",
        fc=N_FC, ec=N_EC, fs=9.5)
    box(ax, 7.8, -1.8, 3.0, 1.25, "Self-imitation advantage",
        "$A^{+}_t = \\max(R^{\\mathrm{rep}}_t - v_\\psi(s_t),\\ 0)\\,/\\,\\max(1, S)$\nonly better than expected",
        fc=N_FC, ec=N_EC, fs=9.5)
    box(ax, 11.5, -0.75, 3.8, 1.25, "Reliability gate $g$",
        "$g = \\mathrm{mean}_{t \\in E}\\ \\min(|\\hat{r}_t - r_t|,\\ 1)$\n"
        "$E = \\{t : |r_t| > 0.5\\}$;  SI ablation: $g = 1$",
        fc=N_FC, ec=N_EC, fs=9.5)
    box(ax, 11.5, -2.9, 3.8, 1.25, "Self-imitation loss",
        "$\\mathcal{L}_{\\mathrm{SI}} = -\\,g \\cdot \\mathrm{mean}_t\\,[A^{+}_t \\log \\pi_\\theta(a_t \\mid s_t)]$\n"
        "$a_t$: action actually taken in the replay",
        fc=N_FC, ec=N_EC, fs=9.5)
    # inputs: branch off the repval flow (replay states s_t, real a_t, r_t and R^rep_t), all stop-gradient
    ax.plot([2.4], [2.4], "o", color=N_EC, ms=6, zorder=4)
    path(ax, [(2.4, 2.4), (2.4, -0.12), (4.0, -0.12)], color=N_EC, lw=1.6,
         label="replay sequence\n(no gradient):\n$s_t,\\ a_t,\\ r_t,\\ R^{\\mathrm{rep}}_t$", seg=0,
         off=(-0.15, -0.95), ha="right")
    path(ax, [(2.4, -0.12), (2.4, -2.27), (4.0, -2.27)], color=N_EC, lw=1.6)
    path(ax, [(9.1, 4.7), (9.5, 4.7), (9.5, 1.95), (13.4, 1.95), (13.4, 0.5)], color=N_EC, ls="--", lw=1.5,
         label="$\\hat{r}_t$ on replay states $s_t$ (no gradient)", seg=2, off=(0.4, -0.45))
    # inside the new branch
    path(ax, [(7.1, -0.12), (7.45, -0.12), (7.45, -1.0), (7.8, -1.0)], color=N_EC, lw=1.5)
    path(ax, [(7.1, -2.27), (7.45, -2.27), (7.45, -1.5), (7.8, -1.5)], color=N_EC, lw=1.5)
    path(ax, [(10.8, -1.6), (11.5, -2.1)], color=N_EC, lw=1.5)
    path(ax, [(13.4, -0.75), (13.4, -1.65)], color=N_EC, lw=1.5, label="$g$", off=(0.2, -0.14), va="bottom")
    # the one new gradient path: into the actor only
    path(ax, [(15.3, -2.27), (16.15, -2.27), (16.15, 6.8), (15.4, 6.8)], color=N_EC, lw=2.8,
         label="new gradient\nto the actor\n$\\pi_\\theta$ only", seg=1, off=(0.15, -0.7), ha="left")


def legend(fig, with_new, y=-0.03):
    hs = [Patch(fc=G_FC, ec=G_EC, label="DreamerV3 module (original, unchanged)"),
          Line2D([0], [0], color=ARROW, lw=1.5, label="original data / learning-signal flow")]
    if with_new:
        hs += [Patch(fc=N_FC, ec=N_EC, label="new in this work (RG-SI)"),
               Line2D([0], [0], color=N_EC, lw=1.6, label="new data flow (replay, no gradient)"),
               Line2D([0], [0], color=N_EC, lw=1.5, ls="--", label="new read-only signal (no gradient)"),
               Line2D([0], [0], color=N_EC, lw=2.8, label="new gradient path (actor only)")]
    fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, y))


def main():
    os.makedirs(OUT, exist_ok=True)
    fig, ax = plt.subplots(figsize=(16, 6.4))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(2.0, 9.6)
    ax.axis("off")
    draw_original(ax)
    legend(fig, False)
    fig.savefig(os.path.join(OUT, "fig2a_dreamerv3_original.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(16.8, 10.8))
    ax.set_xlim(0, 17.3)
    ax.set_ylim(-3.9, 9.6)
    ax.axis("off")
    draw_rgsi(ax)
    legend(fig, True, y=0.0)
    fig.savefig(os.path.join(OUT, "fig2b_dreamerv3_rgsi.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
