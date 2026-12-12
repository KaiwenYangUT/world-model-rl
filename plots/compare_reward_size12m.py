"""T34: audit imported tables and compare size12m reward settings without new games.

    venv_baseline/bin/python plots/compare_reward_size12m.py

Writes derived tables, an English interpretation and one figure. Source tables/models are
read-only. The three-seed final comparison uses R14; the full learning-curve comparison
uses the uninterrupted T32 seed 0, avoiding R14's partial-range AUC and unresolved history.
"""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlproj.eval.harness import eval_world_seeds
from rlproj.eval.metrics import area_under_curve, wilson_ci
from rlproj.utils.config import load_config
from plots.summarize_results import summarize_method

EXP = "ablation_sparse_size12m_cuda_500k"
OUT = ROOT / "results" / EXP
RUNS = {
    "sparse": ("ablation_sparse_dreamer_size12m_r128_cuda_500k.yaml", [0, 1, 2]),
    "standard_historical": ("dreamer_size12m_r128_cuda_500k_resume.yaml", [0, 1, 2]),
    "standard_fresh": ("dreamer_size12m_r128_cuda_500k_scratch.yaml", [0]),
}
SPLITS = ("train", "heldout")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_run(name, config_name, seeds):
    config_path = ROOT / "configs" / config_name
    cfg = load_config(config_path)
    sources = [config_path]
    data = {}
    for seed in seeds:
        directory = ROOT / "results" / cfg["exp"] / cfg["method"] / f"seed{seed}"
        ep = read(directory / "eval_episodes.csv")
        ag = read(directory / "eval.csv")
        sources += [directory / f for f in ("eval_episodes.csv", "eval.csv", "meta.json", "eval_meta.json")]
        for filename in ("meta.json", "eval_meta.json"):
            meta = json.loads((directory / filename).read_text())
            check(meta["config"] == cfg, f"Stored config differs: {directory / filename}")
            check(meta["seed"] == seed, f"Wrong seed: {directory}")
        groups = defaultdict(list)
        for e in ep:
            groups[int(e["ckpt_env_steps"]), e["split"]].append(e)
        steps = sorted({step for step, _ in groups})
        check(steps[-2:] == [490000, 500000], f"Missing final checkpoints: {directory}")
        if name != "standard_historical":
            check(steps == list(range(0, 500001, 10000)), f"Incomplete full curve: {directory}")
        index = {(int(a["ckpt_env_steps"]), a["split"], a["target"]): a for a in ag}
        check(len(index) == len(ag), f"Duplicate aggregate rows: {directory}")
        expected_keys = {(step, split, target) for step in steps for split in SPLITS
                         for target in ("collect_wood", "place_table", "make_wood_pickaxe")}
        check(set(index) == expected_keys, f"Unexpected aggregate grid: {directory}")
        check(set(groups) == {(step, split) for step in steps for split in SPLITS},
              f"Unexpected episode grid: {directory}")
        for (step, split), eps in groups.items():
            check(len(eps) == 50, f"Wrong episode count: {directory} {step} {split}")
            ordered = sorted(eps, key=lambda e: int(e["episode"]))
            check([int(e["episode"]) for e in ordered] == list(range(50)), "Duplicate/missing episodes")
            check([int(e["world_seed"]) for e in ordered] == eval_world_seeds(split, 50, 1234),
                  f"World order differs from shared harness: {directory}")
            for e in eps:
                length = int(e["length"])
                check(0 < length <= 10000, "Invalid episode length")
                check(e["terminated"] in ("True", "False") and e["truncated"] in ("True", "False"), "Invalid ending flags")
                check((e["terminated"] == "True") != (e["truncated"] == "True"), "Invalid ending combination")
                for key, value in e.items():
                    if key.startswith("first_"):
                        check(int(value) == -1 or 0 < int(value) <= length, "Invalid achievement time")
                if name == "sparse":
                    success = int(e["first_place_table"]) >= 0
                    check(float(e["return"]) == float(success), "Sparse reward/target mismatch")
                    if success:
                        check(int(e["first_place_table"]) == length and e["terminated"] == "True", "Sparse success did not terminate")
            for target in ("collect_wood", "place_table", "make_wood_pickaxe"):
                a = index[step, split, target]
                successes = [e for e in eps if int(e[f"first_{target}"]) >= 0]
                lo, hi = wilson_ci(len(successes), 50)
                expected = dict(success_rate=len(successes)/50, success_ci_lo=lo, success_ci_hi=hi,
                                mean_return=np.mean([float(e["return"]) for e in eps]),
                                mean_len=np.mean([int(e["length"]) for e in eps]))
                if successes:
                    expected["mean_steps_to_success"] = np.mean([int(e[f"first_{target}"]) for e in successes])
                else:
                    check(a["mean_steps_to_success"] == "", "Unexpected success time")
                check(int(a["n_episodes"]) == 50 and int(a["seed"]) == seed and a["exp"] == cfg["exp"]
                      and a["method"] == cfg["method"] and a["reward_mode"] == cfg["env"]["reward_mode"], "Aggregate identity mismatch")
                check(all(abs(float(a[k])-round(float(v), 2 if k in ("mean_len", "mean_steps_to_success") else 4)) < 1e-9
                          for k, v in expected.items()),
                      f"Episode/aggregate mismatch: {directory} {step} {split} {target}")
        data[seed] = dict(episodes=ep, groups=groups, steps=steps)
    return cfg, data, sources


def final_row(name, data, split, seed=None):
    chosen = data.values() if seed is None else [data[seed]]
    eps = [e for d in chosen for e in d["episodes"]
           if e["split"] == split and int(e["ckpt_env_steps"]) in (490000, 500000)]
    k = sum(int(e["first_place_table"]) >= 0 for e in eps)
    lo, hi = wilson_ci(k, len(eps))
    return dict(run=name, seed="pooled" if seed is None else seed, split=split,
                n_seeds=len(data) if seed is None else 1, final_checkpoints="490000;500000",
                n=len(eps), successes=k, success_rate=k/len(eps), ci_lo=lo, ci_hi=hi,
                mean_return=float(np.mean([float(e["return"]) for e in eps])))


def curve(data, split, seed):
    d = data[seed]
    x = d["steps"]
    y = [np.mean([int(e["first_place_table"]) >= 0 for e in d["groups"][step, split]]) for step in x]
    return np.array(x), np.array(y)


def narrative_metrics(pooled, by_seed, learning):
    """Generate numerical prose from the computed tables, including changed future inputs."""
    results = {(r['run'], r['split']): r for r in pooled}
    efficiency = {(r['run'], r['seed'], r['split']): r for r in learning}
    st, sh = results['sparse', 'train'], results['sparse', 'heldout']
    ht, hh = results['standard_historical', 'train'], results['standard_historical', 'heldout']
    heldout_seeds = sorted((r for r in by_seed if r['run'] == 'sparse' and r['split'] == 'heldout'),
                           key=lambda r: r['seed'])

    def crossing(value):
        return 'not reached' if value is None else f'{value:,}'

    def crossing_range(split):
        values = [r['first_checkpoint_at_50pct'] for r in learning
                  if r['run'] == 'sparse' and r['split'] == split]
        reached = [v for v in values if v is not None]
        if not reached:
            return 'not reached'
        result = crossing(min(reached))
        if min(reached) != max(reached):
            result += '–' + crossing(max(reached))
        if len(reached) != len(values):
            result += f' ({len(values)-len(reached)} seeds did not reach it)'
        return result

    sparse0 = [efficiency['sparse', 0, s] for s in SPLITS]
    standard0 = [efficiency['standard_fresh', 0, s] for s in SPLITS]
    gap = 100 * (st['success_rate'] - sh['success_rate'])
    return dict(
        final=(f"Sparse final success is {100*st['success_rate']:.1f}% train / "
               f"{100*sh['success_rate']:.1f}% held-out; historical Standard is "
               f"{100*ht['success_rate']:.1f}% / {100*hh['success_rate']:.1f}%. "
               f"The observed changes are {100*(st['success_rate']-ht['success_rate']):+.1f} "
               f"and {100*(sh['success_rate']-hh['success_rate']):+.1f} percentage points. "
               'Sparse held-out results by seed are ' + ', '.join(
                   f"{100*r['success_rate']:.1f}%" for r in heldout_seeds) +
               f'. The train–held-out gap is {gap:.1f} points. These are descriptive results '
               'for the available runs, not an isolated causal effect.'),
        thresholds=(f'First observed 50% crossings across Sparse seeds: train '
                    f'{crossing_range("train")} steps; held-out {crossing_range("heldout")} steps. '
                    f'Fresh Standard seed 0 crosses at '
                    f'{crossing(standard0[0]["first_checkpoint_at_50pct"])} / '
                    f'{crossing(standard0[1]["first_checkpoint_at_50pct"])} steps '
                    '(train / held-out). These are learning-per-game-step observations, not '
                    'training speed in seconds. A first crossing on the checkpoint grid does '
                    'not imply success remains above 50% afterward.'),
        auc=(f'Seed-0 full 0–500k success AUC is {100*sparse0[0]["auc_success"]:.2f}% / '
             f'{100*sparse0[1]["auc_success"]:.2f}% for Sparse, versus '
             f'{100*standard0[0]["auc_success"]:.2f}% / '
             f'{100*standard0[1]["auc_success"]:.2f}% for fresh Standard (train / held-out). '
             'AUC is the average success rate across the training budget, using trapezoid '
             'integration of unsmoothed curves. Other per-seed values are in '
             '`learning_efficiency.csv`. R14-only partial-range AUC is not compared with '
             'these full curves; unresolved R13 seed-2 history is not needed here.'),
        rq2=(f'- **RQ2:** report {100*sh["success_rate"]:.1f}% held-out success and '
             f'a {gap:.1f}-point gap as supporting evidence. This is not a training-world-count '
             'experiment and does not close T39b.'),
    )


def main():
    loaded = {name: load_run(name, *args) for name, args in RUNS.items()}
    sparse_cfg = loaded["sparse"][0]
    for name, (cfg, _, _) in loaded.items():
        check(cfg["dreamer_flags"] == sparse_cfg["dreamer_flags"], f"Training flags differ: {name}")
        check(cfg["eval"] == sparse_cfg["eval"] and cfg["ckpt_every_steps"] == 10000, "Evaluation protocol differs")
        env = dict(cfg["env"], train_pool=cfg["env"].get("train_pool", 50))
        env["reward_mode"] = "sparse"
        check(env == sparse_cfg["env"], f"Environment differs beyond reward/termination: {name}")
    imported = json.loads((OUT / "import_validation.json").read_text())
    for rec in imported["seed_records"]:
        d = OUT / sparse_cfg["method"] / f"seed{rec['seed']}"
        check(all(sha(d/f) == h for f, h in rec["result_sha256"].items()), "Imported result checksum differs")
    # Check the original cloud summary against the project's own summarizer in memory.
    original_summary = read(OUT / "summary.csv")[0]
    recomputed = summarize_method(EXP, sparse_cfg["method"])
    for key, value in recomputed.items():
        if isinstance(value, (float, int)):
            check(abs(float(original_summary[key])-value) < 1e-9, f"Summary mismatch: {key}")
        elif value is not None:
            check(original_summary[key] == value, f"Summary mismatch: {key}")
    pooled, by_seed, learning = [], [], []
    for name, (_, data, _) in loaded.items():
        for split in SPLITS:
            pooled.append(final_row(name, data, split))
            for seed in data:
                by_seed.append(final_row(name, data, split, seed))
                if name != "standard_historical":
                    x, y = curve(data, split, seed)
                    first = next((int(a) for a, b in zip(x, y) if b >= 0.5), None)
                    learning.append(dict(run=name, seed=seed, split=split, range_start=0,
                                         range_end=500000, auc_success=area_under_curve(x, y),
                                         first_checkpoint_at_50pct=first))
    write_csv(OUT / "reward_comparison.csv", pooled)
    write_csv(OUT / "reward_by_seed.csv", by_seed)
    write_csv(OUT / "learning_efficiency.csv", learning)
    narrative = narrative_metrics(pooled, by_seed, learning)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    colors = {"sparse": "#087e8b", "standard_fresh": "#c45b28", "standard_historical": "#777777"}
    for col, split in enumerate(SPLITS):
        ax = axes[0, col]
        for seed in (0, 1, 2):
            x, y = curve(loaded["sparse"][1], split, seed)
            ax.plot(x/1000, y*100, color=colors["sparse"], alpha=.35, lw=1,
                    label="Sparse seeds 1/2" if seed == 1 else None)
        for name, label in [("sparse", "Sparse seed 0 (T34, L4)"), ("standard_fresh", "Standard fresh seed 0 (T32, RTX)")]:
            x, y = curve(loaded[name][1], split, 0)
            ax.plot(x/1000, y*100, color=colors[name], lw=2, label=label)
        ax.axhline(50, color="0.6", ls=":", lw=.8)
        ax.set(xlim=(0, 500), ylim=(-2, 103), title="Training worlds" if split == "train" else "Held-out worlds",
               xlabel="Training environment steps (thousands)")
        ax.grid(alpha=.2)
        if col == 0:
            ax.legend(fontsize=8, loc="lower right")
        ax = axes[1, col]
        for pos, name in enumerate(("standard_historical", "sparse")):
            row = next(r for r in pooled if r["run"] == name and r["split"] == split)
            ax.errorbar(pos, row["success_rate"]*100,
                        yerr=[[max(0, 100*(row["success_rate"]-row["ci_lo"]))], [max(0, 100*(row["ci_hi"]-row["success_rate"]))]],
                        fmt="D", color=colors[name], capsize=5, markersize=7)
            for seed, offset in enumerate((-.1, 0, .1)):
                r = next(r for r in by_seed if r["run"] == name and r["seed"] == seed and r["split"] == split)
                ax.scatter(pos+offset, r["success_rate"]*100, facecolors="none", edgecolors=colors[name], s=45)
            ax.text(pos, row["ci_lo"]*100-9, f'{100*row["success_rate"]:.1f}%', ha="center")
        ax.set(xticks=[0, 1], xticklabels=["Standard R14 (RTX)\n3 historical seeds", "Sparse T34 (L4)\n3 fresh seeds"],
               xlim=(-.5, 1.5), ylim=(-2, 103), title="Final: 490k + 500k, 300 games per setting/split")
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].set_ylabel("Place-table success (%)")
    axes[1, 0].set_ylabel("Place-table success (%)")
    fig.suptitle("T34: target-only reward + success termination, Dreamer size12m / ratio 128")
    fig.text(.5, .012, "Top: raw curves; fresh seed-0 comparison. Bottom: diamonds = pooled result + Wilson 95% CI; circles = seeds.\nDifferent GPUs; no compute-efficiency claim. Sparse changes both reward and episode termination.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, .96))
    figure = ROOT / "figures" / EXP / "reward_comparison.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=160)
    plt.close(fig)
    sources = [p for _, _, paths in loaded.values() for p in paths]
    sources += [OUT / "import_validation.json", OUT / "summary.csv", Path(__file__).resolve(),
                ROOT / "plots/summarize_results.py", ROOT / "rlproj/eval/harness.py", ROOT / "rlproj/eval/metrics.py"]
    validation = dict(episode_aggregate_world_order_checks="passed", imported_summary_recomputation="passed",
                      sparse_shared_games=sum(len(d['episodes']) for d in loaded['sparse'][1].values()), sparse_checkpoints_per_seed=len(loaded['sparse'][1][0]['steps']), final_pooling="490k + 500k, all seeds",
                      same_training_flags_and_evaluation=True, actual_hardware="Sparse: NVIDIA L4; Standard: local RTX setup C",
                      historical_three_seed_full_auc_used=False, fresh_full_curve_reference="T32 seed 0 only",
                      statistical_scope="Wilson CIs follow the project pooled-game convention; they do not estimate between-training-seed uncertainty or establish a causal/significant setting effect.",
                      sources_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in sources})
    (OUT / "comparison_validation.json").write_text(json.dumps(validation, indent=2)+"\n")
    report = ["# T34 — size12m reward-setting comparison", "",
              "## What was tested", "",
              "RQ1 asks how much interaction is needed to learn to place a table. Standard Crafter rewards many achievements and health changes; the agent can earn reward without completing this target. Sparse rewards only the first table (+1) and terminates that episode immediately. T34 asks whether this target-focused setting still helps the main size12m model, which already learns under Standard. It is a joint reward/termination comparison, not a reward-only causal intervention.", "",
              "Three fresh seeds (0/1/2), 500k environment steps each, size12m, train_ratio 128, batch 16×64, replay 100k, fp32, four training environments, two in-loop evaluation environments, 50 training worlds and a 10k-step time limit. All 51 checkpoints per seed were evaluated by the shared harness: 50 training-world games and 50 held-out-world games, RNG 1234, eight slots. There are 15,300 evaluation games in total. The held-out pool contains 100 worlds; this protocol selects the same fixed 50 for each checkpoint, rather than evaluating all 100. No new games were run for this analysis.", "",
              "The import checks the downloaded archive checksum, source ZIP against its manifest and execution fingerprints, configs, completion markers, per-file result checksums and three final-model files. This analysis additionally checks every episode against its aggregate, ending/achievement consistency, world order and the original summary. See `import_validation.json` and `comparison_validation.json`.", "",
              "## Final success", "", "Project final = the 490k and 500k checkpoints pooled. Each three-seed setting contributes 300 games per split. T32 is a one-seed supporting check, not an additional seed in R14.", "",
              "| Setting | Seeds | Split | Success / games | Success [95% Wilson CI] |", "|---|---:|---|---:|---|"]
    for row in pooled:
        report.append(f'| {row["run"]} | {row["n_seeds"]} | {row["split"]} | {row["successes"]}/{row["n"]} | {100*row["success_rate"]:.1f}% [{100*row["ci_lo"]:.1f}, {100*row["ci_hi"]:.1f}] |')
    report += ["", narrative["final"], "",
               "The GPUs differ (T34 L4 versus Standard setup C), although the recorded Dreamer training flags, JAX 0.6.2, fp32 and evaluation protocol match. R14 also used continued training; T32 supplies an uninterrupted Standard seed. These are useful existing-run comparisons, not a new same-machine randomized causal test. Pooled Wilson intervals describe game outcomes under the project convention; repeated checkpoints/worlds and only three training seeds limit inferential claims.", "",
               "## Learning with fewer game steps", "",
               "Near-ceiling final success can hide differences in when behavior is learned; inspect the complete learning curves.", "", narrative["thresholds"], "",
               narrative["auc"], "",
               "A plausible explanation is that the target-only setting no longer rewards spending the budget on unrelated achievements, and success termination changes how often the learner starts a new game. The data establish the behavioral improvement in these runs; they do not separate those mechanisms. They also do not show that the world model predicts table rewards accurately.", "",
               f'![Reward-setting comparison](../../{figure.relative_to(ROOT).as_posix()})', "",
               "## How to use the result", "",
               "- **RQ1 / E5 / P8:** T34's requested three-seed experiment and analysis are complete. Include its task-success result and learning curves in the reward-setting section; keep the Standard main comparison separate because the tasks differ.",
               narrative["rq2"],
               "- **RQ3 / T35b:** T34 satisfies the prerequisite that size12m learns under Sparse. Its prediction quality and the role of `repval` remain untested here; do not infer them from policy success. The next mechanism experiment is the planned matched `repval`-off comparison, with its baseline and setup agreed before running. T16 remains a separate prediction-error task.",
               "- **Report/presentation:** use final success and the full fresh seed-0 curves. Do not compare Standard versus Sparse returns: Sparse return is exactly 0/1 success, while Standard includes other achievements/health changes. The original summary's `gate_a_return=False` uses a Standard Random reference and is not a failure criterion for T34. Low wood-pickaxe/Crafter scores are also not evidence of lost ability: Sparse episodes stop as soon as a table is placed.", "",
               "## Files, preservation and regeneration", "",
               "Source CSV/JSON files are unchanged under `dreamerv3_size12m_r128/seed{0,1,2}/`. `summary.csv` and `summary.md` preserve the original run outputs. Derived outputs are the comparison tables, this interpretation, the validation record and figure.", "",
               "Original archives and raw logs remain in ignored `runs/`. Final Sparse model files are under `runs/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed{k}/ckpt_steps/step_500000/`. The imported model export contains final agents, not replay or intermediate models. Shared result tables suffice to regenerate this analysis without model files.", "",
               "Regenerate: `venv_baseline/bin/python plots/compare_reward_size12m.py` (or the project SB3/plot environment). No training, evaluation or model loading is performed. Shared artifacts follow CONTRIBUTING.md: small CSV/JSON/figures and this analysis code; no checkpoints, source ZIP, raw logdirs or large archives. No Git commit or push is performed by this script.", "", "Sources (repository-relative):", ""]
    report += [f'- `{p.relative_to(ROOT).as_posix()}`' for p in sources]
    (OUT / "reward_comparison.md").write_text("\n".join(report)+"\n")
    print(f"Verified {validation['sparse_shared_games']:,} Sparse evaluation games and comparison sources.")
    print(OUT / "reward_comparison.md")
    print(figure)


if __name__ == "__main__":
    main()
