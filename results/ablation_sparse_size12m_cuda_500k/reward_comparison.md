# T34 — size12m reward-setting comparison

## What was tested

RQ1 asks how much interaction is needed to learn to place a table. Standard Crafter rewards many achievements and health changes; the agent can earn reward without completing this target. Sparse rewards only the first table (+1) and terminates that episode immediately. T34 asks whether this target-focused setting still helps the main size12m model, which already learns under Standard. It is a joint reward/termination comparison, not a reward-only causal intervention.

Three fresh seeds (0/1/2), 500k environment steps each, size12m, train_ratio 128, batch 16×64, replay 100k, fp32, four training environments, two in-loop evaluation environments, 50 training worlds and a 10k-step time limit. All 51 checkpoints per seed were evaluated by the shared harness: 50 training-world games and 50 held-out-world games, RNG 1234, eight slots. There are 15,300 evaluation games in total. The held-out pool contains 100 worlds; this protocol selects the same fixed 50 for each checkpoint, rather than evaluating all 100. No new games were run for this analysis.

The import checks the downloaded archive checksum, source ZIP against its manifest and execution fingerprints, configs, completion markers, per-file result checksums and three final-model files. This analysis additionally checks every episode against its aggregate, ending/achievement consistency, world order and the original summary. See `import_validation.json` and `comparison_validation.json`.

## Final success

Project final = the 490k and 500k checkpoints pooled. Each three-seed setting contributes 300 games per split. T32 is a one-seed supporting check, not an additional seed in R14.

| Setting | Seeds | Split | Success / games | Success [95% Wilson CI] |
|---|---:|---|---:|---|
| sparse | 3 | train | 300/300 | 100.0% [98.7, 100.0] |
| sparse | 3 | heldout | 261/300 | 87.0% [82.7, 90.3] |
| standard_historical | 3 | train | 280/300 | 93.3% [89.9, 95.6] |
| standard_historical | 3 | heldout | 231/300 | 77.0% [71.9, 81.4] |
| standard_fresh | 1 | train | 93/100 | 93.0% [86.3, 96.6] |
| standard_fresh | 1 | heldout | 85/100 | 85.0% [76.7, 90.7] |

Sparse final success is 100.0% train / 87.0% held-out; historical Standard is 93.3% / 77.0%. The observed changes are +6.7 and +10.0 percentage points. Sparse held-out results by seed are 92.0%, 83.0%, 86.0%. The train–held-out gap is 13.0 points. These are descriptive results for the available runs, not an isolated causal effect.

The GPUs differ (T34 L4 versus Standard setup C), although the recorded Dreamer training flags, JAX 0.6.2, fp32 and evaluation protocol match. R14 also used continued training; T32 supplies an uninterrupted Standard seed. These are useful existing-run comparisons, not a new same-machine randomized causal test. Pooled Wilson intervals describe game outcomes under the project convention; repeated checkpoints/worlds and only three training seeds limit inferential claims.

## Learning with fewer game steps

Near-ceiling final success can hide differences in when behavior is learned; inspect the complete learning curves.

First observed 50% crossings across Sparse seeds: train 40,000–50,000 steps; held-out 40,000–50,000 steps. Fresh Standard seed 0 crosses at 150,000 / 200,000 steps (train / held-out). These are learning-per-game-step observations, not training speed in seconds. A first crossing on the checkpoint grid does not imply success remains above 50% afterward.

Seed-0 full 0–500k success AUC is 88.80% / 80.90% for Sparse, versus 62.86% / 53.36% for fresh Standard (train / held-out). AUC is the average success rate across the training budget, using trapezoid integration of unsmoothed curves. Other per-seed values are in `learning_efficiency.csv`. R14-only partial-range AUC is not compared with these full curves; unresolved R13 seed-2 history is not needed here.

A plausible explanation is that the target-only setting no longer rewards spending the budget on unrelated achievements, and success termination changes how often the learner starts a new game. The data establish the behavioral improvement in these runs; they do not separate those mechanisms. They also do not show that the world model predicts table rewards accurately.

![Reward-setting comparison](../../figures/ablation_sparse_size12m_cuda_500k/reward_comparison.png)

## How to use the result

- **RQ1 / E5 / P8:** T34's requested three-seed experiment and analysis are complete. Include its task-success result and learning curves in the reward-setting section; keep the Standard main comparison separate because the tasks differ.
- **RQ2:** report 87.0% held-out success and a 13.0-point gap as supporting evidence. This is not a training-world-count experiment and does not close T39b.
- **RQ3 / T35b:** T34 satisfies the prerequisite that size12m learns under Sparse. Its prediction quality and the role of `repval` remain untested here; do not infer them from policy success. The next mechanism experiment is the planned matched `repval`-off comparison, with its baseline and setup agreed before running. T16 remains a separate prediction-error task.
- **Report/presentation:** use final success and the full fresh seed-0 curves. Do not compare Standard versus Sparse returns: Sparse return is exactly 0/1 success, while Standard includes other achievements/health changes. The original summary's `gate_a_return=False` uses a Standard Random reference and is not a failure criterion for T34. Low wood-pickaxe/Crafter scores are also not evidence of lost ability: Sparse episodes stop as soon as a table is placed.

## Files, preservation and regeneration

Source CSV/JSON files are unchanged under `dreamerv3_size12m_r128/seed{0,1,2}/`. `summary.csv` and `summary.md` preserve the original run outputs. Derived outputs are the comparison tables, this interpretation, the validation record and figure.

Original archives and raw logs remain in ignored `runs/`. Final Sparse model files are under `runs/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed{k}/ckpt_steps/step_500000/`. The imported model export contains final agents, not replay or intermediate models. Shared result tables suffice to regenerate this analysis without model files.

Regenerate: `venv_baseline/bin/python plots/compare_reward_size12m.py` (or the project SB3/plot environment). No training, evaluation or model loading is performed. Shared artifacts follow CONTRIBUTING.md: small CSV/JSON/figures and this analysis code; no checkpoints, source ZIP, raw logdirs or large archives. No Git commit or push is performed by this script.

Sources (repository-relative):

- `configs/ablation_sparse_dreamer_size12m_r128_cuda_500k.yaml`
- `results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed0/eval_episodes.csv`
- `results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed0/eval.csv`
- `results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed0/meta.json`
- `results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed0/eval_meta.json`
- `results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed1/eval_episodes.csv`
- `results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed1/eval.csv`
- `results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed1/meta.json`
- `results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed1/eval_meta.json`
- `results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed2/eval_episodes.csv`
- `results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed2/eval.csv`
- `results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed2/meta.json`
- `results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed2/eval_meta.json`
- `configs/dreamer_size12m_r128_cuda_500k_resume.yaml`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed0/eval_episodes.csv`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed0/eval.csv`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed0/meta.json`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed0/eval_meta.json`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed1/eval_episodes.csv`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed1/eval.csv`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed1/meta.json`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed1/eval_meta.json`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed2/eval_episodes.csv`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed2/eval.csv`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed2/meta.json`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed2/eval_meta.json`
- `configs/dreamer_size12m_r128_cuda_500k_scratch.yaml`
- `results/standard_size12m_scratch_cuda_500k/dreamerv3_size12m_r128_crafter_500k/seed0/eval_episodes.csv`
- `results/standard_size12m_scratch_cuda_500k/dreamerv3_size12m_r128_crafter_500k/seed0/eval.csv`
- `results/standard_size12m_scratch_cuda_500k/dreamerv3_size12m_r128_crafter_500k/seed0/meta.json`
- `results/standard_size12m_scratch_cuda_500k/dreamerv3_size12m_r128_crafter_500k/seed0/eval_meta.json`
- `results/ablation_sparse_size12m_cuda_500k/import_validation.json`
- `results/ablation_sparse_size12m_cuda_500k/summary.csv`
- `plots/compare_reward_size12m.py`
- `plots/summarize_results.py`
- `rlproj/eval/harness.py`
- `rlproj/eval/metrics.py`
