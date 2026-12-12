# T32 — from-scratch seed-0 comparison

## Purpose and completed work

Check whether a new uninterrupted Standard-reward size12m run reaches the high task success seen in the historical continued run. This supports RQ1 main-result validity; it is not a new research question about resuming training. No new training/evaluation was started by this analysis.

T32 completed 500,000 training steps; the shared tables cover 51 checkpoints and 5,100 games. Both recorded execution statuses are completed. Config checksum, evaluation grid, world order and episode/aggregate agreement passed verification. Plotting reads shared CSV/JSON only. Original source/model-file verification is optional via --verify-local-run and is recorded separately in comparison_validation.json.

Training took 4.41 h; shared evaluation took 20.85 min. These are run records, not a matched compute-efficiency benchmark.

## Matched settings

Dreamer size12m, Standard Crafter reward, place_table target, 50 default training worlds, 10,000-step episode limit, batch 16×64, train_ratio 128, float32, replay capacity 100,000, 4 train environments and 2 in-loop eval environments. Shared evaluation uses 8 slots, RNG 1234 and 50 games per train/heldout split. The fresh and continued 500k YAMLs differ only in exp/output namespace. Python 3.11.18 and JAX 0.6.2 match historical seed-0 metadata. T32 ran on RTX 5070 Ti; its launch/config/source metadata are retained.

## Final task success

Project final definition: pool the 490k and 500k checkpoints, 100 games per split per run. This is a seed-0 comparison; it does not replace the historical three-seed aggregate. Wilson intervals use the project convention.

| Run | Split | Success (95% Wilson CI) | Mean return | 500k-only success | Full 0–500k success AUC |
|---|---|---|---|---|---|
| fresh | train | 93.0% [86.3, 96.6] | 6.18 | 98.0% | 62.86% |
| fresh | heldout | 85.0% [76.7, 90.7] | 6.13 | 88.0% | 53.36% |
| historical | train | 96.0% [90.2, 98.4] | 7.18 | 94.0% | 60.34% |
| historical | heldout | 81.0% [72.2, 87.5] | 6.27 | 78.0% | 51.85% |

## Interpretation

Relative to historical seed 0, final success changes are -3.0 pp train / +4.0 pp heldout. Both reported interval pairs overlap. This is a fresh-run validity check; one seed does not establish statistical equivalence or a causal benefit/cost of resuming.

At the final checkpoint, training-world success is 98.0% (fresh) versus 94.0% (historical). The prescribed last-two-checkpoint results are 93.0% and 96.0%. Final training-world mean returns are 6.18 and 7.18. Inspect the full curves as well as endpoints; the runs need not match in every behavior/reward metric. Standard reward includes other achievements and health changes, so return and table success need not move together. These data do not isolate a cause of any difference.

No immediate three-seed rerun is triggered by this seed-0 task-success check. Keep the original three-seed result and present T32 as supporting evidence. Any stronger reproducibility/return claim needs more independent runs; do not start them automatically. The separate historical R13 seed-2 provenance question remains unresolved, and cross-setup JAX/precision concerns are not closed by this run.

## Learning curves and traceability

![Seed-0 success and return curves](../../figures/standard_size12m_scratch_cuda_500k/seed0_scratch_vs_continued.png)

The historical curve uses R13 evaluation points strictly before the restored full checkpoint at 247,020, followed by R14. It excludes R13 evaluations after that restore point, including its independent 250k endpoint. Full AUC is trapezoid integration normalized over 0–500k; it is not the old R14-only partial-range AUC.

Sources (repository-relative):

- `configs/dreamer_size12m_r128_cuda_500k_scratch.yaml`
- `configs/dreamer_size12m_r128_cuda_250k.yaml`
- `configs/dreamer_size12m_r128_cuda_500k_resume.yaml`
- `results/standard_size12m_scratch_cuda_500k/dreamerv3_size12m_r128_crafter_500k/seed0/eval.csv`
- `results/standard_size12m_scratch_cuda_500k/dreamerv3_size12m_r128_crafter_500k/seed0/eval_episodes.csv`
- `results/standard_size12m_scratch_cuda_500k/dreamerv3_size12m_r128_crafter_500k/seed0/meta.json`
- `results/standard_size12m_scratch_cuda_500k/dreamerv3_size12m_r128_crafter_500k/seed0/eval_meta.json`
- `results/haozhe_stage1/dreamerv3_size12m_r128_crafter_250k/seed0/eval.csv`
- `results/haozhe_stage1/dreamerv3_size12m_r128_crafter_250k/seed0/eval_episodes.csv`
- `results/haozhe_stage1/dreamerv3_size12m_r128_crafter_250k/seed0/meta.json`
- `results/haozhe_stage1/dreamerv3_size12m_r128_crafter_250k/seed0/eval_meta.json`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed0/eval.csv`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed0/eval_episodes.csv`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed0/meta.json`
- `results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k/seed0/eval_meta.json`
- `results/standard_size12m_scratch_cuda_500k/dreamerv3_size12m_r128_crafter_500k/seed0/execution.json`
- `plots/compare_scratch_resume.py`

Regenerate with `venv_baseline/bin/python plots/compare_scratch_resume.py` (no model files needed). Optional owner-only verification: add `--verify-local-run` when the original checkpoints and launch sources are available. Generated metrics: `comparison_seed0.csv`; validation/provenance: `comparison_validation.json`. Original source tables, checkpoints and logs remain unchanged. Model files stay under ignored `runs/`.
