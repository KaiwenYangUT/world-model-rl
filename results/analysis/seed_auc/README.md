# Training-seed variability and learning efficiency (T36)

These tables and five figures cover 82 run/seed combinations across R1–R30. For R31, only the initial and time-limit policies were evaluated. See the [paired comparison](../setup_b/t40_walltime.csv). Run `python plots/seed_curves_auc.py` from this checkout to reproduce them from the shared-harness episode records.

For each checkpoint and split, count the episodes with a recorded first table placement and divide by 50. Integrate successive success rates with the trapezoidal rule and divide by the number of environment steps in the integration window. The normalized AUC is the average height of the learning curve. A higher value means the policy was more successful across that training budget. The CSVs store rates as fractions. Sample SD measures variation across training seeds.

- [Per-seed results](auc_per_seed.csv) include the exact endpoint score and AUC at each available common budget of 100k, 250k, 500k and 1M steps. R7–R9 have one harness checkpoint per seed; their AUC fields are empty.
- [Run summaries](auc_summary.csv) average AUC across the available training seeds. Single-seed runs have no sample SD. Compare rows at the same budget, reward setting and machine.
- For R14, include the R13 observations strictly before the first R14 point for each seed, then the R14 observations through 500k. This counts each step range once.

| Standard reward, setup C, 0–500k | Train AUC | Held-out AUC | Held-out success at 490k + 500k |
|---|---:|---:|---:|
| PPO (R16) | 56.71% ± 2.80 pp | 50.39% ± 3.98 pp | 75.0% |
| DreamerV3 size12m (R14) | 55.33% ± 4.34 pp | 46.88% ± 4.42 pp | 77.0% |
| DreamerV3 size1m (R15) | 3.95% ± 2.69 pp | 4.05% ± 2.85 pp | 3.0% |

PPO has a 3.52 percentage-point higher held-out AUC than size12m across 500k steps. Size12m has a 2.0-point higher success rate when pooling the final two checkpoints. Both are descriptive differences over three training seeds.

[R1–R6](../../../figures/seed_curves_R1_R6.png) · [R7–R12](../../../figures/seed_curves_R7_R12.png) · [R13–R16](../../../figures/seed_curves_R13_R16.png) · [R17–R23](../../../figures/seed_curves_R17_R23.png) · [R24–R30](../../../figures/seed_curves_R24_R30.png)
