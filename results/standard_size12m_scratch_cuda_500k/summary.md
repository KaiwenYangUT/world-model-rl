Final = last 2 eval checkpoints x all seeds, pooled. Target = place_table. Random policy (train, n=200): success 2.0% [0.8%, 5.0%], return 1.32.

| Method | Seeds | Steps | Train success [95% CI] | Held-out success [95% CI] | Gap (pp) | Train return | Crafter score (train) | AUC | Steps to 50% | Gate (a) / (b) |
|---|---|---|---|---|---|---|---|---|---|---|
| dreamerv3_size12m_r128_crafter_500k | 1 | 500k | 93.0% [86.3%, 96.6%] (n=100) | 85.0% [76.7%, 90.7%] (n=100) | +8.0 | 6.18 [5.79, 6.57] | 7.59 | 62.9% | 120000 | pass / pass |
