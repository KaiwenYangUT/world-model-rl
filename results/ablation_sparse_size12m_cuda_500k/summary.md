Final = last 2 eval checkpoints x all seeds, pooled. Target = place_table. Random policy (train, n=200): success 2.0% [0.8%, 5.0%], return 1.32.

| Method | Seeds | Steps | Train success [95% CI] | Held-out success [95% CI] | Gap (pp) | Train return | Crafter score (train) | AUC | Steps to 50% | Gate (a) / (b) |
|---|---|---|---|---|---|---|---|---|---|---|
| dreamerv3_size12m_r128 | 3 | 500k | 100.0% [98.7%, 100.0%] (n=300) | 87.0% [82.7%, 90.3%] (n=300) | +13.0 | 1.00 [1.00, 1.00] | 0.87 | 88.5% | 40000 | fail / pass |
