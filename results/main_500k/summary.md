Final = last 2 eval checkpoints x all seeds, pooled. Target = place_table. Random policy (train, n=200): success 2.0% [0.8%, 5.0%], return 1.32.

| Method | Seeds | Steps | Train success [95% CI] | Held-out success [95% CI] | Gap (pp) | Train return | Crafter score (train) | AUC | Steps to 50% | Gate (a) / (b) |
|---|---|---|---|---|---|---|---|---|---|---|
| PPO-LSTM | 3 | 500k | 67.3% [61.8%, 72.4%] (n=300) | 57.7% [52.0%, 63.1%] (n=300) | +9.7 | 4.44 [4.27, 4.61] | 5.10 | 43.2% | 180000 | pass / pass |
| DQN | 3 | 500k | 24.7% [20.1%, 29.8%] (n=300) | 24.3% [19.8%, 29.5%] (n=300) | +0.3 | 2.80 [2.61, 2.98] | 2.98 | 10.0% | 310000 | pass / pass |
| DQN 3-step | 3 | 500k | 67.0% [61.5%, 72.1%] (n=300) | 52.7% [47.0%, 58.2%] (n=300) | +14.3 | 4.54 [4.39, 4.70] | 4.10 | 39.7% | 200000 | pass / pass |
