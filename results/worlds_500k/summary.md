Final = last 2 eval checkpoints x all seeds, pooled. Target = place_table. Random policy (train, n=200): success 2.0% [0.8%, 5.0%], return 1.32.

| Method | Seeds | Steps | Train success [95% CI] | Held-out success [95% CI] | Gap (pp) | Train return | Crafter score (train) | AUC | Steps to 50% | Gate (a) / (b) |
|---|---|---|---|---|---|---|---|---|---|---|
| ppo_cnn_pool10 | 3 | 500k | 89.3% [85.3%, 92.3%] (n=300) | 72.0% [66.7%, 76.8%] (n=300) | +17.3 | 6.00 [5.79, 6.21] | 9.19 | 66.3% | 90000 | pass / pass |
| ppo_cnn_pool500 | 3 | 500k | 86.7% [82.4%, 90.1%] (n=300) | 80.3% [75.5%, 84.4%] (n=300) | +6.3 | 5.73 [5.52, 5.94] | 8.30 | 56.2% | 150000 | pass / pass |
| ppo_cnn_pool50 | 3 | 500k | 80.7% [75.8%, 84.7%] (n=300) | 74.3% [69.1%, 78.9%] (n=300) | +6.3 | 5.67 [5.47, 5.88] | 7.96 | 56.9% | 100000 | pass / pass |
| ppo_cnn_pool1 | 3 | 500k | 100.0% [98.7%, 100.0%] (n=300) | 50.3% [44.7%, 56.0%] (n=300) | +49.7 | 9.52 [9.37, 9.67] | 13.18 | 93.0% | 20000 | pass / pass |
