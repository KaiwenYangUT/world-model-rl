Held-out maps, place-table success. A threshold counts as reached at the first of two consecutive checkpoints (10k apart) at or above it. Sparse = the main project's target-only reward with the episode ending at the first table (E5); it changes reward and termination together. Values beyond 250k are not used here.

| reward | method | seed | steps to 20% (k) | steps to 50% (k) | last checkpoint (k) |
|---|---|---|---|---|---|
| Standard | PPO | seed0 | 60 | 180 | 250 |
| Standard | PPO | seed1 | 60 | >250 | 250 |
| Standard | PPO | seed2 | 30 | 240 | 250 |
| Standard | PPO-LSTM | seed0 | 30 | >250 | 250 |
| Standard | PPO-LSTM | seed1 | 40 | >250 | 250 |
| Standard | PPO-LSTM | seed2 | 60 | >250 | 250 |
| Standard | DQN (3-step) | seed0 | 180 | >250 | 250 |
| Standard | DQN (3-step) | seed1 | >250 | >250 | 250 |
| Standard | DQN (3-step) | seed2 | 180 | 210 | 250 |
| Standard | DreamerV3-12M | seed0 | 70 | 220 | 250 |
| Standard | DreamerV3-12M | seed1 | 80 | 200 | 250 |
| Standard | DreamerV3-12M | seed2 | 130 | 210 | 250 |
| Standard | DreamerV3-12M + SI | seed0 | 60 | 220 | 250 |
| Standard | DreamerV3-12M + SI | seed1 | 60 | >250 | 250 |
| Standard | DreamerV3-12M + SI | seed2 | 30 | 180 | 250 |
| Standard | DreamerV3-12M + RG-SI | seed0 | 40 | 160 | 250 |
| Standard | DreamerV3-12M + RG-SI | seed1 | 60 | 190 | 250 |
| Standard | DreamerV3-12M + RG-SI | seed2 | 40 | 190 | 250 |
| Sparse | PPO | seed0 | 60 | 90 | 250 |
| Sparse | PPO | seed1 | 30 | 70 | 250 |
| Sparse | PPO | seed2 | 40 | 90 | 250 |
| Sparse | PPO-LSTM | seed0 | 40 | 120 | 250 |
| Sparse | PPO-LSTM | seed1 | 30 | 110 | 250 |
| Sparse | PPO-LSTM | seed2 | 50 | 180 | 250 |
| Sparse | DQN (3-step) | seed0 | 70 | 100 | 250 |
| Sparse | DQN (3-step) | seed1 | 50 | 90 | 250 |
| Sparse | DQN (3-step) | seed2 | 70 | 90 | 250 |
| Sparse | DreamerV3-12M | seed0 | 30 | 60 | 250 |
| Sparse | DreamerV3-12M | seed1 | 20 | 50 | 250 |
| Sparse | DreamerV3-12M | seed2 | 30 | 40 | 250 |
