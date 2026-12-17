All 100 evaluation maps per checkpoint (50 training + 50 held-out), one episode per map, every 10k steps. Crafter score = exp(mean over the 22 achievements of ln(1 + success %)) − 1, as in Hafner (2021); it rewards breadth across achievements. 'Mean of curve' averages each seed's score over its checkpoints (0, 10k, …), then gives mean ± SD across seeds; only seeds that reached the end of the range count. Windows pool all seeds that reached the window. PPO-LSTM and DQN (3-step) ran on setup A, all other runs on setup C.

| Method | Crafter score, mean of curve 0–150k (per seed) | Crafter score, mean of curve 0–250k (per seed) | Crafter score 20–100k | Crafter score 240–250k | Achievements per episode 20–100k | Achievements per episode 240–250k |
|---|---|---|---|---|---|---|
| PPO | 3.21 ± 0.10 (n=3) | 3.60 ± 0.11 (n=3) | 3.42 | 4.99 | 4.14 | 5.16 |
| PPO-LSTM | 2.82 ± 0.23 (n=3) | 3.25 ± 0.12 (n=3) | 2.95 | 4.08 | 3.86 | 4.60 |
| DQN (3-step) | 1.81 ± 0.10 (n=3) | 2.37 ± 0.08 (n=3) | 1.96 | 3.87 | 2.58 | 4.84 |
| DreamerV3-12M | 2.51 ± 0.20 (n=3) | 2.92 ± 0.20 (n=3) | 2.67 | 3.67 | 3.87 | 5.33 |
| DreamerV3-12M + SI | 3.37 ± 0.43 (n=3) | 4.01 ± 0.41 (n=3) | 3.51 | 5.79 | 4.29 | 5.73 |
| DreamerV3-12M + RG-SI | 3.42 ± 0.15 (n=3) | 4.11 ± 0.29 (n=3) | 3.56 | 6.22 | 4.36 | 6.17 |
| DreamerV3-1M | 1.76 ± 0.08 (n=3) | 1.92 ± 0.11 (n=3) | 2.01 | 2.38 | 2.58 | 3.81 |
| DreamerV3-1M + SI | 2.36 ± 0.10 (n=3) | 2.72 ± 0.07 (n=3) | 2.33 | 3.67 | 3.39 | 4.45 |
| DreamerV3-1M + RG-SI | 2.51 ± 0.16 (n=3) | 2.98 ± 0.20 (n=3) | 2.44 | 4.33 | 3.48 | 4.67 |

Milestones of the wood tech tree (share of episodes):

| Method | collect_wood 20–100k | collect_wood 240–250k | place_table 20–100k | place_table 240–250k | make_wood_pickaxe 20–100k | make_wood_pickaxe 240–250k | make_wood_sword 20–100k | make_wood_sword 240–250k |
|---|---|---|---|---|---|---|---|---|
| PPO | 57% | 80% | 25% | 56% | 6% | 15% | 3% | 6% |
| PPO-LSTM | 51% | 66% | 22% | 43% | 3% | 9% | 3% | 3% |
| DQN (3-step) | 22% | 70% | 1% | 42% | 0% | 4% | 0% | 2% |
| DreamerV3-12M | 55% | 84% | 9% | 58% | 0% | 0% | 0% | 0% |
| DreamerV3-12M + SI | 57% | 82% | 26% | 60% | 4% | 16% | 4% | 14% |
| DreamerV3-12M + RG-SI | 58% | 91% | 27% | 72% | 3% | 22% | 4% | 20% |
| DreamerV3-1M | 30% | 42% | 3% | 1% | 0% | 0% | 0% | 0% |
| DreamerV3-1M + SI | 36% | 56% | 10% | 28% | 1% | 5% | 1% | 5% |
| DreamerV3-1M + RG-SI | 39% | 62% | 12% | 33% | 2% | 7% | 1% | 6% |
