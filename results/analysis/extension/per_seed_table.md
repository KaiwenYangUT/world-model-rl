Held-out maps, one episode per map, 50 maps per checkpoint (every 10k steps). Percentages pool the checkpoints in the stated range for one seed; brackets give the counts.

| method | seed | last checkpoint | first step with >=20% at two consecutive checkpoints | success 20-100k | P(table given wood) 20-60k | success 240-250k | Crafter score 20-100k | Crafter score 240-250k |
|---|---|---|---|---|---|---|---|---|
| PPO | seed0 | 250k | 60k | 27.1% (122/450 episodes) | 38.2% (50/131 episodes with wood) | 57.0% (57/100 episodes) | 3.24 | 5.00 |
| PPO | seed1 | 250k | 60k | 22.0% (99/450 episodes) | 40.0% (48/120 episodes with wood) | 49.0% (49/100 episodes) | 3.08 | 4.54 |
| PPO | seed2 | 250k | 30k | 25.3% (114/450 episodes) | 48.3% (56/116 episodes with wood) | 58.0% (58/100 episodes) | 3.24 | 4.20 |
| DreamerV3-12M | seed0 | 250k | 70k | 12.9% (58/450 episodes) | 2.8% (3/106 episodes with wood) | 63.0% (63/100 episodes) | 2.71 | 3.34 |
| DreamerV3-12M | seed1 | 250k | 80k | 14.9% (67/450 episodes) | 1.0% (1/98 episodes with wood) | 48.0% (48/100 episodes) | 2.78 | 3.88 |
| DreamerV3-12M | seed2 | 250k | 130k | 0.2% (1/450 episodes) | 0.0% (0/115 episodes with wood) | 63.0% (63/100 episodes) | 2.24 | 3.33 |
| DreamerV3-12M + SI | seed0 | 250k | 60k | 21.8% (98/450 episodes) | 32.1% (35/109 episodes with wood) | 47.0% (47/100 episodes) | 3.43 | 5.34 |
| DreamerV3-12M + SI | seed1 | 250k | 60k | 17.1% (77/450 episodes) | 34.3% (37/108 episodes with wood) | 38.0% (38/100 episodes) | 2.93 | 4.48 |
| DreamerV3-12M + SI | seed2 | 250k | 30k | 32.9% (148/450 episodes) | 53.2% (75/141 episodes with wood) | 63.0% (63/100 episodes) | 4.00 | 5.32 |
| DreamerV3-12M + RG-SI | seed0 | 250k | 40k | 24.7% (111/450 episodes) | 42.6% (49/115 episodes with wood) | 64.0% (64/100 episodes) | 3.42 | 4.64 |
| DreamerV3-12M + RG-SI | seed1 | 250k | 60k | 20.9% (94/450 episodes) | 23.4% (29/124 episodes with wood) | 65.0% (65/100 episodes) | 3.47 | 6.61 |
| DreamerV3-12M + RG-SI | seed2 | 250k | 40k | 26.4% (119/450 episodes) | 45.5% (60/132 episodes with wood) | 63.0% (63/100 episodes) | 3.19 | 4.66 |
| DreamerV3-1M | seed0 | 250k | >250k | 3.1% (14/450 episodes) | 15.5% (11/71 episodes with wood) | 0.0% (0/100 episodes) | 1.93 | 1.77 |
| DreamerV3-1M | seed1 | 250k | >250k | 2.2% (10/450 episodes) | 14.3% (6/42 episodes with wood) | 1.0% (1/100 episodes) | 1.99 | 2.38 |
| DreamerV3-1M | seed2 | 250k | >250k | 2.4% (11/450 episodes) | 14.3% (8/56 episodes with wood) | 4.0% (4/100 episodes) | 1.95 | 2.69 |
| DreamerV3-1M + SI | seed0 | 250k | 200k | 7.6% (34/450 episodes) | 23.4% (15/64 episodes with wood) | 27.0% (27/100 episodes) | 2.34 | 3.83 |
| DreamerV3-1M + SI | seed1 | 250k | 110k | 9.1% (41/450 episodes) | 19.7% (15/76 episodes with wood) | 28.0% (28/100 episodes) | 2.25 | 3.37 |
| DreamerV3-1M + SI | seed2 | 250k | 100k | 11.8% (53/450 episodes) | 27.4% (26/95 episodes with wood) | 19.0% (19/100 episodes) | 2.45 | 2.97 |
| DreamerV3-1M + RG-SI | seed0 | 250k | 140k | 12.9% (58/450 episodes) | 34.2% (25/73 episodes with wood) | 29.0% (29/100 episodes) | 2.42 | 3.66 |
| DreamerV3-1M + RG-SI | seed1 | 250k | 110k | 12.9% (58/450 episodes) | 30.1% (25/83 episodes with wood) | 33.0% (33/100 episodes) | 2.41 | 4.08 |
| DreamerV3-1M + RG-SI | seed2 | 250k | 180k | 12.4% (56/450 episodes) | 34.7% (33/95 episodes with wood) | 24.0% (24/100 episodes) | 2.49 | 3.22 |
