Held-out maps. Brackets: 95% Wilson intervals over pooled episodes (50 per seed and checkpoint).
'early' pools checkpoints 20k–100k; 'final' pools 240k and 250k. PPO-LSTM and DQN (3-step) ran on setup A,
all other runs on setup C. 12M + RG-SI seeds 1–2 stop at 150k, so its final value is seed 0 only.

| Method | seeds | first step with ≥20% success (each seed) | early success 20–100k | P(table \| wood) 20–60k | final success 240–250k | Crafter score early → final |
|---|---|---|---|---|---|---|
| PPO | 3 | 60k / 60k / 30k | 24.8% [23–27] | 42% | 54.7% [49–60] | 3.2 → 4.9 |
| PPO-LSTM | 3 | 30k / 40k / 60k | 21.0% [19–23] | 37% | 40.3% [35–46] | 2.9 → 4.1 |
| DQN (3-step) | 3 | 180k / >250k / 180k | 0.7% [0–1] | 3% | 39.0% [34–45] | 1.9 → 3.8 |
| DreamerV3-12M | 3 | 70k / 80k / 130k | 9.3% [8–11] | 1% | 58.0% [52–63] | 2.7 → 3.6 |
| DreamerV3-12M + SI | 1 | 60k | 21.8% [18–26] | 32% | 47.0% [38–57] | 3.4 → 5.3 |
| DreamerV3-12M + RG-SI | 3 | 40k / 60k / 40k | 24.0% [22–26] | 37% | 64.0% [54–73] (n=1 seed) | 3.4 → 4.6 |
| DreamerV3-1M | 3 | >250k / >250k / >250k | 2.6% [2–4] | 15% | 1.7% [1–4] | 2.0 → 2.4 |
| DreamerV3-1M + SI | 1 | 200k | 7.6% [5–10] | 23% | 27.0% [19–36] | 2.3 → 3.8 |
| DreamerV3-1M + RG-SI | 3 | 140k / 110k / 180k | 12.7% [11–15] | 33% | 28.7% [24–34] | 2.5 → 3.7 |
