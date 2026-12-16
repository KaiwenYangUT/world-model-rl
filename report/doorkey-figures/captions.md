# DoorKey figure captions

All panels use DreamerV3 `size12m` on MiniGrid DoorKey 6×6. Each checkpoint uses 24 held-out episodes per seed across three independent training seeds. Each of the 12 held-out layouts appears twice per seed. [Evaluation records](https://github.com/KaiwenYangUT/world-model-rl/tree/dd3bda3eb9208991655a4b4affa1a51bb3ba13bb/results/doorkey_overnight/dreamerv3_size12m)

**A. Milestone completion on held-out DoorKey layouts.** Key pickup was already common at initialization. Door unlock and goal success rose sharply between 30k and 50k training action steps, with 71 of 72 episodes reaching the goal at 50k. Each point pools 72 episodes. Curves can overlap when the same episodes reach multiple milestones.

**B. Held-out goal success by training seed.** Each point uses 24 evaluation episodes. At 40k training action steps, seeds 0 and 1 reached the goal in 23 and 24 episodes, respectively, while seed 2 reached the goal in 2. All three reached the goal in at least 23 of 24 episodes at 50k.

**C. Furthest stage reached at selected DoorKey checkpoints.** Each bar classifies 72 held-out episodes into mutually exclusive outcomes. The most common outcome at initialization was key pickup without door unlock. At 50k training action steps, 71 episodes reached the goal and one unlocked the door without finishing. Numbers label segments of at least six episodes.

**D. Cumulative goal arrival within held-out episodes.** Each curve counts the share of all 72 evaluation episodes reaching the goal by each action count. Failed episodes stay in the denominator. By action 20, 50 episodes had finished at the 100k checkpoint and 46 at the 50k checkpoint. Over the full 360-step horizon, those totals were 67 and 71, respectively.
