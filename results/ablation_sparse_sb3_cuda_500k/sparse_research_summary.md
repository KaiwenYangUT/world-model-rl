# Sparse reward at 500k steps in Crafter

The target is to place a worktable. From a new game, the agent has to find a tree, collect wood and pick a valid spot to place the table while staying alive. Crafter's Standard reward gives feedback for other achievements and for health changes. Under Sparse, the first worktable placement earns +1 and ends the game. This gives us two comparisons. Within Sparse, we can ask how many interactions each method needs to learn the same task. Within each method, we can ask how changing the reward and ending rule together affects learning.

## How to read the comparisons

- **Methods.** DreamerV3 size12m uses a learned world model. PPO CNN, PPO-LSTM and DQN 3-step are model-free. The Sparse runs use three independent training seeds per method and a budget of 500k game interactions per seed. PPO CNN was trained from scratch for the full budget, extending the scope of the earlier 250k result.
- **Maps and success.** The shared evaluation plays 50 games on training maps and 50 on held-out maps at each checkpoint, every 10k steps. The runs share the same 50-map training pool and the evaluation samples the same held-out maps in the same order from a separate 100-map pool. A game counts as a success if the agent places a worktable at least once. Each point on a curve combines 150 games per split across the three seeds. Shading shows the lowest and highest seed rates.
- **Learning versus final performance.** A curve that rises sooner shows better sample efficiency for this target. The normalized area under the curve (AUC) averages success over 0–500k. The threshold reports the first of three consecutive checkpoints where the mean held-out success is at least 50%. To summarize late performance, the 490k and 500k evaluations are pooled for 300 games per split. These are repeated evaluations on the same maps across checkpoints and seeds.
- **Standard comparison.** The model-free Standard runs cover the full grid. The three-seed DreamerV3 Standard reference has shared evaluations from 250k onward. The single-seed, from-scratch Standard comparison covers 0–500k and is documented separately. [Dreamer reward-setting analysis](../ablation_sparse_size12m_cuda_500k/reward_comparison.md)
- **Run setup.** The Sparse baselines used setup C and overlapped during training. Sparse Dreamer used Colab L4 (setup D). The comparison matches environment steps and evaluation maps. Training durations describe the individual runs. [Run inventory](../../README.md#run-inventory-and-experiment-map)

## What the learning curves say about RQ1

![Sparse worktable success on training maps and held-out maps](../../figures/sparse_500k_learning_curves.png)

| Method | First sustained 50% on held-out maps | Held-out AUC (0–500k) | Training success (490k–500k) | Held-out success (490k–500k) | Training minus held-out |
|---|---:|---:|---:|---:|---:|
| DreamerV3 size12m | 40k | 79.7% | 100.0% | 87.0% | 13.0 points |
| PPO CNN | 80k | 76.6% | 99.7% | 94.7% | 5.0 points |
| PPO-LSTM | 130k | 70.9% | 100.0% | 94.0% | 6.0 points |
| DQN 3-step | 90k | 73.6% | 99.0% | 89.7% | 9.3 points |

Dreamer reaches the 50% held-out threshold at **40k** steps, compared with **80k** for PPO CNN. By 100k, Dreamer succeeds in 121/150 held-out games (80.7%) and PPO CNN in 93/150 (62.0%). The gap has narrowed to 9.3 percentage points at 150k and 3.3 points at 200k. PPO CNN then records **284/300** successes over 490k–500k (94.7%), compared with Dreamer's **261/300** (87.0%). Dreamer learns the task earlier in this comparison. With enough interactions, PPO CNN catches up and is more successful in the final evaluation window.

DQN 3-step reaches 90.7% by 200k, a point at which Dreamer is at 85.3%. PPO-LSTM takes longer to reach 50%, yet finishes near PPO CNN. In this setting, adding the LSTM did not improve early learning or produce a clear final advantage over PPO CNN. The four-method result is a trade-off across step budgets. Dreamer leads early and has the highest average success across the full curve. Both PPO variants reach about 94% held-out success in the final window.

At 40k, Dreamer collected wood in 113/150 held-out games and eventually placed a table in 77 of those 113 games. PPO CNN collected wood in 84/150 games and placed a table in 39 of those 84. The early difference appears both in collecting wood and in completing the task after the first wood pickup. Each conditional rate describes the games that the respective policy reached.

The 62.0% figure at 100k comes from R34, the fresh 500k PPO CNN set. R6 reached 39.3% at 100k under its 250k run budget. All four-method comparisons here use R34.

### What changes when the task only rewards the worktable?

![Standard vs Sparse worktable success on held-out maps for each method](../../figures/standard_vs_sparse_500k.png)

All four methods score higher at the last two checkpoints under Sparse. PPO CNN improves from 75.0% to 94.7%, PPO-LSTM from 57.7% to 94.0%, DQN 3-step from 52.7% to 89.7%, and Dreamer from 77.0% to 87.0%. PPO CNN also reaches the sustained 50% threshold at 240k under Standard versus 80k under Sparse. Standard rewards other achievements and changes in health. Under Sparse, successful attempts give feedback for the behavior we measure, then the game restarts. Both rules change together. The model-free gains show that this setup can help methods that learn directly from real experience. Dreamer's early lead within Sparse motivates looking at its world-model diagnostics separately.

## What the held-out maps say about RQ2

All four Sparse methods are at 99–100% on training maps near 500k. Held-out performance still ranges from 87.0% to 94.7%. For example, Dreamer places the table in **300/300** training-map games and **261/300** held-out games, a 13-point gap. PPO CNN places it in **299/300** and **284/300**, a 5-point gap. That gap matters for choosing a policy to use on new maps even after all the methods have learned the task on familiar maps. These results use a fixed 50-map training pool. The project's separate training-map-count experiment tests what changes when the pool grows. [Training map count results](../analysis/setup_b/t39b_worlds.csv)

## What Sparse contributes to RQ3

RQ3 asks whether Dreamer's world model can predict rewards and episode endings. For example, take a recorded game where the agent is carrying wood and will place a worktable a few actions later. Give the model the earlier frames and the recorded actions, then hide the later frames. Does it flag the worktable reward and predict the end of the game at the right step? The T34 logs let us compare this test with the easier case where the model also sees the actual observations.

| Diagnostic window | How the experience was sampled | Worktable rewards detected with real observations | Worktable rewards detected when predicting 1–16 steps ahead |
|---|---|---:|---:|
| Around 38k | Training replay | 0 sampled | 0 sampled |
| Around 57k | Training replay | 3/3 | 1/1 |
| 450k–500k | Evaluation replay sampled during training | 55/59 | 43/59 |

In the late window, the model also detected **57/61** true episode endings with real observations and **46/60** when predicting ahead. Episode endings include both deaths and worktable completions. The early reports sampled too few reward events to establish when reliable prediction began or how much it contributed to the policy's early improvement.

Real rewards stored in replay can also train Dreamer's critic. This gives a concrete way that the value of approaching a successful state can reach the actor even when the reward head misses individual events. The small-model replay-value experiment showed that learning persisted with the direct replay-value loss weight set to zero, so the available results leave several learning signals in play. A held-out prediction analysis and a matched size12m intervention are separate questions. [Replay-value experiment](../analysis/setup_b/t35a_paired.csv) · [Reward-path analysis](../../README.md#p2)

The diagnostic counts come from local T34 `runs/colab_t34/imported_final/logs/seed{0,1,2}/metrics.jsonl`. The first two rows use `report/wm` at 37–39k and 56–59k, and the last uses `eval/wm` at 450–500k. We sum `unlock_tp` and `unlock_fn` and use the model's logged reward-event threshold. `k00` uses real observations and `k01`–`k16` use recorded actions with future frames hidden. Episode endings use `term_hit` and `n_term`. [Diagnostic implementation](../../third_party/dreamerv3/dreamerv3/agent.py)

## References for the presentation and report

The [presentation figure](../../figures/sparse_250k_heldout.png) shows DreamerV3 and PPO CNN on held-out maps through 250k. It uses the same 500k experiments as the full figure. Dreamer first reaches at least 80% success for three checks in a row starting at 120k. PPO CNN starts at 180k. Both reach the same target, with Dreamer using 60k fewer interactions. At 100k, Dreamer scores 80.7% and PPO CNN 62.0%. Dreamer falls below 80% at 110k, so the sustained threshold starts at 120k. At the single 250k checkpoint, the scores are close at 88.0% and 90.0%. This interval shows both the early benefit and how much of it remains after more training.

In the [full four-method figure](../../figures/sparse_500k_heldout.png), DQN 3-step also reaches the sustained 80% threshold at 180k and PPO-LSTM does so at 220k. The [two-setting held-out comparison](../../figures/standard_sparse_heldout_curves.png) remains available for the report and Q&A.

The [comparison table](comparison_summary.csv) has exact numerators, seed-level values and the source directories for each setting. Run `venv_baseline/bin/python plots/compare_sparse_500k.py` to regenerate all five figures and the table from the shared CSV/JSON results. The script recounts successes from the shared episode logs and checks map order, Sparse termination and agreement with `eval.csv`. The replay diagnostics above were aggregated separately from the local T34 logs. [Analysis script](../../plots/compare_sparse_500k.py)
