# Report skeleton (T22)

Working outline for the final report. Each section lists what it must say, the results it draws
from, and who writes it (the owner of the problems it covers, from the README work split). Fill in
your own sections; keep numbers as links to the CSV or figure they come from so nothing is copied
by hand. Results that are trimmed from the main figure still get one or two sentences (README,
Model scope).

Status per section: `todo` · `draft` · `done`.

The December 15 audit verified the four-method 500k Sparse comparison (R25, R32–R34).
Sections 4.4, 5 and 6.1 incorporate the learning curves, held-out results and replay diagnostics.

---

## 1. Introduction · Kevin · todo
- Problem: sparse reward, partial view, a tech tree that has to be followed in order.
- Question: under the same budget of game steps and the same evaluation, how do value-based
  (DQN), policy-based (PPO), memory (PPO-LSTM) and model-based (DreamerV3) methods compare?
- RQ1 learning efficiency, RQ2 generalization to unseen worlds, RQ3 world-model reliability.
- Contributions (one line each): shared, deterministic evaluation harness; matched comparison of
  four methods on one task; number-of-worlds experiment; world-model error on unseen worlds.

## 2. Background and related work · all (one paragraph per method family) · todo
- Crafter (Hafner, 2021): achievements, tech tree, the published PPO / DreamerV3 numbers.
- DQN, n-step returns (Kevin); PPO, PPO-LSTM (Kevin); DreamerV3 (Haozhe); world-model
  evaluation and generalization in procedurally generated games, e.g. Procgen (Cosmo).

## 3. Setup · Kevin · todo
- Task: `place_table` target, standard reward, 10,000-step episodes (README, Key terms).
- Worlds: 50 training (0–49), 100 unseen (10000–10099); `train_pool` for E6.
- Determinism fix and world cache (P15, P16; `third_party/PATCHES.md`).
- Evaluation protocol: every 10k steps, 50 + 50 episodes, eval seed 1234, last 2 checkpoints ×
  3 seeds pooled, Wilson 95% intervals (README, How every result is produced).
- Methods and hyperparameters: table of configs (`configs/`), "no tuning" statement.
- Machines A/B/C/D and what each comparison is run on (README, Machine setups; P7, P11).
  R25 Sparse uses Colab L4 (D), and the Sparse baselines R32–R34 use setup C. The Standard
  references use setup C for Dreamer and PPO CNN and setup A for PPO-LSTM and DQN 3-step.

## 4. RQ1: learning efficiency
### 4.1 Main comparison at 250k and 500k · Kevin · todo
- Table: README Main comparison, including the 500k rows R17–R19 (`results/main_500k/`, P6)
  and R22, the same-setup PPO baseline for them.
- Figure: learning curves, all four methods (`figures/main_learning_curves.png` + 500k version).
### 4.2 Tech-tree depth · Kevin · draft
- `results/analysis/tech_tree/tech_tree.md`, `figures/tech_tree.png` (T38, P4).
- Finding so far: at 500k (setup C) `size12m` is 3–10 points above PPO at each step from wood
  to stone, intervals overlap at every step; no method gets past `collect_stone`.
- Setup A at 500k: wood pickaxe PPO 39% (R22), PPO-LSTM 18%, DQN 3-step 2%, DQN 1%. DQN 3-step
  matches PPO-LSTM on the table but almost never goes further.
### 4.3 Model size and train ratio · Haozhe · todo
- E3 (ratio 32/64/128), E4 (`size1m` vs `size12m`; `size25m` if run). P1.
- Resumed vs from-scratch `size12m` (P7, T32).
- R24 seed-0 training/evaluation is complete: 93% train / 85% held-out under the final
  two-checkpoint protocol. See [source table](../results/standard_size12m_scratch_cuda_500k/comparison_seed0.csv)
  and [existing comparison](../results/standard_size12m_scratch_cuda_500k/comparison_seed0.md)
  (supporting single-seed evidence). It is one supporting seed, not a replacement for the
  three-seed main result; R13 seed-2 provenance remains open.
### 4.4 Sparse reward and learning efficiency · Haozhe · draft

Under Sparse, only the first worktable placement earns +1, and it ends the episode.
DreamerV3 size12m, PPO CNN, PPO-LSTM and DQN 3-step each have three 500k runs scored
on the same held-out maps. Dreamer reaches a sustained mean success of 50% at 40k,
followed by PPO CNN at 80k, DQN 3-step at 90k and PPO-LSTM at 130k. Here “sustained”
means at least 50% for three consecutive evaluations. Dreamer has the highest normalized
held-out AUC over 0–500k (79.7%). By the final two checkpoints, PPO CNN and PPO-LSTM
reach 94.7% and 94.0%, compared with 89.7% for DQN 3-step and 87.0% for Dreamer.
At the sustained 80% threshold, Dreamer reaches the target at 120k and PPO CNN at 180k.
The early advantage and the final success rates describe performance at different interaction budgets.

Within each method, final held-out worktable success is higher under Sparse than under
Standard. The settings jointly change reward and episode termination. Use worktable
success for the comparison, since return counts different events under the two rules.
The Standard Dreamer reference has three-seed shared evaluations from 250k and a separate
full fresh seed-0 check. Use the newer PPO CNN 500k runs for comparisons with R25, and
label R6 estimates as historical.

[Four-method curves](../figures/sparse_500k_learning_curves.png) ·
[Reward-setting comparison](../figures/standard_vs_sparse_500k.png) ·
[Counts and interpretation](../results/ablation_sparse_sb3_cuda_500k/sparse_research_summary.md)
### 4.5 Compute cost · Cosmo · todo
- T37 cost table (one machine), T40 wall-clock-matched PPO (P5, P11).
### 4.6 Seed variance · Cosmo · todo
- T36 per-seed curves and full-run AUC (P10).
### 4.7 Second environment: MiniGrid DoorKey · Cosmo, Haozhe, Kevin · todo
- Does the Crafter comparison carry over to a second partially observed, sparse-reward task?
  E9, P21; R35–R38 (T43, T43b, T44).
- Setup, method comparison, milestone breakdown and the encoder ablation; state that the methods
  share an action budget across setups B and D.
- Sources: README [DoorKey comparison](../README.md#doorkey-results),
  [doorkey-findings.md](doorkey-findings.md), [figure bank](doorkey-figures/captions.md).

## 5. RQ2: generalization · Kevin · draft
- In the Sparse comparison with a fixed 50-map training pool, all four methods score 99–100%
  on training maps and 87.0–94.7% on held-out maps over the final two checkpoints. The gap is
  13.0 points for DreamerV3 and 5.0 points for PPO CNN. [Sparse per-method counts](../results/ablation_sparse_sb3_cuda_500k/comparison_summary.csv)
- Gap at 250k vs 500k (README Findings; P3). PPO's +13 at 500k (R16, setup C) is +6 when rerun on
  setup A (R22), so for PPO the growth is not robust; `size12m`'s +16 (R14) stands.
- E6 number of training worlds: PPO on 1 / 10 / 50 / 500 worlds (T39, R20–R23,
  `results/worlds_500k/gap_by_worlds.md`, `figures/worlds_500k_gap.png`).
  - Finding: gap +50 / +17 / +6 / +6; unseen success 50 / 72 / 74 / 80%. Most of the gain comes
    from the first 10 worlds; 50 vs 500 is within seed noise. With 1 or 10 worlds the gap opens
    early in training and stays; with 50 or 500 it stays within about ±10 points.
  - One world already gives 50% on unseen worlds: the table skill largely transfers.
  - DreamerV3 counterpart (T39b, Cosmo): [1 / 10 / 50 / 500 worlds](../figures/t39b_worlds.png), with the 490k sensitivity in [P3](../README.md#p3).
- Note: random play scores higher on unseen worlds (4.5% vs 2.0%), so "unseen" is not "harder".

## 6. RQ3: world-model reliability
### 6.1 Error vs imagination horizon · Kevin (analysis), Haozhe (data) · todo
- E7 on replay memory (existing), then on unseen-world games (T15 → T16, P9).
- In late T34 evaluation replay (450k–500k), the model detects 55/59 worktable rewards with
  real observations and 43/59 in 1–16-step open-loop rollouts using recorded actions.
  The early reports sampled too few worktable rewards to establish when reliable prediction
  began. [Sparse replay diagnostics](../results/ablation_sparse_sb3_cuda_500k/sparse_research_summary.md#what-sparse-contributes-to-rq3)
- T15's 300 games and 55,463 transitions are collected; [collection evidence](../results/heldout_500k/collection_validation.json).
  T17's gameplay/prediction demos are complete; [demo evidence](../results/demos/README.md).
  Neither completion supplies T16's held-out numerical prediction-error results, which are
  still pending Kevin's trajectory reader and model-owner execution.
- Per-achievement recall (table vs sapling vs wood).
### 6.2 How the reward reaches the policy · Cosmo · todo
- E8 `repval` on/off (T35a, T35b), value check (T28). P2.
### 6.3 Using real successes while the reward head is wrong: RG-SI · Haozhe · todo
- Problem (P22), method (DreamerV3 patch 2, `third_party/PATCHES.md`), setup (E11, T46, R39–R42),
  results, gate ablation, all-achievement evaluation, the fewer-steps question, and limits.
- Choose one steps-to-threshold definition for the report (§4.4 and the RG-SI write-up differ).
- Sources: README [E11 results](../README.md#rgsi-results),
  [RG-SI write-up](rgsi/extension_research_doc_en.md) and [brief](rgsi/extension_research_doc_brief_en.md),
  `figures/extension/final/`, `results/analysis/extension/`.

## 7. Discussion · all · todo
- What the matched comparison says about each family on this task.
- Distinguish Dreamer's early sample efficiency under Sparse from the stronger late PPO
  endpoints. The new model-free runs establish both results on the same 500k budget.
  They do not identify which Dreamer learning signal produced its early lead.
- Limits: small models and budgets vs published work (PLAN.md §10), three seeds, GPU setups
  B/C/D with hardware, JAX-version and precision differences; R24 supplies only one fresh
  Standard seed. Reward-setting comparisons also change success termination.

## 8. Conclusion · Kevin · todo

## Appendix · todo
- Reproduction commands (README, Reproduce), run inventory (R1–R42), patches
  (`third_party/PATCHES.md`), full per-achievement tables.
