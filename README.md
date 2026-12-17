# DQN vs PPO vs PPO-LSTM vs DreamerV3 on Crafter

ECE1508 reinforcement learning course project. We compare four reinforcement-learning
methods on **Crafter**, a 2D Minecraft-like game with sparse rewards and a partial view of
the world, under the same budget of game steps and the same evaluation code.

[Run the DoorKey overnight queue](#doorkey-overnight-queue) · [Review Crafter results](#results)

**Update (2026-12-16).** On [MiniGrid DoorKey](#doorkey-results), DreamerV3 reached the goal
in 67/72 held-out episodes at 100k steps. Residual PPO reached it in 14/72.
[Tree relocation](#resource-shift) tests the existing Crafter policies on the same unseen
worlds before and after moving a resource.

**Status (2026-12-15).** T34 and T42 complete the four-method Sparse comparison at 500k.
DreamerV3 `size12m` first sustains 50% held-out worktable success at 40k steps and PPO CNN
at 80k. Over the final two checkpoints, their scores are 87.0% and 94.7%, respectively.
In the Standard comparison, their final held-out scores are 77.0% and 75.0%, with overlapping
intervals. T16 (prediction on independently collected held-out games), T35b (the larger-model
replay-value ablation) and P7 (historical provenance) remain open. The map-count comparison,
same-training-time comparison and demo tools are available. [Sparse results](results/ablation_sparse_sb3_cuda_500k/sparse_research_summary.md) · [Map-count results](#p3) · [Training-time results](#p5) · [Demo videos](#demo-videos)
Full plan, decisions and run log: [PLAN.md](PLAN.md).

**Contents:**
1. [Research questions](#research-questions)
2. [How every result is produced](#how-every-result-is-produced)
3. [Run inventory and experiment map](#run-inventory-and-experiment-map)
4. [Results](#results)
5. [Problem log](#problem-log): every problem, what we tried, what it solved, what it raised
6. [Model scope](#model-scope-start-broad-then-trim): what stays in the report
7. [Plan and work split](#plan-and-work-split)
8. [Setup](#setup) and [Reproduce](#reproduce)

## Research questions
- **RQ1, learning efficiency:** how fast does each method learn (success rate and return vs. game steps)?
- **RQ2, generalization:** how much worse does each method do on game worlds it never trained on?
- **RQ3, world-model reliability:** how accurate are DreamerV3's predicted rewards and episode
  endings as it imagines further ahead?

## Key terms
- **Game world.** Crafter generates each 64×64 map (terrain, trees, water, caves, animals)
  from a number called the *world seed*. The same world seed always gives the same map.
  The default training pool has **50 worlds** (seeds 0–49). We evaluate on 50 worlds from
  a pool of **100 unseen worlds** (10000–10099). E6 varies the training pool from 1 to 500.
- **Task.** The agent must **place a crafting table**: chop trees until it holds 2 wood, then
  use the place-table action facing an empty grass, sand or path tile. Success = it happens at
  least once in an episode. Random play succeeds 2–4.5% of the time.
- **Reward.** The standard Crafter reward: +1 the first time each of 22 achievements happens in
  an episode (placing a table is one of them), ±0.1 for health changes. An ablation rewards
  only the table.
- **Run seed.** A separate random seed for each training run. It sets the network's starting
  weights, the order of worlds and the random exploratory moves. "3 seeds" = three independent
  runs of the same method, to tell real results from luck.
- **Train ratio.** DreamerV3's number of replayed training steps per game step (how many updates
  it makes per step of experience). The authors use 512 for Crafter; we use 32–128.

## The four methods
| Method | Family | In one sentence | Implementation here |
|---|---|---|---|
| **DQN** | value-based | Learns a score for each action (expected future reward) from a memory of past moves, and picks the best one. | Stable-Baselines3; plain and 3-step-return versions |
| **PPO** | policy-based | Learns action probabilities directly, with small, clipped updates from fresh play. | Stable-Baselines3, 8 games in parallel, no memory |
| **PPO-LSTM** | policy-based + memory | PPO plus an LSTM memory of earlier frames (the agent sees only a small patch of the map). | sb3-contrib RecurrentPPO |
| **DreamerV3** | model-based | Learns a world model (a learned simulator), then trains its policy on imagined play. | Official authors' code; sizes `size1m` (~0.7M parameters) and `size12m` (~10.5M) |

## How every result is produced
The shared protocol applies unless a run specifies a different budget or evaluation schedule.
[DoorKey](#doorkey-results) uses a separate native goal and a single 100k endpoint.
[Tree relocation](#resource-shift) uses a paired subset of the Crafter evaluation worlds.
- **Environment:** `rlproj/envs/crafter_task.py`, Crafter 1.8.3, with our determinism fix and
  world cache. Target `place_table`. Episodes run up to 10,000 steps.
- **Evaluation:** `scripts/eval.py` / `scripts/eval_dreamer.py` (shared harness). We normally score
  every 10k steps with 50 episodes on training worlds and 50 on unseen worlds, using a fixed
  evaluation seed (1234). Policies sample their actions (DQN uses ε = 0.05). T37 records training
  time only. T40 evaluates PPO at initialization and at the time limit.
- **"Final":** the last two checkpoints of each of 3 seeds, pooled (300 episodes per world set).
  Brackets are 95% Wilson intervals. "Gap" = training minus unseen, in percentage points.
- **Default hyperparameters** (rl-zoo Atari settings for SB3; the authors' Crafter config for
  DreamerV3, with the train ratio and size given per run). No tuning.

The inventory lists the machine, budget and settings for each comparison.

## Run inventory and experiment map
### Machine setups
| Setup | Run by | Hardware | Software | Good for |
|---|---|---|---|---|
| **A** | Kevin | MacBook Pro M2 Max, 32 GB, macOS | SB3 2.9.2 + torch 2.15 (MPS); JAX 0.4.33 CPU, fp32 | model-free runs (minutes to ~1 h each); DreamerV3 only `size1m`, ~4.6 h per 100k steps at ratio 128 |
| **B** | Cosmo | RTX 3070 (8 GB), WSL2 Ubuntu 24.04 | JAX 0.4.33 CUDA 12, **bf16** / SB3 2.9.2 + torch 2.11 (CUDA 12.8) | DreamerV3 `size1m` (~0.8 h per 250k steps), `size12m` (~3 h per 500k), matched-time PPO |
| **C** | Haozhe | NVIDIA GPU (RTX 5070 Ti per Haozhe's notes; not recorded in `meta.json`), Linux, 24 CPUs | SB3 2.9.2 + torch 2.11 (CUDA 12.8); JAX 0.6.2 CUDA 12, **fp32** | DreamerV3 `size12m` (~2.2 h per 250k steps), PPO (~3 min per 500k) |
| **D** | Haozhe (Colab) | NVIDIA L4, 23,034 MiB VRAM, Linux, 12 logical CPUs, ~53 GiB RAM | Python 3.11.18; JAX 0.6.2 CUDA, **fp32** | T34 `size12m` Sparse, ~6.37–6.38 h per 500k seed; run records, not a compute benchmark |

### Runs
Training time is per seed and excludes evaluation. All runs start from scratch unless noted.
Setup B times describe the recorded runs. R35–R38 link to machine-specific run records.
Only the idle M2 Max supplies compute-cost benchmarks.

| ID | Method | Reward | Steps | Seeds | Setup | Train time / seed | Config | Results |
|---|---|---|---|---|---|---|---|---|
| R1 | PPO | standard | 250k | 3 | A | 0.05 h | `ppo_cnn_250k` | `results/main/ppo_cnn` |
| R2 | PPO-LSTM | standard | 250k | 3 | A | 0.17 h | `ppo_lstm_250k` | `results/main/ppo_lstm` |
| R3 | DQN | standard | 250k | 3 | A | 0.34 h | `dqn_250k` | `results/main/dqn` |
| R4 | DQN 3-step | standard | 250k | 3 | A | 0.41 h | `dqn_nstep3_250k` | `results/main/dqn_nstep3` |
| R5 | PPO | standard | 1M | 1 | A | 0.31 h | `ppo_cnn_1m` | `results/budget1m/ppo_cnn` |
| R6 | PPO | sparse | 250k | 3 | A | 0.09 h | `ablation_sparse_ppo_cnn_250k` | `results/ablation_sparse/ppo_cnn` |
| R7 | DreamerV3 `size1m`, ratio 32 | standard | 100k | 3 | A | 1.25–1.55 h | `dreamer_size1m_r32_100k` | `results/main/dreamerv3` (latest checkpoint only) |
| R8 | DreamerV3 `size1m`, ratio 64 | standard | 100k | 1 | A | 2.35 h | `dreamer_size1m_r64_100k` | `results/main/dreamerv3_r64` (latest checkpoint only) |
| R9 | DreamerV3 `size1m`, ratio 128 | standard | 100k | 1 | A | 4.61 h | `dreamer_size1m_r128_100k` | `results/main/dreamerv3_r128` (latest checkpoint only) |
| R10 | DreamerV3 `size1m`, ratio 128 | sparse | 100k | 3 | A | 4.6–4.7 h | `ablation_sparse_dreamer_size1m_r128_100k` | `results/ablation_sparse/dreamerv3_r128` |
| R11 | DreamerV3 `size1m`, ratio 128 | standard | 250k | 3 | B | 0.78–0.84 h | `dreamer_size1m_r128_cuda_250k` | `results/standard_cuda_250k/dreamerv3_r128` |
| R12 | DreamerV3 `size1m`, ratio 128 | sparse | 250k | 3 | B | 0.77–0.78 h | `ablation_sparse_dreamer_size1m_r128_cuda_250k` | `results/ablation_sparse_cuda_250k/dreamerv3_r128` |
| R13 | DreamerV3 `size12m`, ratio 128 | standard | 250k | 3 | C | 2.2 h | `dreamer_size12m_r128_cuda_250k` | `results/haozhe_stage1/…_250k` |
| R14 | DreamerV3 `size12m`, ratio 128 | standard | 500k, **resumed** from R13 at 247–249k | 3 | C | +2.25 h | `dreamer_size12m_r128_cuda_500k_resume` | `results/haozhe_stage2/dreamerv3_size12m_…_500k` |
| R15 | DreamerV3 `size1m`, ratio 128 | standard | 500k | 3 | C | 1.1 h | `dreamer_size1m_r128_cuda_500k` | `results/haozhe_stage2/dreamerv3_size1m_…_500k` |
| R16 | PPO | standard | 500k | 3 | C | 0.05 h | `ppo_cnn_cuda_500k` | `results/haozhe_stage2/ppo_cnn_500k` |
| R17 | PPO-LSTM | standard | 500k | 3 | A | 0.20 h | `ppo_lstm_500k` | `results/main_500k/ppo_lstm` |
| R18 | DQN 3-step | standard | 500k | 3 | A | 0.36–0.39 h | `dqn_nstep3_500k` | `results/main_500k/dqn_nstep3` |
| R19 | DQN | standard | 500k | 3 | A | 0.37–0.38 h | `dqn_500k` | `results/main_500k/dqn` |
| R20 | PPO, **1** training world | standard | 500k | 3 | A | 0.09 h | `worlds_ppo_cnn_pool1_500k` | `results/worlds_500k/ppo_cnn_pool1` |
| R21 | PPO, **10** training worlds | standard | 500k | 3 | A | 0.08 h | `worlds_ppo_cnn_pool10_500k` | `results/worlds_500k/ppo_cnn_pool10` |
| R22 | PPO, **50** training worlds (the default; R16's settings on setup A) | standard | 500k | 3 | A | 0.08 h | `worlds_ppo_cnn_pool50_500k` | `results/worlds_500k/ppo_cnn_pool50` |
| R23 | PPO, **500** training worlds | standard | 500k | 3 | A | 0.08 h | `worlds_ppo_cnn_pool500_500k` | `results/worlds_500k/ppo_cnn_pool500` |
| R24 | DreamerV3 `size12m`, ratio 128, T32 fresh-run check | standard | 500k | 1 (seed 0) | C | 4.41 h | `dreamer_size12m_r128_cuda_500k_scratch` | `results/standard_size12m_scratch_cuda_500k` |
| R25 | DreamerV3 `size12m`, ratio 128, T34 reward-setting comparison | sparse | 500k | 3 | D | 6.37–6.38 h | `ablation_sparse_dreamer_size12m_r128_cuda_500k` | `results/ablation_sparse_size12m_cuda_500k` |
| R26 | DreamerV3 `size1m`, ratio 128, `repval` weight 0 (T35a) | sparse | 250k | 3 | B | 0.83–0.85 h | `t35a_repval_zero_size1m_cuda_250k` | `results/t35a_repval_zero_cuda_250k/dreamerv3_r128` |
| R27 | DreamerV3 `size12m`, 1 training world | standard | 500k | 3 | B | ~2.94–3.47 h | `t39b_size12m_pool1_500k` | `results/t39b_setup_b_500k/dreamerv3_size12m_pool1` |
| R28 | DreamerV3 `size12m`, 10 training worlds | standard | 500k | 3 | B | 2.93–3.13 h | `t39b_size12m_pool10_500k` | `results/t39b_setup_b_500k/dreamerv3_size12m_pool10` |
| R29 | DreamerV3 `size12m`, 50 training worlds | standard | 500k | 3 | B | 2.89–3.05 h | `t39b_size12m_pool50_500k` | `results/t39b_setup_b_500k/dreamerv3_size12m_pool50` |
| R30 | DreamerV3 `size12m`, 500 training worlds | standard | 500k | 3 | B | 2.98–3.13 h | `t39b_size12m_pool500_500k` | `results/t39b_setup_b_500k/dreamerv3_size12m_pool500` |
| R31 | PPO, time matched to R29 by seed (T40) | standard | 11.03–11.35M | 3 | B | 2.90–3.05 h | `t40_ppo_walltime` | `results/t40_setup_b_walltime/ppo_cnn` |
| R32 | DQN 3-step | sparse | 500k | 3 | C | 12.7–16.0 min (overlapping jobs) | `ablation_sparse_dqn_nstep3_cuda_500k` | `results/ablation_sparse_sb3_cuda_500k/dqn_nstep3` |
| R33 | PPO-LSTM | sparse | 500k | 3 | C | 6.7–8.2 min (overlapping jobs) | `ablation_sparse_ppo_lstm_cuda_500k` | `results/ablation_sparse_sb3_cuda_500k/ppo_lstm` |
| R34 | PPO CNN, fresh 500k runs | sparse | 500k | 3 | C | 4.5–4.6 min (overlapping jobs) | `ablation_sparse_ppo_cnn_cuda_500k` | `results/ablation_sparse_sb3_cuda_500k/ppo_cnn` |
| R35 | DoorKey PPO CNN | native | 100k | 3 | B | [run records](results/analysis/setup_b/t43b_t44_timing.csv) | `doorkey_overnight` | [ppo_cnn](results/doorkey_overnight/ppo_cnn/) |
| R36 | DoorKey PPO-LSTM | native | 100k | 3 | B | [run records](results/analysis/setup_b/t43b_t44_timing.csv) | `doorkey_overnight` | [ppo_lstm](results/doorkey_overnight/ppo_lstm/) |
| R37 | DoorKey PPO residual CNN | native | 100k | 3 | B | [run records](results/analysis/setup_b/t43b_t44_timing.csv) | `doorkey_overnight` | [ppo_residual_cnn](results/doorkey_overnight/ppo_residual_cnn/) |
| R38 | DoorKey DreamerV3 `size12m`, ratio 128 | native | 100k | 3 | D | [run records](results/doorkey_overnight/dreamerv3_size12m/) | `doorkey_overnight` | [dreamerv3_size12m](results/doorkey_overnight/dreamerv3_size12m/) |
| R39 | DreamerV3 `size1m`, ratio 128, **+ RG-SI** (T46) | standard | 250k | 3 | C | 1.04–1.06 h (overlapping jobs) | `ext_sil_v2_size1m_250k` | `results/ext_sil_standard_250k/dreamerv3_size1m_r128_sil_v2` |
| R40 | DreamerV3 `size1m`, ratio 128, **+ SI**, fixed weight g = 1 (T46 gate ablation) | standard | 250k | 3 | C | 1.04–1.05 h (overlapping jobs) | `ext_sil_v1_size1m_250k` | `results/ext_sil_standard_250k/dreamerv3_size1m_r128_sil_v1` |
| R41 | DreamerV3 `size12m`, ratio 128, **+ RG-SI** (T46) | standard | 250k | 3 | C | 3.99 h (seed 0); seeds 1–2: 1.54–1.89 h to 150k + 1.72 / 1.32 h resumed to 250k (overlapping jobs) | `ext_sil_v2_size12m_250k`; seeds 1–2 first ran `ext_sil_v2_size12m_150k` | `results/ext_sil_standard_250k/dreamerv3_size12m_r128_sil_v2` |
| R42 | DreamerV3 `size12m`, ratio 128, **+ SI**, fixed weight g = 1 (T46 gate ablation) | standard | 250k | 3 | C | 2.55–2.56 h | `ext_sil_v1_size12m_250k` | `results/ext_sil_standard_250k/dreamerv3_size12m_r128_sil_v1` |

Configs are in `configs/<name>.yaml`. R11–R12 and R26–R30 use bf16 and JAX 0.4.33, while R13–R15 use fp32
and JAX 0.6.2. R14 continues training from R13's checkpoint and replay memory instead of
starting from scratch ([P7](#p7)). R39–R42 add DreamerV3 patch 2 ([PATCHES.md](third_party/PATCHES.md)) and otherwise
match R13 (`size12m`) and R15 (`size1m`): fp32, JAX 0.6.2, setup C, batch 16 × 64, replay 100k. R41 seeds 1–2
resumed from their own last saved state (146,352 and 148,044 steps; weights, optimizer and replay); their 0–150k
evaluations are identical before and after the resume, and their `train_episodes.csv` covers 0–150k only.

### Experiment map
Experiments are grouped by their intended comparison; runs are listed by ID. E5 changes both
reward and success termination. Cross-setup comparisons are labeled and do not establish an
isolated causal effect or compute-efficiency ranking.

| Experiment | Question | Factor changed | Held fixed | Runs | Status |
|---|---|---|---|---|---|
| **E1** Main comparison | RQ1, RQ2 | method | standard reward, same budget | 250k: R1–R4, R11, R13. 500k: R14–R19, R22 | done (model-free 500k on A, PPO and DreamerV3 500k on C; [P6](#p6)) |
| **E2** Step budget | RQ1 | 100k / 250k / 500k / 1M | method, reward | PPO: R1, R16, R5. DreamerV3 `size1m`: R9, R11, R15 | done |
| **E3** DreamerV3 train ratio | RQ1, RQ3 | 32 / 64 / 128 | `size1m`, 100k, standard | R7, R8, R9 | closed: ratio 128 is the setting we keep |
| **E4** DreamerV3 model size | RQ1, RQ3 | `size1m` / `size12m` (/ `size25m`) | ratio 128, standard | R11 + R15 vs R13 + R14 | done; `size25m` optional ([P1](#p1)) |
| **E5** Reward ablation | RQ1 | standard / sparse (reward + success termination) | method, budget, training flags, shared eval | 500k: R14 vs R25 (DreamerV3), R16 vs R34 (PPO CNN), R17 vs R33 (PPO-LSTM), R18 vs R32 (DQN 3-step). Earlier runs: R1 vs R6, R9 vs R10, R11 vs R12. | [500k analysis](results/ablation_sparse_sb3_cuda_500k/sparse_research_summary.md) · [P8](#p8) |
| **E6** Number of training worlds | RQ2 | 1 / 10 / 50 / 500 worlds | standard reward, 500k, same setup within method | PPO: R20–R23 (A). DreamerV3: R27–R30 (B) | done ([P3](#p3)) |
| **E7** World-model error vs. horizon | RQ3 | imagination horizon k = 0–16 | per run | `wm_eval` on the replay memory of R7–R15; T15 held-out records ready | unseen-world data complete; numerical analysis pending T16 ([P9](#p9)) |
| **E8** How the reward reaches the policy | RQ3 | direct `repval` loss weight 0.3 / 0 | sparse reward, `size1m`, 250k, setup B | R12 vs R26 | T35a done, T35b pending ([P2](#p2)) |
| **E9** DoorKey | RQ1, second environment | method and PPO encoder | native reward, fixed layouts, 100k | [Random](results/doorkey_overnight/random/seed0/), R35–R38 | done ([P21](#p21)) |
| **E10** Tree relocation | RQ2 | initial tree locations | same world, policy, slot and sampling stream within pairs | R27, R29 at 490k and 500k | [paired evaluation](#resource-shift) done ([P3](#p3)) |
| **E11** Real-experience actor loss (RG-SI) | RQ3, RQ1 | extra actor loss on replay: none / SI (fixed weight) / RG-SI (weight from reward-head error) | standard reward, 250k, ratio 128, fp32, setup C, shared eval worlds | `size12m`: R13 vs R41, R42. `size1m`: R15 (first 250k) vs R39, R40. PPO R16 as reference | [done](#rgsi-results), 3 seeds each ([P22](#p22)) |

## Results
### Main comparison (standard reward)
Place-table success, final checkpoints pooled as described above.

| Steps | Run | Method | Training worlds | Unseen worlds | Gap |
|---|---|---|---|---|---|
| – | – | Random policy | 2.0% | 4.5% | – |
| 100k | R7 | DreamerV3 `size1m`, ratio 32 | 4.7% [2–9] (n=150) | 2.7% [1–7] | +2 |
| 100k | R9 | DreamerV3 `size1m`, ratio 128 (1 seed) | 0% [0–7] (n=50) | 0% [0–7] | – |
| 250k | R1 | PPO | 62.0% [56–67] | 52.0% [46–58] | +10 |
| 250k | R16 | PPO, setup C (its 240k + 250k checkpoints) | 58.3% [53–64] | 54.7% [49–60] | +4 |
| 250k | R2 | PPO-LSTM | 45.0% [40–51] | 40.3% [35–46] | +5 |
| 250k | R4 | DQN 3-step | 47.0% [41–53] | 37.0% [32–43] | +10 |
| 250k | R3 | DQN (learns on 1 of 3 seeds) | 16.3% [13–21] | 17.7% [14–22] | −1 |
| 250k | R11 | DreamerV3 `size1m`, ratio 128 (learns on 1 of 3 seeds) | 13.0% [10–17] | 10.3% [7–14] | +3 |
| 250k | R13 | **DreamerV3 `size12m`**, ratio 128 | 58.7% [53–64] | 58.0% [52–63] | +1 |
| 500k | R16 | **PPO** | **88.0%** [84–91] | **75.0%** [70–80] | +13 |
| 500k | R14 | **DreamerV3 `size12m`** (resumed at 250k) | **93.3%** [90–96] | **77.0%** [72–81] | +16 |
| 500k | R15 | DreamerV3 `size1m` | 1.7% [1–4] | 3.0% [2–6] | −1 |
| 500k | R17 | PPO-LSTM (setup A) | 67.3% [62–72] | 57.7% [52–63] | +10 |
| 500k | R18 | DQN 3-step (setup A) | 67.0% [62–72] | 52.7% [47–58] | +14 |
| 500k | R19 | DQN (setup A; learns on 2 of 3 seeds) | 24.7% [20–30] | 24.3% [20–30] | +0 |
| 500k | R22 | PPO (setup A; R16's settings, run for E6) | 80.7% [76–85] | 74.3% [69–79] | +6 |
| 1M | R5 | PPO (1 seed, n=100) | 94% | 87% | +7 |

**Same method on two machines.** PPO at 250k gives 62.0% / 52.0% on setup A and 58.3% / 54.7%
on setup C. The intervals overlap, so for PPO the machine changes only the speed. For
DreamerV3 `size1m` at 250k, setup B gives 13.0% and setup C 0.3%. The gap comes from one seed on
B (40%), and the two setups also differ in JAX version and precision. With 3 seeds we cannot
tell whether the setup or the seed caused it, so each comparison stays on one setup ([P7](#p7)).

### Reward ablation (standard vs. target-only reward)
| Model | Steps | Setup | Standard: training / unseen | Sparse: training / unseen |
|---|---|---|---|---|
| PPO (R1 vs R6) | 250k | A | 62.0% / 52.0% | **96.0%** / **82.3%** |
| DreamerV3 `size1m`, ratio 128 (R9 vs R10) | 100k | A | 0% / 0% (1 seed) | 17.7% / 17.0% |
| DreamerV3 `size1m`, ratio 128 (R11 vs R12) | 250k | B | 13.0% / 10.3% | 42.7% / 38.3% |
| DreamerV3 `size12m` (R14 vs R25) | 500k | C / D | 93.3% / 77.0% | **100.0% / 87.0%** |
| PPO CNN (R16 vs R34) | 500k | C / C | 88.0% / 75.0% | **99.7% / 94.7%** |
| PPO-LSTM (R17 vs R33) | 500k | A / C | 67.3% / 57.7% | **100.0% / 94.0%** |
| DQN 3-step (R18 vs R32) | 500k | A / C | 67.0% / 52.7% | **99.0% / 89.7%** |

Earlier tables for R11–R12 used only the exact 250k checkpoint (13.3% / 8.7% and 50.0% / 46.7%).
Here they use the same pooling as every other row. The sparse task also ends the episode at the
first table, so the ablation changes both the reward and when episodes end.
R25 uses the same recorded Dreamer flags, JAX 0.6.2, fp32 and evaluation protocol as R14/R24,
but a different GPU. Each Sparse seed first reaches 50% train and held-out success at 40k–50k
steps. Fresh Standard seed 0 (R24) reaches those thresholds at 150k / 200k; this complete-curve
check has one Standard seed. Final held-out Sparse success is 92% / 83% / 86% by seed. These
are existing-run observations, not a matched-hardware causal test. Do not compare Standard
and Sparse returns or R14's partial-range AUC with R25's full-run AUC.

The 500k comparison uses R34 for Sparse PPO CNN. Through the first 250k of those runs,
Dreamer and PPO CNN sustain 80% held-out success from 120k and 180k, respectively. The
threshold requires three consecutive evaluations. [Full 500k analysis](results/ablation_sparse_sb3_cuda_500k/sparse_research_summary.md) · [Dreamer reward-setting analysis](results/ablation_sparse_size12m_cuda_500k/reward_comparison.md)

### Number of training worlds (E6, PPO, 500k, setup A)
"Training worlds" are each run's own worlds (0 to N−1), so that column measures different worlds
for each N. Each evaluation uses the same 50 unseen worlds drawn from the 100-world held-out pool.
Source: `results/worlds_500k/gap_by_worlds.md` (`plots/plot_worlds.py`).

| Worlds | Run | Training worlds | Unseen worlds | Gap | Unseen, per seed |
|---|---|---|---|---|---|
| 1 | R20 | 100.0% [99–100] | 50.3% [45–56] | +50 | 58 / 40 / 53 |
| 10 | R21 | 89.3% [85–92] | 72.0% [67–77] | +17 | 67 / 79 / 70 |
| 50 | R22 | 80.7% [76–85] | 74.3% [69–79] | +6 | 82 / 63 / 78 |
| 500 | R23 | 86.7% [82–90] | **80.3%** [76–84] | +6 | 76 / 91 / 74 |

### Number of training worlds (E6, DreamerV3, 500k, setup B)
T39b uses `size12m`, ratio 128, bf16, standard reward and seeds 0–2. Only the training pool
changes. Each seed has 51 checkpoints from 0 to 500k. For pools smaller than 50, the harness
repeats training worlds to fill the 50 episodes. The final rates pool 490k and 500k.

| Worlds | Run | Training worlds | Unseen worlds | Gap (mean ± seed SD, pp) | Unseen, per seed |
|---|---|---|---|---|---|
| 1 | R27 | 100.0% [99–100] | 36.0% [31–42] | +64.0 ± 23.3 | 11 / 57 / 40 |
| 10 | R28 | 99.0% [97–100] | 60.0% [54–65] | +39.0 ± 10.4 | 54 / 55 / 71 |
| 50 | R29 | 93.3% [90–96] | 77.0% [72–81] | +16.3 ± 5.7 | 84 / 72 / 75 |
| 500 | R30 | 78.7% [74–83] | 75.0% [70–80] | +3.7 ± 1.5 | 90 / 47 / 88 |

The gap narrows at every pool size. The unseen rate at 500 worlds depends strongly on the
checkpoint. At 500k alone it is 90.7%, compared with 75.3% at 50 worlds. [P3](#p3) details
the 490k dip. [Per-seed results](results/analysis/setup_b/t39b_seeds.csv) ·
[World counts](results/analysis/setup_b/t39b_worlds.csv).

### Equal training time (T40, standard reward, 50 worlds, setup B)
Each PPO seed gets the training time of the same seed in R29. The budget includes process
startup and training, with evaluation timed separately. Compare the endpoint of each run.

| Run | Mean training time | Mean env steps | Training worlds | Unseen worlds | Unseen, per seed |
|---|---|---|---|---|---|
| DreamerV3 `size12m` (R29) | 2:58:18 | 500k | 92.0% | 75.3% | 86 / 64 / 76 |
| PPO (R31) | 2:58:21 | 11.18M | 100.0% | 94.7% | 96 / 92 / 96 |

PPO leads on unseen worlds by **19.3 ± 9.0 points** (mean paired difference ± sample SD).
It takes 22.4 times as many environment steps in that time. [Paired runs](results/analysis/setup_b/t40_walltime.csv)
· [Summary](results/analysis/setup_b/t40_summary.csv) · [Figure](figures/t40_walltime.png).

<a id="doorkey-results"></a>
### MiniGrid DoorKey (E9, 100k, setups B and D)
Can a policy learn to pick up the key, unlock the door and reach the goal in a second
environment? [DoorKey 6×6](rlproj/envs/doorkey.py) gives a partial 64×64 RGB view and a
reward only for reaching the goal, decreasing with time. We sample actions on 24 training layouts
once each and 12 held-out layouts twice each at 0, 10k, …, 100k. SB3 finishes its rollout at
100,352 steps. The table scores the 100k checkpoint. Values are means ± sample SD across
training seeds 0–2. AUC integrates goal success over 0–100k by trapezoids and divides by 100k.
The methods share an action budget. PPO runs on setup B and DreamerV3 on D with replay ratio
128. The comparison cannot establish compute efficiency or isolate the effect of imagination.
The 72 held-out episodes per method and checkpoint reuse the same 12 layouts.

| Method | Training goal success | Held-out goal success | Held-out successes per seed (out of 24) | Held-out AUC |
|---|---:|---:|---|---:|
| Random (one evaluation) | 0/24 | 1/24 | – | – |
| PPO CNN (R35) | 4.17 ± 7.22% | 6.94 ± 12.03% | 5 / 0 / 0 | 3.68 ± 3.65% |
| PPO-LSTM (R36) | 1.39 ± 2.41% | 2.78 ± 4.81% | 0 / 2 / 0 | 2.08 ± 1.25% |
| PPO residual CNN (R37) | 36.11 ± 44.55% | 19.44 ± 30.14% | 13 / 0 / 1 | 10.97 ± 10.05% |
| DreamerV3 `size12m` (R38) | 100.00 ± 0.00% | 93.06 ± 2.41% | 23 / 22 / 22 | 61.60 ± 8.99% |

- **Completing the sequence.** At initialization, DreamerV3 picked up the key in 69/72
  held-out episodes, unlocked the door in 12 and finished in none. At 50k it unlocked the
  door in 72/72 and finished in 71/72. Each seed finished at least 23 of its 24 episodes.
  Mean goal success stayed above 90% at every measured checkpoint from 50k to 100k.
- **Where methods differ.** At 100k, residual PPO and DreamerV3 picked up the key in
  65 and 67 of 72 episodes, respectively. Residual PPO unlocked the door in 22 and finished
  in 14. DreamerV3 completed both steps in all 67 episodes where it picked up the key.
  Even random picked up the key in 22/24 episodes. PPO-LSTM showed no consistent advantage.
- **Encoder ablation.** The [skip connection](rlproj/adapters/sb3_features.py) adds a cropped
  input to the final convolution before ReLU. Both PPO policies use the same training settings,
  604,840 parameters and [matching initial weights](results/analysis/setup_b/t44_initial_weights.csv)
  within each seed. Held-out AUC increased in all three pairs. At 100k, the paired gain in
  held-out goal success was **+12.50 ± 18.16 pp**, with 8 of the 9 extra successes from
  seed 0. Replication is needed.

[Report comparison](report/doorkey-figures/05-method-comparison.pdf) · [DreamerV3 findings](report/doorkey-findings.md) ·
[Checkpoint counts](results/analysis/doorkey_checkpoints.csv) · [Per-seed results](results/analysis/doorkey_summary.csv) ·
[Config](configs/doorkey_overnight.yaml) · [Shared evaluations](results/doorkey_overnight/) ·
[Setup B run times](results/analysis/setup_b/t43b_t44_timing.csv) ·
[Goal curves](figures/doorkey_success.png) · [Milestones](figures/doorkey_milestones.png)

<a id="resource-shift"></a>
### Crafter resource distribution shift (E10, setup B)
Does training on more worlds reduce sensitivity to moving trees? We reused the standard-reward
DreamerV3 `size12m` checkpoints from R27 and R29. On 31 of 50 held-out worlds we moved all
70 initially visible trees to eligible empty grass outside the initial 9×7 view, choosing
tiles nearest to spawn by Manhattan distance. Tree count and spawn stayed fixed. Each pair
shares the same world, checkpoint, batch slot and action-sampling stream. We averaged the
490k and 500k results within each seed on those 31 worlds (62 episodes per condition).
We report mean ± sample SD across seeds 0–2.

| Training worlds | Original table success | Trees moved | Change (moved − original, pp) |
|---|---:|---:|---:|
| 1 (R27) | 34.41 ± 27.44% | 36.56 ± 28.32% | +2.15 ± 3.36 |
| 50 (R29) | 84.95 ± 7.96% | 87.63 ± 7.62% | +2.69 ± 0.93 |

The 50-world policies score higher in both conditions. We report changes as moved minus
original, so positive values mean higher success after relocation. The change for 50 worlds
minus the change for one equals the protocol’s drop for one world minus the drop for 50.
This contrast is **+0.54 ± 2.46 pp** overall, +2.15 pp at 490k and −1.08 pp at 500k. We see no clear
evidence that either group is less sensitive to this shift. The shortest static path to a tree
including interaction shortened on 22 worlds and stayed unchanged on nine (mean 4.90 → 4.00
actions, ignoring turns). This intervention changes both visibility and access.

We reproduced the 600 original T39b episodes and matched all 228 pairs on the 19 unchanged
worlds. Both checks are excluded from the estimates. Use the paired originals above as the
reference because the evaluation subset and batching differ from E6.

[Protocol](configs/crafter_shift_dec16.yaml) · [Tree swaps and frame hashes](results/analysis/setup_b/t45_layouts.json) ·
[Shared evaluations](results/crafter_shift_dec16/) · [Paired results](results/analysis/setup_b/t45_resource_shift.csv) ·
[Figure](figures/resource_shift.png)

<a id="rgsi-results"></a>
### Reliability-gated self-imitation (E11, T46, 250k, setup C)
Can DreamerV3 learn the table earlier if its actor also learns from real successes in replay?
Reliability-gated self-imitation (RG-SI) adds one loss to the actor. On real replay sequences it
raises the probability of actions whose real return beat the critic's estimate,
L_SI = −g · mean_t[max(R^rep_t − v(s_t), 0) / max(1, S) · log π(a_t | s_t)]. R^rep_t is the
real-reward λ-return that the replay value loss (`repval`) already computes. The weight g is the
reward head's mean absolute error on this batch's real reward events (|r| > 0.5), capped at 1.
It starts near 1 and falls as the reward head learns, so imagination takes over again.
SI is the same loss with g = 1. World model, critic and data collection are unchanged. Held-out
worlds, 50 episodes per checkpoint; brackets are 95% Wilson intervals.

| Method | Seeds | First step with ≥20% / ≥50% success at two consecutive checkpoints | Success 20k–100k | Placed a table, among episodes with wood, 20k–60k | Success 240k–250k | Crafter score, all maps, 240k–250k |
|---|---|---|---:|---:|---:|---:|
| PPO (R16, reference) | 3 | 60k / 60k / 30k; 180k / >250k / 240k | 24.8% [23–27] | 42% | 54.7% [49–60] | 4.99 |
| DreamerV3 `size12m` (R13) | 3 | 70k / 80k / 130k; 220k / 200k / 210k | 9.3% [8–11] | 1% | 58.0% [52–63] | 3.67 |
| `size12m` + SI (R42) | 3 | 60k / 60k / 30k; 220k / >250k / 180k | 23.9% [22–26] | 41% | 49.3% [44–55] | 5.79 |
| `size12m` + RG-SI (R41) | 3 | 40k / 60k / 40k; 160k / 190k / 190k | 24.0% [22–26] | 37% | 64.0% [58–69] | 6.22 |
| DreamerV3 `size1m` (R15) | 3 | >250k for all seeds | 2.6% [2–4] | 15% | 1.7% [1–4] | 2.38 |
| `size1m` + SI (R40) | 3 | 200k / 110k / 100k; >250k | 9.5% [8–11] | 24% | 24.7% [20–30] | 3.67 |
| `size1m` + RG-SI (R39) | 3 | 140k / 110k / 180k; >250k | 12.7% [11–15] | 33% | 28.7% [24–34] | 4.33 |

- **`size12m`.** Early success rises in every seed (12.9 / 14.9 / 0.2% → 24.7 / 20.9 / 26.4%) and
  matches PPO. Late success does not suffer: 64 / 65 / 63% vs 63 / 48 / 63% at 240k–250k, and
  every seed reaches 50% earlier.
- **`size1m`.** The original never learns the table within 250k; with RG-SI all three seeds do
  (0 / 1 / 4% → 29 / 33 / 24%).
- **All 22 achievements.** On all 100 evaluation worlds, `size12m` + RG-SI ends with Crafter score
  6.22 vs 3.67 for the original and 4.99 for PPO; its mean over the 0–250k score curve is
  4.11 ± 0.29 vs 2.92 ± 0.20 and 3.60 ± 0.11, every seed above every original and PPO seed. The
  original never makes a wood pickaxe or sword within 250k; with RG-SI both reach about 20%.
  [Composite table](results/analysis/extension/composite_table.md)
- **Mechanism (one run per method).** In the original, the actor's probability of placing a
  table in real states right before a placement is 0.0008, about 1/70 of a random choice among
  17 actions; with RG-SI it is 0.03–0.04. RG-SI's replay buffer holds more real placements
  (34 vs 8 at 40k, 76 vs 13 at 60k), and its reward head learns the +1 earlier (mean prediction
  0.44 vs 0.11 at 80k).
- **Gate.** In `size12m`, g falls from 0.97 to 0.41 by 40k and to 0.21 by 240k. SI is as good as
  RG-SI early (23.9% vs 24.0%), so self-imitation itself removes the avoidance. Late, `size12m`
  SI ends at 47 / 38 / 63% vs 64 / 65 / 63%, mainly because fewer SI episodes collect wood
  (72% vs 88%); SI varies widely between seeds, so the gate's benefit is moderately supported.
  Training time rises by about 15%.
- **Fewer steps.** DreamerV3 needs fewer environment steps than PPO only when its world model
  already predicts the target reward: with the Sparse reward `size12m` reaches 50% at
  40k–60k vs 70k–90k for PPO; with the standard reward the original starts later than PPO,
  and RG-SI restores an early start. This is steps, not compute ([P5](#p5)).
  [Steps to 20% / 50%](results/analysis/extension/steps_to_threshold.md)

[Detailed write-up (zh)](report/rgsi/extension_research_doc.md) · [English](report/rgsi/extension_research_doc_en.md) ·
[Brief](report/rgsi/extension_research_doc_brief_en.md) · [Summary table](results/analysis/extension/summary_table.md) ·
[Per-seed table](results/analysis/extension/per_seed_table.md) · [Shared evaluations](results/ext_sil_standard_250k/) ·
[Main results](figures/extension/final/fig4_main_results.png) · [Mechanism](figures/extension/final/fig3_mechanism.png) ·
[Gate ablation](figures/extension/final/fig5_gate_ablation.png) · [All achievements](figures/extension/final/fig7_all_achievements.png) ·
[Steps to learn](figures/extension/final/fig9_steps_to_learn.png) · [Method diagram](figures/extension/final/fig2b_dreamerv3_rgsi.png) ·
[Patch](third_party/PATCHES.md)

### Findings so far
- **RQ1:**
  - Under Standard reward, PPO learns fastest early on. Its 0–500k unseen AUC on setup C is 50.39% vs 46.88% for
    DreamerV3 `size12m` ([P10](#p10)). On setup B, PPO leads 94.7% to 75.3% when both
    methods get about three hours per seed ([P5](#p5)).
  - At equal step budgets on setup C, `size12m` catches up by ~250k and leads at 500k (not
    significant).
  - It also leads one step further down the tech tree: `make_wood_pickaxe` 51% / 46% vs PPO's
    41% / 39%. PPO has the higher Crafter score, the average over all 22 achievements (8.7 vs 7.7).
  - DreamerV3 `size1m` does not learn the table with the standard reward, even at 500k. For the
    small model the limit is its size, not the step budget ([P1](#p1)).
  - T34 (R25) completes the reward-setting experiment at `size12m`: Sparse reaches 100% / 87%
    final success and learns the target early in all three seeds. The uninterrupted seed-0
    comparison with R24 also favors Sparse per game step; hardware differs. This supports
    target-focused learning under the combined reward/termination setting, not a claim about
    compute time or world-model prediction quality ([P8](#p8)).
  - In the four-method Sparse comparison, DreamerV3 size12m reaches a sustained 50% unseen
    success rate at 40k, ahead of PPO CNN at 80k, DQN 3-step at 90k and PPO-LSTM at 130k.
    Over 490k–500k, PPO CNN and PPO-LSTM reach 94.7% and 94.0% unseen success, compared with
    89.7% for DQN 3-step and 87.0% for DreamerV3. [Sparse learning curves and interpretation](results/ablation_sparse_sb3_cuda_500k/sparse_research_summary.md)
  - Under Standard reward, PPO-LSTM trails PPO CNN at both 250k and 500k (67% / 58% vs PPO's 81% / 74% on the
    same setup, R22). It also goes less far down the tech tree (wood pickaxe 18% vs 39%). Plain
    DQN is unreliable across seeds (one of three seeds still at 0% at 500k), and 3-step returns
    fix that (67% / 53%), though DQN 3-step peaks near 77% around 370–440k and then drops.
- **RQ2:**
  - PPO, PPO-LSTM and DQN 3-step fall behind on unseen worlds after ~100k steps. `size12m` shows
    no gap at 250k.
  - The gap grows with training: `size12m` goes from +1 point at 250k to +16 at 500k, and PPO
    from +4 to +13 (setup C) ([P3](#p3)). On setup A, PPO with the same settings ends at +6
    (R22), so for PPO this growth is not reproduced.
  - The number of training worlds drives the gap. Trained on 1 world, PPO solves it every time
    but gets only 50% on unseen worlds (gap +50). Trained on 10 worlds the gap is +17, on 50 or
    500 worlds +6. Unseen-world success rises 50% → 72% → 74% → 80%; most of the gain comes from
    the first 10 worlds, and 50 vs 500 is within seed noise ([P3](#p3)).
  - DreamerV3 on setup B has gaps of +64, +39, +16 and +4 points across the same four pool sizes.
    At 500 worlds the unseen rate is 75.0% over the last two checkpoints and 90.7% at 500k
    alone. A single seed scored zero at 490k ([P3](#p3)).
  - Unseen-world success still rises with more training (PPO at 1M: 87%).
- **RQ3:**
  - `size1m` at ratio 32 never predicts an achievement reward (+1), not even on real frames.
  - At ratio 128 its reward predictor catches 30% (100k runs) to ~70% (500k, R15) of these rewards
    on real frames, and less when imagining ahead.
  - `size12m` catches ~93% on real frames and ~30–65% when imagining 1–16 steps ahead
    ([figure](figures/haozhe_stage2_crafter_standard_reward_500k/08_world_model_comparison.png)).
  - With the sparse reward, the small model's policy learns the table even though its reward
    predictor misses the table reward ([P2](#p2)).
  - In late T34 evaluation replay, `size12m` detected 55/59 worktable rewards with real
    observations and 43/59 when predicting 1–16 steps ahead. Early reports sampled too few
    worktable rewards to assess prediction when the policy first improved. [Sparse diagnostics](results/ablation_sparse_sb3_cuda_500k/sparse_research_summary.md#what-sparse-contributes-to-rq3)
  - With zero direct replay-value loss weight, `size1m` reaches 44.7% unseen success at 250k
    vs 46.7% with the default weight ([P2](#p2)). The reward-prediction metrics above come
    from replay memory ([P9](#p9)).
  - Early on, `size12m` rarely places a table even after collecting wood (1% at 20k–60k vs ~16%
    for a random policy). Adding an actor loss on real replay successes, weighted by the reward
    head's error (RG-SI), raises this to 37% and early success from 9.3% to 24.0%, without
    lowering late success (64.0% vs 58.0%, 3 seeds). It also lets `size1m` learn the table
    (28.7% at 250k) and lifts `size12m`'s Crafter score above PPO's (6.22 vs 4.99) ([P22](#p22)).
  - DreamerV3 learns the table in fewer environment steps than PPO only when its reward head
    already predicts the table reward (Sparse reward, or Standard with RG-SI); fewer steps is
    not less compute ([P5](#p5), [P22](#p22)).
- **Against published work:** our PPO at 1M, scored the way the Crafter paper scores it, gets 86% /
  73% / 40% on collect wood / place table / make wood pickaxe vs. the paper's 83% / 66% / 21%.

### Key figures
The most recent results for each model, side by side. Other figures are in `figures/`.

**1. All methods at 250k, plus DreamerV3 `size1m` at train ratios 32 / 64 / 128 (100k).** PPO
leads, PPO-LSTM and DQN 3-step follow, plain DQN is unreliable, and `size1m` stays near random.
![All methods at 250k, training worlds](figures/main_learning_curves.png)

**2. PPO vs DreamerV3 `size1m` vs `size12m` at 500k, training worlds (solid) and unseen worlds
(dashed).** `size12m` catches PPO by ~250k and leads at 500k. `size1m` does not learn the table.
![PPO and DreamerV3 at 500k, training and unseen worlds](figures/haozhe_stage2_crafter_standard_reward_500k/02_learning_curves_train_heldout.png)

**3. Generalization at 500k.** Final success per seed on both world sets. The gap is +13 points
for PPO and +16 for `size12m` (setup C). PPO with the same settings on setup A ends at +6 (R22,
figure 6).
![Generalization at 500k](figures/haozhe_stage2_crafter_standard_reward_500k/03_generalization.png)

**4. Reward ablation for DreamerV3 `size1m` at 250k.** Rewarding only the table helps the small model
(43% vs 13% on training worlds).
![Standard vs sparse reward, DreamerV3 size1m at 250k](figures/standard_vs_sparse_cuda_250k_place_table.png)

DreamerV3 `size12m`, T34 reward setting: full fresh seed-0 learning curves above, three-seed
final results below. [Interpretation and source audit](results/ablation_sparse_size12m_cuda_500k/reward_comparison.md).

![Standard vs sparse reward setting, DreamerV3 size12m at 500k](figures/ablation_sparse_size12m_cuda_500k/reward_comparison.png)

**Sparse reward at 500k, all four methods.** Dreamer learns worktable placement earliest
on held-out maps. PPO CNN and PPO-LSTM finish near 94% versus 87% for Dreamer.
[Thresholds, full-curve AUC, final scores and seed-level counts](results/ablation_sparse_sb3_cuda_500k/sparse_research_summary.md).

![Four methods under Sparse on training and held-out maps](figures/sparse_500k_learning_curves.png)

**5. World model, `size1m` vs `size12m`.** Reward-prediction error vs. how far ahead the model
imagines. `size12m` catches more achievement rewards at every horizon.
![World-model error, size1m vs size12m](figures/haozhe_stage2_crafter_standard_reward_500k/08_world_model_comparison.png)

**6. PPO on 1 / 10 / 50 / 500 training worlds (500k, setup A).** Left: final success on each
run's own worlds and on a fixed sample of 50 unseen worlds. Right: the gap during training. With 1 or 10
worlds the gap opens early and stays; with 50 or 500 it stays within about ±10 points.
![PPO on 1 / 10 / 50 / 500 training worlds](figures/worlds_500k_gap.png)

**7. DreamerV3 on 1 / 10 / 50 / 500 training worlds (500k, setup B).** The left panel shows
mean success and sample SD over three seeds. Each line on the right follows one seed.
![DreamerV3 by training pool size](figures/t39b_worlds.png)

## Problem log
This log is the chain of reasoning behind every run. Each problem gets an ID that does not change.
Every task in [PLAN.md](PLAN.md) names the problem it addresses, and every entry records the full chain:

> **Observed** (with run IDs) → **Why it matters** → **Hypothesis** → **Tried** (task / run → result)
> → **Status** → **If it fails** (the alternative) → **New problems** it raised (new IDs, linked).

How to use it:
- Before starting work, find the problem it addresses, or add a new entry.
- After a run, its owner adds the result under **Tried** and updates **Status**.
- A new problem found along the way gets the next free ID and a link from the entry that raised
  it. This is how we check whether each fix actually solved its problem.

Status values: **solved** · **partly solved** · **open** (next step planned) · **decision** (a
choice we made, not something to measure) · **closed** (answered; new runs are low priority).

### Index
| ID | Problem | Type | Status | Next task (owner) |
|---|---|---|---|---|
| [P1](#p1) | DreamerV3 does not learn the target | RQ1 | **solved** for `size12m` | optional `size25m` T41 (Haozhe) |
| [P2](#p2) | How does the table reward reach DreamerV3's policy when its reward predictor misses it? | RQ3 | open, T35a complete (Cosmo) | T35b (Haozhe) |
| [P3](#p3) | The train–unseen gap grows with training | RQ2 | partly solved, gap shrinks with more worlds for both methods | T39 PPO (Kevin) and T39b (Cosmo) done |
| [P4](#p4) | Does DreamerV3's lead grow with the length of the tech-tree chain? | RQ1 | closed: small lead at every step, not significant | – |
| [P5](#p5) | Learning per game step vs. per hour of compute | RQ1 | closed on setup B | T37, T40 done (Cosmo) |
| [P6](#p6) | Not every method has a 500k run | validity | **solved** | T33 done (Kevin) |
| [P7](#p7) | Main `size12m` result is a resumed run; GPU setups differ | validity | open | T32 (Haozhe) |
| [P8](#p8) | Reward ablation not at the main model size | validity | four-method 500k comparison complete | T34 and T42 done |
| [P9](#p9) | RQ3 measured on replay memory, not on unseen-world games | validity | open | T15 (Haozhe), T16 (Kevin) |
| [P10](#p10) | Seed variance is hidden by the "final" number | validity | per-seed curves and AUC complete | T36 done (Cosmo) |
| [P11](#p11) | Times from different machines are not comparable | validity | same-device comparison complete | T37 done (Cosmo) |
| [P12](#p12) | Code behind R13–R16 is not in git | practical | open | T31 (Haozhe) |
| [P13](#p13) | Result folders and summaries are inconsistent | practical | open | each owner |
| [P14](#p14) | Which results get space in the final report | scope | **decision** | decided by all members once the 500k and mechanism runs are in |
| [P15](#p15) | Crafter was not reproducible | practical | solved | – |
| [P16](#p16) | World generation was the bottleneck | practical | solved | – |
| [P17](#p17) | DreamerV3 had no learning curves | validity | solved | – |
| [P18](#p18) | Evaluation was too noisy at 20 episodes | validity | solved | – |
| [P19](#p19) | Upstream DreamerV3 dropped its world-model metrics | practical | solved | – |
| [P20](#p20) | R17–R23 ran on uncommitted code; an edit mid-run broke one evaluation | practical | solved | – |
| [P21](#p21) | Can the baselines learn DoorKey, and does the encoder matter? | RQ1 | partly solved | T43 (Haozhe), T43b and T44 (Cosmo) done |
| [P22](#p22) | DreamerV3's actor avoids placing the table early, although real successes are in replay | RQ3, RQ1 | partly solved (RG-SI, E11) | T46 done (Haozhe), 3 seeds each |

### Research problems
<a id="p1"></a>
#### P1. DreamerV3 does not learn the target · RQ1 · solved for `size12m`
- **Observed:** `size1m` at ratio 32, 100k steps (R7): 4.7% / 2.7%, the same as random play.
- **Why it matters:** without a DreamerV3 that learns, there is no model-based method to compare.
- **Tried:**
  1. *Hypothesis: too few updates per step.* Ratio 64 (R8): 2% / 6%. ✗ No change.
  2. Ratio 128 (R9): the policy learns, but only easy achievements (saplings 97% vs 51% for random
     play), and places 0 tables in 100 episodes. ◐ This raised **P1.a**: the standard reward gives
     the same +1 for every achievement, so the cheap ones win.
  3. *For P1.a:* reward only the table (R10, 100k): learns late, 17.7% / 17.0%. ◐
  4. Longer, on a GPU (R12, 250k): 42.7% / 38.3%. ◐ Learns, but PPO with the same reward reaches
     96.0% / 82.3% (R6).
  5. Same budget with the standard reward (R11, 250k): 13.0% / 10.3%, learning on 1 of 3 seeds. ✗
  6. *Hypothesis: the model is too small.* `size12m` needs ~18 h per 100k steps on setup A (too
     slow; solved by running on setup C, 2.2 h per 250k). R13 (250k): 58.7% / 58.0%. R14 (500k):
     93.3% / 77.0%. ✓
  7. *Check: is it size or budget?* `size1m` at 500k (R15): 1.7% / 3.0%. ✓ Size is the fix.
- **Status:** solved for `size12m`. `size1m` with the standard reward is reported as a finding
  ("too small to learn the target"). More runs of it are low priority.
- **New problems raised:** [P7](#p7) (R14 was resumed), [P8](#p8) (ablation at `size12m`),
  [P2](#p2) (how the sparse reward reached the policy).
- **Optional next step:** a `size25m` point (T41) for a three-point size curve, after the scope
  review.

<a id="p2"></a>
#### P2. How does the table reward reach DreamerV3's policy when its reward predictor misses it? · RQ3 · open
- **Observed:**
  - At ratio 32 the reward predictor catches 0% of achievement rewards (R7, 3 seeds), and 5% at
    ratio 64 (R8).
  - With the sparse reward (R10) it catches almost none of the table rewards (1 of 15 on seed 1, 0
    on seeds 0 and 2), yet the policy learns the table.
  - In the opposite direction, `size1m` at 500k (R15) catches ~70% of rewards on real frames, yet
    its policy fails.
- **Why it matters:** RQ3 asks whether world-model errors explain the policy. Both observations
  say the reward predictor alone does not.
- **Hypothesis:** DreamerV3's value network is also trained on the real rewards stored in replay
  (the `repval` loss, `third_party/dreamerv3/dreamerv3/agent.py:219`, weight 0.3). So the reward
  reaches the policy through the value network.
- **Tried:**
  1. Value check (T28, `scripts/value_check.py`, R10 checkpoints). At 100k the value network rates
     states higher in games that go on to place a table (+17% to +56%) and when the agent holds
     wood (+17% to +98%). Neither shows at 50k or 90k. ◐ This supports the hypothesis but does not
     prove it.
  2. T35a (Cosmo, setup B) pairs R26 with R12 by training seed on the sparse task. Both use
     `size1m`, ratio 128, bf16, 250k steps and the same evaluation worlds. R26 sets
     `agent.loss_scales.repval` from 0.3 to 0. The branch still computes diagnostics and the
     imagined value loss stays active (see `dreamerv3/agent.py` in the pinned submodule).
     At exactly 250k, held-out success is 44.7% (64 / 16 / 54%) vs 46.7% (60 / 38 / 42%) for R12.
     The paired change is −2.0 ± 17.8 points (mean ± seed SD). Pooling 240k and 250k gives 42.3%
     vs 38.3%. Mean held-out AUC over 0–250k is 26.64% vs 15.32%.
     [Pairs](results/analysis/setup_b/t35a_paired.csv) · [Summary](results/analysis/setup_b/t35a_summary.csv)
     · [Curves](figures/t35a_repval.png).
- **Status:** the small model learned with zero direct replay-value loss. The three pairs leave
  the size of the effect uncertain and do not identify which other signal drove learning.
- **Next:**
  - T35b (Haozhe): the same at `size12m`. T34 now satisfies the learning prerequisite;
    choose a setup matched to its Sparse baseline (R25 used L4/setup D) before running.
  - Check reward recall for each achievement on unseen-world games ([P9](#p9)).
- **New problems:** [P22](#p22): the actor avoids the table early even though real successes
  reach the critic through `repval`; T46 tests a direct path from replay to the actor.

<a id="p3"></a>
#### P3. The train–unseen gap grows with training · RQ2 · partly solved (both pool sweeps complete)
- **Observed:** `size12m` goes from +1 (R13, 250k) to +16 points (R14, 500k), and PPO from +4 to
  +13 (R16). Unseen worlds are not harder in themselves: random play does better on them (4.5% vs 2.0%).
- **Hypothesis:** with only 50 training worlds, longer training memorizes them.
- **Design (T39, 2026-12-01):** env config key `train_pool: N` = training worlds 0..N−1
  (`rlproj/envs/crafter_task.py` `split_pool`). Pools are nested, and N = 50 is exactly the
  default pool, so every earlier run is the N = 50 point. The harness evaluates "training worlds"
  on the run's own pool, and the unseen worlds stay 10000–10099. PPO at 500k (where the gap was
  largest) × 3 seeds × N = 1 / 10 / 50 / 500, all on setup A, configs
  `worlds_ppo_cnn_pool{N}_500k.yaml`, results in `results/worlds_500k/`. Caching 500 worlds costs
  ~35 MB per process (measured: 0.07 MB per world). T39b uses the same config key.
  - **Caveat:** N = 1 depends on what world 0 happens to look like. If N = 1 is an outlier, add
    other single worlds before reading a trend.
- **Result (T39 PPO, 2026-12-01):** R20–R23, `results/worlds_500k/gap_by_worlds.md`,
  `figures/worlds_500k_gap.png`. Final training / unseen success (gap):
  1 world 100.0% / 50.3% (+50), 10 worlds 89.3% / 72.0% (+17), 50 worlds 80.7% / 74.3% (+6),
  500 worlds 86.7% / 80.3% (+6).
  - The gap shrinks as the number of worlds grows, as the hypothesis predicts, but it stops
    shrinking at 50: 50 and 500 worlds both end at +6.
  - Memorizing shows up during training only with few worlds. With 1 world the gap is ~+50 from
    50k steps on. With 10 worlds it grows from ~+5 (50k) to ~+20 (200k) and stays there. With 50
    or 500 worlds it stays within about ±10 points for the whole run.
  - Unseen-world success: 50% → 72% → 74% → 80%. The first 10 worlds give most of the gain. 50 vs
    500 worlds (+6 points) is within seed noise: unseen success per seed spans 63–82% at 50
    worlds and 74–91% at 500.
  - One world is already enough for 50% on unseen worlds, so most of what the table needs (find
    a tree, collect wood, place) transfers between worlds.
  - More worlds slow learning on the training worlds: 50% success is reached at 20k (1 world),
    90k (10), 100k (50) and 150k (500) steps.
- **What this says about the original observation:** R22 runs R16's settings on setup A and ends
  at +6, not +13. So with 50 worlds, PPO does not reliably memorize; R16's +13 is within the
  spread between setups and seeds ([P7](#p7), [P10](#p10)).
- **Result (T39b, Cosmo, setup B):** the DreamerV3 gap drops from +16.3 to +3.7 points between
  50 and 500 worlds. Training success also falls, so the smaller gap alone does not establish
  improved unseen performance. N = 1 uses world 0 only.
- **500-world check:** R30 seed 1 scored 92% / 92% (train / unseen) at 480k, 0% / 0% at 490k
  and 98% / 94% at 500k. An independent evaluation of those checkpoints with the same settings
  reproduced [all 300 episode records](results/t39b_setup_b_500k/dreamerv3_size12m_pool500/seed1/recheck_480k_500k.json).
  We retain 490k. The unseen difference (500 minus 50 worlds) is −2.0 points over the final two
  checkpoints and +15.3 points at 500k alone. The reason for the dip remains open.
- **Follow-up (T45, Cosmo).** [Paired tree relocation](#resource-shift) changes success by
  similar amounts for R27 and R29. A visibility-only test would also match resource distance.
- **Next:** inspect action frequencies around the dip and check other single training worlds.
  Compare training and unseen worlds directly, including the distance to the nearest tree.

<a id="p4"></a>
#### P4. Does DreamerV3's lead grow with the length of the tech-tree chain? · RQ1 · closed
- **Observed:** at 500k, `size12m` vs PPO on collect wood → place table → make wood pickaxe:
  98.7 vs 96.0, 93.3 vs 88.0 and 51.0 vs 41.3 (training worlds). The lead may grow with each
  step of the chain.
- **Next:** T38 (Kevin): success at every step of the chain for every method, computed from the
  per-episode achievement columns the harness already saves. It needs no new runs.
- **If it fails** (no trend): report it as "no difference beyond the target" and close.
- **Result (T38, 2026-12-01):** `plots/tech_tree.py` →
  [`results/analysis/tech_tree/tech_tree.md`](results/analysis/tech_tree/tech_tree.md),
  [`figures/tech_tree.png`](figures/tech_tree.png). Chain from `crafter/data.yaml`: wood → table
  → wood pickaxe → stone → stone pickaxe → iron → iron pickaxe → diamond.
  - At 500k (setup C), `size12m` vs PPO, training worlds: wood 98.7 vs 96.0, table 93.3 vs 88.0,
    wood pickaxe 51.0 vs 41.3, stone 23.0 vs 18.0. Unseen worlds: 92.7 vs 86.0, 77.0 vs 75.0,
    46.3 vs 39.0, 25.3 vs 15.3. The lead is 2–10 points at every step, and the 95% intervals
    overlap at every step, so the data does not show the lead growing with depth.
  - No method gets past `collect_stone` (stone pickaxe ≤ 0.3%), so the chain says nothing about
    steps 5–8.
  - At 250k `size12m` almost never makes a pickaxe (0.3%) while PPO on setup A does 15%: DreamerV3
    learns the later steps between 250k and 500k.
  - Model-free at 500k on setup A (R22, R17–R19), training worlds: wood pickaxe PPO 38.7%,
    PPO-LSTM 18.3%, DQN 3-step 2.3%, DQN 1.0%. DQN 3-step matches PPO-LSTM on the table (67%)
    but almost never goes further.
- **Status:** closed (no significant trend for DreamerV3; new runs are low priority). The table
  updates itself when `plots/tech_tree.py` is rerun with new runs added to its list.

<a id="p5"></a>
#### P5. Learning per game step vs. per hour of compute · RQ1 · closed on setup B
- **Observed:** on setup C, PPO needs ~3 min for 500k steps and `size12m` needs ~4.5 h.
- **Tried (T37, T40, Cosmo):** after the [same-device timing runs](#p11), pair PPO and DreamerV3
  by training seed and time on setup B. The three PPO processes ran 2.1–5.0 s longer than their
  paired budgets. The [table](results/analysis/setup_b/t40_walltime.csv) separates sampled steps
  from the steps in completed PPO rollouts. Both policies use the same 50 worlds per split.
- **Result:** PPO leads on unseen worlds in all three pairs. R29 uses the exact 500k snapshot
  here, so its 75.3% differs from the pooled 77.0% in E6. The result applies to elapsed training
  time on this machine. PPO had many more interactions with the environment.

<a id="p21"></a>
#### P21. Can the baselines learn DoorKey, and does the encoder matter? · RQ1 · partly solved
- **Observed.** Crafter alone leaves open whether our results carry over to a second task.
  In [DoorKey](#doorkey-results), picking up the key is common even under random actions.
- **Hypothesis.** Memory or a skip connection could help the policy complete the sequence.
- **Tried (T43, T43b, T44).** R35–R38 share the layout split and action budget. DreamerV3
  learned the full sequence in all three seeds. The residual variant improved held-out AUC
  over PPO, but final success varied sharply by seed ([P10](#p10)).
- **Status.** Comparison complete. More paired seeds would test how often the residual gain repeats.

<a id="p22"></a>
#### P22. DreamerV3's actor avoids placing the table early, although real successes are in replay · RQ3, RQ1 · partly solved
- **Observed.** Under Standard reward, `size12m` (R13) trails PPO early: 9.3% vs 24.8% held-out
  success over 20k–100k. Among episodes that collected wood at 20k–60k, it placed a table in 1%,
  below an untrained random policy (~16%) and PPO (42%). In R24, the actor gives placing a table
  probability 0.0008 in real states right before a placement, about 1/70 of a random choice.
  `size1m` (R15) never learns the table within 250k.
- **Why it matters.** The agent is not just slow: it avoids an action that its own replay
  buffer shows to be rewarded. This is a direct case of RQ3, where a world-model error shapes
  the policy ([P2](#p2) asks the related question of how the reward reaches the policy).
- **Hypothesis.** The actor learns only from imagined rollouts. The world model learns early
  that placing a table uses up wood, but the reward head learns the +1 only around 100k. In
  imagination the action therefore looks costly and unrewarded. Real successes reach the
  critic through `repval`, but not the actor.
- **Tried (T46, Haozhe, setup C).** RG-SI adds an actor loss on real replay sequences that
  imitates actions whose real return beat the critic, weighted by the reward head's current
  error on real reward events (R39, R41); SI uses a fixed weight of 1 (R40, R42). See
  [E11 results](#rgsi-results): `size12m` early success 9.3% → 24.0% (3 seeds), `size1m` final
  success 1.7% → 28.7% (3 seeds), table placements after wood 1% → 37%, `size12m` final
  success 58.0% → 64.0%, Crafter score 3.67 → 6.22 (PPO 4.99).
- **Status.** The early gap closes at `size12m` without hurting late success, and `size1m` learns
  the table (3 seeds each). Fixed-weight SI removes the early avoidance as well; late in training
  it ends lower at `size12m` in 2 of 3 seeds, so the gate likely helps, with wide seed variance.
  The mechanism measurements are single runs.
- **Next.** More seeds for the gate ablation and repeated mechanism probes. A per-reward gate,
  since g follows frequent rewards. Training beyond 250k. Test RG-SI under the Sparse reward
  against R25.
- **New problems.** None yet.

### Validity problems (could a result be wrong or unfair?)
<a id="p6"></a>
#### P6. Not every method has a 500k run · solved
- **Observed:** PPO and DreamerV3 have 500k runs (R14–R16). PPO-LSTM and DQN 3-step stop at 250k
  (R2, R4).
- **Next:** T33 (Kevin, setup A): PPO-LSTM, DQN and DQN 3-step to 500k × 3 seeds, ~4 h with
  evaluation.
- **Result (T33, 2026-12-01):** R17–R19, `results/main_500k/`, figures
  `figures/main_500k_learning_curves.png` and `figures/main_500k_generalization.png`. Final train /
  unseen: PPO-LSTM 67.3% / 57.7%, DQN 3-step 67.0% / 52.7%, DQN 24.7% / 24.3% (seeds 33 / 0 / 41%
  on training worlds). The order at 500k is PPO ≈ DreamerV3 `size12m` > PPO-LSTM ≈ DQN 3-step >
  DQN. Same configs as at 250k except the budget (DQN's exploration fraction therefore covers
  50k steps instead of 25k).
- **New problem raised:** DQN 3-step reaches ~77% around 370–440k and ends at 67%; the "final"
  number understates it. This belongs with [P10](#p10) (seed variance and the final number).
- **Note:** PPO gives the same result on setups A and C at 250k. At 500k, R22 (PPO with R16's
  settings on setup A) gets 80.7% / 74.3% vs R16's 88.0% / 75.0%: the same on unseen worlds, 7
  points lower on training worlds (intervals touch). R22 is the same-setup PPO baseline for
  R17–R19 ([P10](#p10)).

<a id="p7"></a>
#### P7. Main `size12m` result is a resumed run; GPU setups differ · open
- **Observed:**
  - R14 restores R13's checkpoint and replay memory at 247–249k and trains to 500k.
  - Setups B and C use different JAX versions and precision.
  - `size1m` at 250k: 13.0% on B vs 0.3% on C.
  - R13 seed 2 started 7 h after seed 1 finished, and its summary mentions a report first written
    for two seeds. It may have been re-run; its data are complete.
- **Why it matters:** resuming, or the setup itself, could explain part of the main result.
- **Check completed / remaining:**
  - T32's fresh 500k seed-0 training, evaluation and comparison are complete (R24, below).
  - Agree on one CUDA lock file for any new comparison, with `compute_dtype` in every config.
  - Haozhe confirms what happened to R13 seed 2.
- **T32 local setup (2026-12-10):** `configs/dreamer_size12m_r128_cuda_500k_scratch.yaml`
  uses the same Standard-reward environment, training flags, precision, checkpoint cadence
  and shared evaluation settings as R14, with a new experiment directory and no restored
  checkpoint/replay. Run seed 0 only:
  `venv_dreamer/bin/python scripts/run_dreamer_experiment.py --config configs/dreamer_size12m_r128_cuda_500k_scratch.yaml --seed 0`.
  Models/logs go to `runs/standard_size12m_scratch_cuda_500k/`; small results go to
  `results/standard_size12m_scratch_cuda_500k/`. The existing launcher trains, converts logs
  and evaluates the full checkpoint grid.
- **T32 result (R24, 2026-12-10):** training and shared evaluation completed: 51 checkpoints
  and 5,100 games. Final (490k + 500k, 100 games/split) train / heldout success is
  **93.0% / 85.0%**, versus **96.0% / 81.0%** for historical R14 **seed 0**, not its
  three-seed aggregate. Both success-interval pairs overlap. The fresh run reaches similarly
  high task success without a restored checkpoint; this supports main-result validity but
  does not prove statistical equivalence or isolate a causal resume effect. Training return
  is lower (6.18 vs 7.18); do not describe all reward/behavior metrics as identical.
  The complete curves cross and fluctuate. Their normalized full 0–500k success AUCs are
  62.86% / 53.36% (fresh train / heldout) and 60.34% / 51.85% (historical).
  Historical AUC uses R13 strictly before the 247,020-step restore, then R14; it does not
  integrate R14's partial range alone or include the discarded initial branch after restore.
  See [comparison and interpretation](results/standard_size12m_scratch_cuda_500k/comparison_seed0.md),
  [source/validation record](results/standard_size12m_scratch_cuda_500k/comparison_validation.json)
  and [curves](figures/standard_size12m_scratch_cuda_500k/seed0_scratch_vs_continued.png).
  Regenerate with `venv_baseline/bin/python plots/compare_scratch_resume.py`.
  Figure regeneration uses the shared CSV/JSON files only. Add `--verify-local-run` only
  for optional checks of the original local checkpoints and launch sources.
  No additional training is launched by this summary. R13 seed-2 provenance and cross-setup
  precision/version questions remain open; T32 is not marked fully closed for that reason.
- **If it fails** (the from-scratch run differs): re-run all 3 seeds from scratch (~13 h) and
  report those instead.

<a id="p8"></a>
#### P8. Reward-setting comparison at 500k · experiment complete
- **Question:** does a target-focused setting still help `size12m`, which already learns the
  table with Standard reward? Earlier Sparse experiments used only `size1m` (R10, R12).
- **Completed (T34/R25, 2026-12-10):** three fresh 500k seeds on Colab L4 (setup D), with
  51 shared-harness checkpoints and 5,100 games per seed. Imported archive, config, source
  snapshot and result checksums passed; aggregate tables agree with individual episodes.
- **Result:** final train / held-out success **100% [98.7,100] / 87% [82.7,90.3]** (300
  games/split), versus Standard R14's **93.3% / 77%**. Sparse held-out seeds are **92/83/86%**.
  The remaining train–held-out gap is 13 points. Every Sparse seed first reaches 50% success
  on each split at 40k–50k steps; fresh Standard seed 0 (R24) takes 150k / 200k. Full 0–500k
  seed-0 success AUC is 88.80% / 80.90% Sparse versus 62.86% / 53.36% Standard.
- **Completed (T42/R32–R34, 2026-12-14).** Three fresh 500k Sparse seeds per model-free
  method on setup C. The shared harness scored 45,900 games across nine runs. The four-method
  comparison records full-curve AUC, sustained thresholds, seed-level results and the final
  train–held-out gap. [T42 results and regeneration](results/ablation_sparse_sb3_cuda_500k/sparse_research_summary.md)
- **Interpretation:** this target-focused setting produces successful behavior earlier and
  improves final point estimates in the available runs. It changes both reward and success
  termination. Standard used setup C, Sparse setup D; matching flags/JAX/fp32 do not make
  this a same-hardware causal test. The fresh full-curve comparison has one Standard seed;
  the three-seed final comparison retains R14's historical provenance caveat (P7).
- **Use:** include in RQ1/E5, with held-out performance as supporting RQ2 evidence. T35b's
  learning prerequisite is satisfied; reward-prediction quality and `repval` causality remain
  open. Plan any mechanism comparison against this Sparse baseline on a matched setup.
- **Files:** [analysis and regeneration](results/ablation_sparse_size12m_cuda_500k/reward_comparison.md),
  [figure](figures/ablation_sparse_size12m_cuda_500k/reward_comparison.png),
  [import audit](results/ablation_sparse_size12m_cuda_500k/import_validation.json).
  Model files, raw metrics and the original download remain in ignored `runs/`; only small
  results, analysis code and figures belong in Git. No additional training was run for analysis.

<a id="p9"></a>
#### P9. RQ3 measured on replay memory, not on unseen-world games · open
- **Observed:** every world-model error so far comes from the agent's own replay memory, which
  overlaps its training data.
- **Next:**
  - T15 (Haozhe): complete. All three final size12m 500k policies were collected on the same
    100 held-out worlds, producing 300 episodes and 55,463 transitions on the RTX 5070 Ti.
    Small tables, metadata and trajectory checksums are in
    [results/heldout_500k](results/heldout_500k/collection_summary.csv).
    Raw trajectories stay under `runs/heldout_500k/`.
  - T16 (Kevin): run `wm_eval` on those games, with recall per achievement type (table vs.
    sapling, wood, ...).
  - Kevin tests the code on `size1m` checkpoints on setup A. The GPU owners run it on their own
    checkpoints, so no checkpoints need to be copied.
- **T15/T16 design (collector format implemented 2026-12-09; Kevin's reader pending):**
  - *T15 implementation (2026-12-09).* `scripts/collect_heldout.py` records games by wrapping
    the environments used by the shared harness. The policy adapter, map ordering and per-slot
    episode resets are the same as evaluation. `configs/collect_heldout_dreamer_size12m_500k.yaml`
    selects one explicit 500k checkpoint and all 100 held-out worlds, with 8 slots and RNG 1234.
    The games use the original training environment settings. Smaller verification runs use
    a separate collection YAML.
  - *Data contract for T15 (schema version 1).* One compressed `.npz` per episode, loadable with
    `np.load(path, allow_pickle=False)`. For T actions, `image` is [T+1, 64, 64, 3] uint8,
    `action` is [T] int32, and `reward` is [T] float32. Action i takes image i to image i+1
    and produces reward i. All steps are recorded, including the final observation.
    `is_first` [T+1] bool marks only image 0. `is_terminal` and `is_truncated` are [T] bool,
    identifying true termination and the time limit respectively. End a window at either flag.
  - *Achievement labels.* `achievement_names` stores the ordered names from
    `crafter.constants.achievements`; `unlock_mask` [T, 22] bool records every first unlock,
    derived from the full `info["achievements"]` counts. The draft `unlock` [T] int16 field
    is retained, with -1 for no unlock, an achievement index for a single unlock, and -2 for
    multiple simultaneous unlocks. Per-achievement analysis uses `unlock_mask`.
    Scalar `world_seed`, `split` ("heldout") and `schema_version` (1) complete the file.
  - *Files and provenance.* Raw trajectories stay under
    `runs/heldout_500k/<method>/seed<k>/step_500000/world_<world_seed>.npz`.
    The same directory contains `meta.json` with the source config, checkpoint path and SHA-256,
    ordered world list, device, code version and status, plus `eval.csv` and
    `eval_episodes.csv` written by the shared harness. Completed files are published only after
    compression finishes. An existing output directory is refused to avoid mixing collections.
    Collection never adds these games to training replay.
    Keep `n_envs` fixed when reproducing a collection, as policy sampling depends on batch size.
  - *Required local model files.* Cloning this repository supplies code, configs and result
    tables. Checkpoints are excluded by CONTRIBUTING rule 4. The collector needs the selected
    training run's `runs/<source-exp>/<method>/seed<k>/ckpt_steps/step_<n>/` directory, containing
    `agent.pkl`, `info.json` and `done`, and the matching Dreamer environment. It loads the
    saved model directly. Training replay files are unnecessary for this collector.
    To analyze the same policy on another machine, the owner must separately provide that
    checkpoint and the raw `.npz` trajectories. Under the existing work split, Kevin implements
    and tests the reader on his own size1m checkpoint, and each model owner runs it locally
    and shares small analysis CSVs. No checkpoint download is configured in this repository.
  - *T16 input conversion.* Images are observation-aligned. The reader can prepend zero reward,
    False terminal and False time-limit flags, and append a dummy final action, to construct
    Dreamer's observation-aligned sequences. It derives `is_last` from either ending flag.
    The final action has no successor and must never be scored as a real transition.
    k=0 in the existing report is pooled over the observed context; it is not a single future step.
  - *Why per-step labels.* DreamerV3's `report` only accepts the agent's own input keys, so the
    achievement label cannot go through the model. The patched report will also return the
    per-step predicted reward (array, not only the summed counts), and `wm_eval` matches it with
    `unlock_mask` on the host. This needs a small addition to the existing patch
    (`third_party/PATCHES.md`).
  - *Output.* Next to `wm_error_*.csv`: `wm_recall_by_achievement.csv` with recall at k = 0
    (observed) and k = 1–16 (imagined) per achievement type, with counts, so rare ones (table,
    sapling) are not hidden in the average.
  - *Test on setup A.* `size1m` checkpoints (R10 seed 0) on a few held-out games, checked against
    the current replay-based numbers at k = 0.
- **Feeds:** [P2](#p2) (if the `repval` test fails).

<a id="p10"></a>
#### P10. Seed variance is hidden by the "final" number · per-seed analysis complete
- **Observed:**
  - `size12m` seed 2 drops to 10% at 320k and is back to 82% at 330k.
  - `size1m` with the standard reward learns on 1 of 6 seeds (R11, R15).
  - R14's original partial-range AUC (80.9%) and "steps to 50%" (250k) cover only 247k–500k, so they cannot be compared
    with the other runs.
  - New from T33 (R17–R19): DQN 3-step peaks near 77% around 370–440k and ends at 67%, so its
    final number understates it. Plain DQN learns on 2 of 3 seeds at 500k (33 / 0 / 41%).
  - New from T39 (R20–R23): unseen-world success per seed spans 63–82% (50 worlds) and 74–91%
    (500 worlds). PPO's gap at 500k is +13 on setup C (R16) and +6 on setup A (R22) with the
    same settings. Three seeds cannot tell setup from seed here.
- **Already there:** the [success-by-seed figure](figures/haozhe_stage2_crafter_standard_reward_500k/06_success_by_seed.png)
  shows every seed of R14–R16 over 0–500k. The [PPO pool results](results/worlds_500k/gap_by_worlds.csv)
  list final rates by seed for R20–R23.
- **T36 (Cosmo):** [curves and normalized AUC](results/analysis/seed_auc/README.md) cover
  R1–R30. R7–R9 have only one shared evaluation each per seed. R31 has only the initial and
  time-limit evaluations, shown as [paired endpoints](figures/t40_walltime.png) against R29.
- **Result:** including R13's early checkpoints in R14 gives 46.88% held-out AUC over 0–500k
  vs 50.39% for R16 on setup C. The ordering flips for the final two checkpoints (77% vs 75%).
  R30's [490k dip](#p3) illustrates why we show individual seeds alongside averages.

<a id="p11"></a>
#### P11. Times from different machines are not comparable · same-device runs complete
- **Observed:** the project rule was that compute-cost numbers come from the M2 Max, but
  `size12m` cannot run there in reasonable time.
- **T37 (Cosmo, setup B):** one standard-reward run per method or variant, seed 0, nominally
  50k steps. We subtract the 10k timestamp from the 50k timestamp and divide by four.
  This omits startup and the first 10k. PPO and PPO-LSTM finish their rollouts at 50,176 steps.
  These [GPU run records](results/analysis/setup_b/t37_timing.csv) are separate from the
  [idle M2 Max compute benchmark](results/timing/summary.md).

| Method | Seconds / 10k (10k–50k) | Env steps / s | Whole training process (s) |
|---|---:|---:|---:|
| PPO | 8.19 | 1,221.1 | 152.4 |
| PPO-LSTM | 21.32 | 469.1 | 216.0 |
| DQN | 33.60 | 297.6 | 216.1 |
| DQN 3-step | 34.51 | 289.8 | 222.5 |
| DreamerV3 `size12m`, ratio 128 | 224.25 | 44.6 | 1,193.0 |

### Practical problems
<a id="p12"></a>
#### P12. Code behind R13–R16 is not in git · open
- **Observed:** the resume launcher and the figure and summary scripts behind R13–R16 are in a
  folder outside git, and every setup-C `meta.json` records `git.dirty = true`.
- **Next:** T31 (Haozhe) commits them, with a short test that a resumed run continues at the right step.

<a id="p13"></a>
#### P13. Result folders and summaries are inconsistent · open
- **Observed:** some results and figures sit in folders named after people (`haozhe_stage1/2`),
  one summary is in Chinese, and the venv names differ from the project convention (`.venv-*`).
- **Next:** each owner moves their own results to experiment names (for example
  `results/main_500k/`) and writes the summary in English.

<a id="p14"></a>
#### P14. Which results get space in the final report · decision
See [Model scope](#model-scope-start-broad-then-trim).

<a id="p20"></a>
#### P20. R17–R23 ran on uncommitted code; an edit mid-run broke one evaluation · solved
- **Observed:** T33 and T39 ran while the `train_pool` key was still uncommitted, so their
  `meta.json` records `git.dirty = true` on the Nov 18 commit. While T33 was training, the edit to
  `rlproj/envs/crafter_task.py` made PPO-LSTM seed 0's evaluation fail on import (the training
  process had loaded the old module). Training itself was complete.
- **Fix:** the evaluation was re-run (`scripts/eval.py`), and a recovery check confirmed all 21
  runs have every checkpoint trained and evaluated. The code they ran is committed with the
  `train_pool` key. Rule kept: don't edit `rlproj/` while runs are going.

### Solved earlier
<a id="p15"></a>
- **P15. Crafter was not reproducible.** The same world seed and actions could give different
  games, because of Python set ordering when creatures despawn. Fixed in our wrapper and covered
  by tests (`third_party/PATCHES.md`).

<a id="p16"></a>
- **P16. World generation was the bottleneck** (0.5 s per reset). A per-seed world cache brought it
  to ~1 ms, and env speed went from 351 to 6,181 steps/s with 8 processes. Results are identical.

<a id="p17"></a>
- **P17. DreamerV3 had no learning curves.** Upstream keeps only its latest checkpoint. Our
  launcher now saves one every 10k steps (`ckpt_every_steps`), and the harness scores each one.
  A near-duplicate checkpoint at the end is skipped. R7–R9 predate this and have only their
  latest checkpoint scored.

<a id="p18"></a>
- **P18. Evaluation was too noisy at 20 episodes** (intervals like 1–24%). We now use 50 episodes
  per world set.

<a id="p19"></a>
- **P19. Upstream DreamerV3 dropped its world-model metrics.** We added a documented patch that
  measures reward and continuation error at each imagination step.

## Model scope: start broad, then trim
We keep exploring broadly for now. Nothing is cut from the work while there is still time to run
and test things.

**What "trim" means.** Every run and result stays in the repository, to show the work done.
Trimming only decides how much space a result gets in the final report. A trimmed result gets one
or two sentences there instead of a figure or a table.

**Where the compute goes.** The model-free baselines cost minutes to an hour per run on setup A,
so they hardly compete for time. Each DreamerV3 variant costs 1–13 GPU hours, so DreamerV3 runs
are where choices matter most.

**Current proposal for the report (to be revisited when we decide scope):**
| Space in the report | Methods / variants | Why |
|---|---|---|
| Main figure and table | PPO, PPO-LSTM, DQN 3-step, DreamerV3 `size12m` | The strongest member of each family. PPO-LSTM tests memory, which matters because the agent sees only part of the map. |
| Supporting (a small figure or 1–2 sentences each) | DreamerV3 `size1m` (E4), plain DQN, the reward ablation (E5), the train-ratio sweep (E3) | They explain *why*: size matters, multi-step returns matter, the reward matters. |
| Lower priority for new runs | `size1m` with the standard reward, more train ratios | Already answered (P1, E3). Still allowed if someone has a reason. |

**Scope decision, by all members** (no fixed date), after the 500k runs and the first mechanism runs. A result keeps its
space in the main figure if it (a) is the best of its family, or (b) answers a question no other
result answers. Everything else moves to the supporting results, but stays in the repository.

## Plan and work split
### Order of work
When each task runs is up to its owner's availability. The earlier the better, since we are still
developing and each result can change what comes next. The machine times below are estimates to
help with planning, not deadlines.

| Phase | Goal | Problems |
|---|---|---|
| 1 | Fix the validity problems that block the main table | ~~P6~~ (done), P7, P12; P8 experiment complete (setup caveat); ~~P4~~ (done) |
| 2 | Mechanism and new axes | P2 (T35a done, T35b pending), P9. P3, P5, P10, P11 and P22 (T46) experiments complete |
| – | **Scope decision**, by all members (report space only) | P14 |
| 3 | Whatever is still open, plus anything the review adds | – |

### How each person works
- **Ownership:** each person owns a set of problems from start to finish. That covers design, code
  (with their own AI coding tools), a short test on their own machine, the full runs, the
  analysis, and limitations and next steps.
- **Before starting:** write the design in the problem log: hypothesis, runs, and expected result.
- **After each run:** add the result and status to the problem entry, add any new problems as new
  IDs, write a dated entry in the PLAN.md progress log, and suggest the next step.
- **Machines:** any job longer than one night (~8 h) on setup A goes to a GPU setup. Among the GPU
  setups, `size12m` work goes to the fastest one.
- **Own ideas:** everyone is welcome to propose their own. Add the idea as a new problem entry (or
  an alternative under an existing one) and we include it in the plan.

### Work split at a glance
Each person's problems, implementation, runs and analysis.

| Person | Problems owned | Design + implementation | Runs | Analysis and writing |
|---|---|---|---|---|
| **Kevin** (A) | P3, P4, P6, P9 (analysis) | `train_pool` key, tech-tree analysis, `wm_eval` on unseen-world games with per-achievement recall, report skeleton | model-free 500k runs, PPO number-of-worlds runs (~8 h on A) | RQ2 number of worlds, tech-tree depth, RQ3 on unseen worlds |
| **Haozhe** (C) | P1, P7, P8, P12, P9 (data), P22 | commit + test the resume launcher, unseen-world game collector, demo GIFs, RG-SI (DreamerV3 patch 2) | `size12m`: from scratch, sparse × 3, `repval` off, optional `size25m` (~25 h on C) | does resuming matter; how much the reward matters at `size12m`; what the demos show |
| **Cosmo** (B) | P2, P3 (DreamerV3), P5, P10, P11, P21 | `repval` weight ablation, per-seed curves and AUC, training-time matching | T35a, T36, T37, T39b, T40, T43b, T44 and T45 complete | reward paths, generalization, seed variance, compute time and DoorKey |

Machine hours are estimates scaled from measured times.

### Kevin, setup A (MacBook Pro M2 Max)
- **Machine limits:** one job at a time. Model-free runs take minutes to ~1 h. DreamerV3 `size1m`
  takes ~4.6 h per 100k steps, and `size12m` is not practical (~18 h per 100k).
- **Focus:** model-free baselines, analysis that needs no GPU, and shared tooling.

| Task | Problem | Job | Machine time | Can start |
|---|---|---|---|---|
| T33 | P6 | PPO-LSTM, DQN and DQN 3-step to 500k × 3 seeds | ~4 h with eval | done (R17–R19) |
| T38 | P4 | Tech-tree depth analysis from existing episode data | none | done |
| T39 | P3 | Design the number-of-worlds experiment; `train_pool` config key; PPO on 1 / 10 / 50 / 500 worlds × 3 seeds | ~3 h | done (R20–R23) |
| T16 | P9 | `wm_eval` on unseen-world games with per-achievement recall; tested on `size1m` checkpoints | ~1 h | after T15 |
| T22 | – | Report skeleton (`report/REPORT.md`); each owner fills in their own section | none | skeleton done; §4.2 and §5 drafted |

### Haozhe, setup C (fastest GPU)
- **Machine:** `size12m` trains 250k steps in ~2.2 h and PPO 500k in ~3 min.
- **Focus:** everything at `size12m`, the main DreamerV3 model.

| Task | Problem | Job | Machine time (estimate) | Can start |
|---|---|---|---|---|
| T31 | P12 | Commit the resume launcher and the figure and summary scripts, with a resume test | – | first |
| T32 | P7 | `size12m` from scratch to 500k, seed 0; compare with R14 seed 0; confirm R13 seed 2 | 4.41 h training + 20.85 min eval | R24 training/eval/comparison done; seed-2 provenance pending |
| T34 | P8 | `size12m` sparse reward, 500k × 3 seeds | 6.37–6.38 h train + 19.9–23.4 min eval per L4 seed | done: R25 imported, validated and compared; 100%/87% final success |
| T42 | P8 | DQN 3-step, PPO-LSTM and PPO CNN under Sparse, 500k × 3 seeds each | setup C concurrent run records | done (R32–R34), shared results and figures verified |
| T35b | P2 | `size12m` sparse with `repval` off; match the T34 baseline/setup | measure on chosen setup | T34 prerequisite met; not started |
| T15 | P9 | Collect unseen-world games with the final `size12m` policy | ~1 h | done: 100 worlds per seed, 3 seeds, 300 episodes |
| T17 | – | Gameplay MP4s and DreamerV3's imagined vs. real frames | – | done: tools verified on Dreamer and PPO |
| T41 | P1 | Optional: `size25m`, 250k, 1 seed | ~5 h (guess) | after the scope decision |
| T46 | P22 | Design and implement RG-SI; SI and RG-SI at `size1m` and `size12m`, 250k | 1.04–3.99 h per seed (overlapping jobs) + shared eval | done (R39–R42, 3 seeds each at 250k) |
| – | P13 | Move own results to experiment names, English summaries | – | now |

### Cosmo, setup B (RTX 3070, 8 GB)
- **Machine:** `size1m` trains 250k steps in ~0.8 h. `size12m` fits in 8 GB with bf16 and
  completed all twelve 500k runs at ratio 128.
- **Focus:** how the reward reaches DreamerV3's policy (P2), training worlds (P3), compute
  cost (P5, P11), seed variance (P10) and DoorKey (P21).

| Task | Problem | Job | Setup B run time | Status |
|---|---|---|---|---|
| T35a | P2 | Sparse `size1m`, zero direct `repval` weight, 250k × 3 vs R12 | 2 h 31 min train + 1 h 3 min eval | done (R26) |
| T37 | P11, P5 | Four methods and the 3-step DQN variant, 50k each | 33 min train | done |
| T36 | P10 | Per-seed curves and normalized AUC | existing evaluations | done (R1–R30) |
| T40 | P5 | PPO matched to R29 by training time | 8 h 55 min train + 10 min eval | done (R31) |
| T39b | P3 | DreamerV3 on 1 / 10 / 50 / 500 worlds, 500k × 3 each | ~36 h 36 min train + 10 h 58 min eval | done (R27–R30) |
| T43b | P21 | DoorKey random reference, PPO and PPO-LSTM | 19 min 51 s train + 14 min 44 s eval, plus 16 s random | done (R35–R36) |
| T44 | P21, P10 | DoorKey residual PPO | 7 min 25 s train + 6 min 45 s eval | done (R37) |
| T45 | P3 | Paired tree relocation | 46 min 13 s including replay and controls | done (R27, R29) |

The T39b total includes an estimate for training on one world with seed 1. T39b success
rates come from the [shared evaluation records](results/t39b_setup_b_500k/).

## Repository layout
- `rlproj/`: shared code.
  - `envs/`: the Crafter and DoorKey wrappers.
  - `eval/`: the harness and metrics.
  - `adapters/`: one interface over all four methods.
  - `utils/`: config, metadata and CSV schemas.
- `scripts/`: training, evaluation and analysis entry points.
- `configs/`: one YAML file per experiment.
- `plots/`: figures and summary tables.
- `report/`: the final report outline (`REPORT.md`), with an owner per section.
  - `extension/`: the RG-SI study (T46): detailed write-up and brief, each in Chinese and
    English. Their figures are in `figures/extension/` and their tables in `results/analysis/extension/`.
- `results/`: small CSV and JSON outputs (committed).
- `figures/`: plots.
- `runs/`: checkpoints and logs (not committed).
- `tests/`: unit and integration tests.
- `third_party/`: the pinned DreamerV3 submodule; every local change is listed in `PATCHES.md`.

## Setup
### Setup A: macOS arm64, Python 3.11
```bash
brew install python@3.11
git submodule update --init
git -C third_party/dreamerv3 apply ../patches/dreamerv3-report-wm-horizon.patch
/opt/homebrew/bin/python3.11 -m venv .venv-sb3
.venv-sb3/bin/pip install -r requirements-sb3.lock
/opt/homebrew/bin/python3.11 -m venv .venv-dreamer
.venv-dreamer/bin/pip install -r requirements-dreamer.lock
```

### Setups B and C: Linux or WSL2 with an NVIDIA GPU
Use the same pinned DreamerV3 submodule and patch as above. The two GPU setups use different
locks for now; choosing one for new comparisons is part of [P7](#p7).

Setup B (DreamerV3 for R11–R12 and R26–R30, separate SB3 environment for T37 and R31):
```bash
uv venv --python 3.11 .venv-dreamer-cuda
uv pip install --python .venv-dreamer-cuda/bin/python --link-mode copy \
  -r requirements-dreamer.lock "jax[cuda12]==0.4.33"
uv venv --python 3.11 .venv-sb3-cuda
uv pip install --python .venv-sb3-cuda/bin/python -r requirements-baseline-nvidia.lock \
  --extra-index-url https://download.pytorch.org/whl/cu128
```

Setup C (JAX 0.6.2 and torch 2.11 + CUDA 12.8, used for R13–R16):
```bash
uv venv --python 3.11 venv_baseline
uv pip install --python venv_baseline/bin/python -r requirements-baseline-nvidia.lock \
  --extra-index-url https://download.pytorch.org/whl/cu128
uv venv --python 3.11 venv_dreamer
uv pip install --python venv_dreamer/bin/python -r requirements-dreamer-nvidia.lock
```

## DoorKey overnight queue

[Results on setups B and D](#doorkey-results) include the optional `--with-residual` run.

### Run on the GPUs

**Freeze results by 6 p.m. Toronto time on Wednesday, December 16.**

| GPU operator | Run order |
|---|---|
| Cosmo · RTX 3070 | Random reference → PPO → PPO-LSTM → optional PPO residual CNN with `--with-residual` |
| Haozhe · RTX 5070 Ti | DreamerV3 `size12m` → optional `size1m` with `--with-scale` |

Each trained method uses seeds 0–2 at 100k action steps per seed. Run only your block from
the repo root, using your existing Python 3.11 CUDA environment. For DreamerV3, initialize
the pinned submodule if needed. [Setup](#setup)

```bash
# Cosmo · SB3
uv pip install --python venv_baseline/bin/python minigrid==3.2.0
venv_baseline/bin/python scripts/run_doorkey_queue.py --role cosmo

# Haozhe · DreamerV3
uv pip install --python venv_dreamer/bin/python minigrid==3.2.0
venv_dreamer/bin/python scripts/run_doorkey_queue.py --role haozhe
```

Each algorithm runs a smoke test before its formal seeds. Add `--inspect` to preview
the queue or `--smoke` to run the checks alone. Over SSH, start the queue inside tmux.
The queue reserves the last 4 minutes for SB3 evaluation and 12 minutes for Dreamer
evaluation. To change the freeze, use `--until` with a UTC offset.

### DreamerV3 size12m results

Haozhe completed seeds 0–2 on Colab L4. Each seed reached 100k action steps and
completed all 11 shared checkpoint evaluations. At 100k, goal success was **72/72
(100%)** on training layouts and **67/72 (93.1%)** on held-out layouts. Held-out
counts by seed were 23/24, 22/24, and 22/24. [Colab notebook](notebooks/train_doorkey_colab.ipynb) · [Per-seed results](results/doorkey_overnight/dreamerv3_size12m/)

### Recover and share results

- Follow queue events in `runs/doorkey_overnight/queue/<role>/events.jsonl`. Each seed
  has its own logs and checkpoints, with evaluations at 10k-step intervals.
- If a run is interrupted, rerun the same command to score saved checkpoints and continue
  with the next seed. Add `--collect` with the same role and device to only score checkpoints.
- At the freeze, share the CSV and JSON files from `results/doorkey_overnight/` with
  the team. Keep the method and seed folders when combining both machines' outputs.

Generate the held-out success plot and checkpoint table with
`.venv-sb3/bin/python plots/plot_doorkey.py`. Both go under
`runs/doorkey_overnight/report/`. The table lists the seed IDs at each checkpoint so
the report can compare matched steps and identify partial coverage.

### Report focus and follow-up

DoorKey 6×6 uses partial 64×64 RGB, its native reward, and one fixed split of 24 training
and 12 held-out layouts. Evaluate 24 episodes per split at each checkpoint. Report goal
success by training step, with key pickup and door unlock as diagnostics. Keep the
Crafter map-count sweep as supporting material. [DoorKey task](https://minigrid.farama.org/environments/minigrid/DoorKeyEnv/) · [RGB wrapper](https://minigrid.farama.org/api/wrapper/)

The optional PPO encoder ablation adds a parameter-free residual connection around
NatureCNN's final convolution. It runs after the ordinary PPO control and uses the
same parameter count, optimizer, reward, maps, seeds and interaction budget. Compare
it with ordinary PPO at common checkpoints. [SB3 feature extractors](https://stable-baselines3.readthedocs.io/en/master/guide/custom_policy.html)

After the primary Dreamer queue, the optional `size1m` run tests capacity at the same
interaction budget and replay ratio. A later Sparse Crafter experiment would give
table-reward transitions 4× weight in Dreamer's reward prediction loss, with mean-one
normalization. Compare against R12 using matched seeds, model size, maps, hardware and
step budget. Check parity at unit weight, then measure policy success and reward-event
precision and recall on a frozen replay sample. Estimate 1–2 hours for implementation
and smoke testing, plus 1–1½ hours for one treatment seed or 3–4 GPU hours for three
if the existing controls can be reused. [Reward head](third_party/dreamerv3/dreamerv3/agent.py#L173)

## Reproduce
- **E9 and E10.** Rebuild the four-method DoorKey and paired Crafter summary CSVs and figures
  from the shared episodes with `python plots/plot_setup_b_followup.py` in the SB3 environment.
- **E10 only.** Run `python scripts/eval_resource_shift.py --validate` to verify the original
  and relocated frames. To repeat the evaluation in the Dreamer environment, replace
  `--validate` with `--seed 0`, `--seed 1` or `--seed 2`. Pass `--runs PATH` for the parent
  directory of `t39b_setup_b_500k/`. New evaluations go under `runs/shift_recheck/`.
  Compare against the archived T39b weights on the original CUDA setup. The script checks
  weight hashes and compares both evaluation CSVs with the stored records.
- **E11 (T46, RG-SI).** Apply both DreamerV3 patches ([PATCHES.md](third_party/PATCHES.md)),
  then train and evaluate each config with the shared pipeline. Figures and tables are rebuilt
  from the committed results; the mechanism probes need local checkpoints under `runs/`.

```bash
git -C third_party/dreamerv3 apply ../patches/dreamerv3-report-wm-horizon.patch \
  ../patches/dreamerv3-sil-actor-branch-agent.patch ../patches/dreamerv3-sil-actor-branch-configs.patch
for C in ext_sil_v2_size1m_250k ext_sil_v1_size1m_250k ext_sil_v2_size12m_250k ext_sil_v1_size12m_250k; do
  .venv-dreamer-cuda/bin/python scripts/run_dreamer_experiment.py --config configs/$C.yaml --seed 0
done   # all four configs use seeds 0-2; R41 seeds 1-2 ran ext_sil_v2_size12m_150k, then
       # scripts/run_ext_queue.py extended them to 250k (plan entry with "extend_from")
.venv-sb3/bin/python plots/ext_final_figures.py      # figures/extension/final, results/analysis/extension
.venv-sb3/bin/python plots/ext_brief_figures.py      # figures/extension/brief
.venv-sb3/bin/python plots/ext_architecture.py       # method diagrams (fig2a, fig2b)
```

```bash
# Tests
.venv-sb3/bin/python -m unittest discover -s tests -t .
# Random baseline and device benchmark
.venv-sb3/bin/python scripts/random_baseline.py --config configs/stage0_random.yaml
.venv-sb3/bin/python scripts/bench_device.py --config configs/stage0_bench_device.yaml
# Model-free methods: train, then evaluate every checkpoint
# (also ppo_lstm_250k, dqn_250k, dqn_nstep3_250k, ablation_sparse_ppo_cnn_250k, ppo_cnn_1m, ppo_cnn_cuda_500k,
#  ppo_lstm_500k, dqn_500k, dqn_nstep3_500k, worlds_ppo_cnn_pool{1,10,50,500}_500k)
for s in 0 1 2; do .venv-sb3/bin/python scripts/train_sb3.py --config configs/ppo_cnn_250k.yaml --seed $s; done
# DreamerV3: train, convert logs, world-model error, harness eval
C=configs/dreamer_size1m_r32_100k.yaml
.venv-dreamer/bin/python scripts/train_dreamer.py --config $C --seed 0
.venv-sb3/bin/python scripts/dreamer_results.py --config $C --seed 0
.venv-dreamer/bin/python scripts/wm_eval.py --config $C --seed 0
.venv-dreamer/bin/python scripts/eval_dreamer.py --config $C --seed 0
# Tables and figures
.venv-sb3/bin/python plots/summarize_results.py --exp main
.venv-sb3/bin/python plots/plot_learning_curves.py --exp main
.venv-sb3/bin/python plots/plot_generalization.py --exp main
.venv-sb3/bin/python plots/plot_wm_error.py --exp main
.venv-sb3/bin/python plots/plot_ablation.py --method ppo_cnn
.venv-sb3/bin/python plots/summarize_results.py --exp main_500k   # also --exp worlds_500k
.venv-sb3/bin/python plots/tech_tree.py                           # tech-tree depth (P4)
.venv-sb3/bin/python plots/plot_worlds.py                         # number of worlds (P3)
# Rebuild T35a, T36, T37, T39b and T40 from the shared results (no GPU or weights needed)
.venv-sb3/bin/python plots/seed_curves_auc.py
.venv-sb3/bin/python plots/summarize_setup_b.py
# Rebuild the T34/T42 comparison CSV and five figures from saved evaluations
.venv-sb3/bin/python plots/compare_sparse_500k.py
# Held-out trajectories, using the CUDA venv for the source model (one seed per invocation)
.venv-dreamer-cuda/bin/python scripts/collect_heldout.py \
  --config configs/collect_heldout_dreamer_size12m_500k.yaml --seed 0
```

On a GPU setup, use that setup's venv and a CUDA config, for example:
```bash
C=configs/ablation_sparse_dreamer_size1m_r128_cuda_250k.yaml
for s in 0 1 2; do
  .venv-dreamer-cuda/bin/python scripts/train_dreamer.py --config "$C" --seed "$s"
  .venv-dreamer-cuda/bin/python scripts/eval_dreamer.py --config "$C" --seed "$s"
done
```
For setup B, use a separate checkout for retraining to keep the published run records intact.
Use the loop above with each R26–R30 config. For T37, use the five `configs/t37_*.yaml` files
with seed 0. Run `train_dreamer.py` for `size12m` and `train_sb3.py --no-eval` for the others.
For R31, `train_sb3.py` reads each seed's training budget from the corresponding R29
`train_process.json`. The large `total_steps` value is a safety ceiling. To time training
and evaluation separately, run the two commands below for each seed.

```bash
C=configs/t40_ppo_walltime.yaml
for s in 0 1 2; do
  .venv-sb3-cuda/bin/python scripts/train_sb3.py --config "$C" --seed "$s" --no-eval
  .venv-sb3-cuda/bin/python scripts/eval.py --config "$C" --seed "$s"
done
```

R14 (`dreamer_size12m_r128_cuda_500k_resume`) cannot be reproduced from the repo yet ([P12](#p12)).

## T34 training: local or Colab

T34 uses `configs/ablation_sparse_dreamer_size12m_r128_cuda_500k.yaml`: three fresh seeds,
500k real environment steps each, size12m, train_ratio 128, batch 16 x 64, float32, 50 training
worlds. Sparse gives +1 only at the first table placement and ends that episode. Standard
rewards and this target-only setting have different return scales; compare table success
against environment steps. Record cloud hardware, but do not use cloud times as matched
compute-cost results. T32 is a separate standard-reward validity check.

The launcher reuses `train_dreamer.py`, `dreamer_results.py` and `eval_dreamer.py`; it does not
implement a new training algorithm. With the existing Python 3.11 NVIDIA environment:

```bash
# Inspect only; no writes or training.
venv_dreamer/bin/python scripts/run_dreamer_experiment.py \
  --config configs/ablation_sparse_dreamer_size12m_r128_cuda_500k.yaml --seed 0 --dry-run
# Independent installation/checkpoint/harness smoke; run on the selected GPU first.
venv_dreamer/bin/python scripts/run_dreamer_experiment.py \
  --config configs/smoke_sparse_dreamer_size12m_r128_cuda_2k.yaml --seed 0
# Formal train -> log conversion -> shared evaluation. Repeat separately for seeds 1 and 2.
venv_dreamer/bin/python scripts/run_dreamer_experiment.py \
  --config configs/ablation_sparse_dreamer_size12m_r128_cuda_500k.yaml --seed 0
```

Existing run/results directories are refused before training, preventing upstream's implicit
checkpoint restoration. If training completed but evaluation failed, rerun with `--phase evaluate`.
The launcher checks the full 0..500k checkpoint grid and records training/evaluation status
separately in `execution.json`, together with GPU, dependency, source and config provenance.
The normal `meta.json` and shared evaluation schemas remain unchanged.

For Colab, prepare a source snapshot without committing or pushing:

```bash
python scripts/package_colab.py
```

Open `runs/colab_t34/train_t34_colab.ipynb` using Colab's **Upload notebook**, select a GPU,
and follow its cells to upload `runs/colab_t34/t34_colab_source.zip`. The source notebook is
[`notebooks/train_t34_colab.ipynb`](notebooks/train_t34_colab.ipynb). The archive includes the
pinned upstream working-tree source with the already-applied report patch; do not apply it twice.
It includes current uncommitted project code, a file-hash manifest and the small Random reference
used by the existing summarizer. It excludes Git history, model weights, raw runs, virtual
environments and private experiment folders. No cloud access or upload happens when packaging.

The notebook is an unattended entry: select a GPU, choose **Run all**, authorize Drive and
select the new source zip at startup. It remembers the source zip in Drive and automatically
installs the isolated Python 3.11 NVIDIA environment, performs the separate 2k smoke check,
trains/evaluates/saves seeds 0, 1 and 2 in order, then summarizes. No RUN toggles or seed edits
are required. After full success it calls Colab's `runtime.unassign()` to release the runtime.
This follows the [official runtime API](https://github.com/googlecolab/colabtools/blob/main/google/colab/runtime.py).

The first code cell is a standalone hardware check (GPU model/total and free VRAM, CPU and
system RAM); it does not mount Drive, install packages or start an experiment. The remaining
cells separate Drive authorization, source upload/verification, environment installation and
the unchanged automatic queue. Each stage reports start/completion/failure and a live heartbeat.
During training, the status panel shows the current seed, latest logged global training step,
percentage, observed environment steps/s, elapsed time and current-seed training ETA. The
read-only `scripts/colab_status.py` observer uses actual `metrics.jsonl` step increments, not
`fps/policy` (which includes evaluation actions), and never interpolates steps or changes log
frequency. ETA is unavailable until step updates suffice, is suppressed for stale logs and
excludes later shared evaluation/backups; it is not a compute-unit sufficiency check.
Full subprocess stdout/stderr and stage events are kept under Drive
`world_model_t34/colab_logs/<session>/`; the panel shows only a bounded recent-output preview.
Use the freshly packaged notebook/ZIP pair; older source ZIPs are prompted for replacement.

The same automatic queue can be started in the local Dreamer environment:

```bash
venv_dreamer/bin/python scripts/run_t34.py --backup-dir /path/to/private/t34-backups
```

`configs/t34_pipeline.yaml` describes the queue; scientific hyperparameters remain in the
formal/smoke experiment configs. The queue uses the existing single-seed launcher. Complete
step-agent checkpoints are copied every five minutes; a full stopped-run archive is saved
after training and again after evaluation. Validated small result copies and `complete.json`
markers are published only after completion. Progress/errors are in `progress.json` in the
backup folder. Evaluation gets one automatic retry; a failed smoke stops the formal queue.

After runtime termination, reconnect and Run all again. Completed seed results are verified
and restored without retraining or downloading model archives. Completed training with pending
evaluation is restored and evaluated. An incomplete training attempt is preserved under
`incomplete_attempts/` in the backup folder and `runs/t34_incomplete/` locally, then restarted
fresh. The queue never treats an agent-only backup as a replay-consistent training restore.
Configuration/model-source mismatches and corrupted completed backups stop the queue rather
than silently mixing results. Run only one queue against a backup folder at a time.

The queue cannot reconnect a terminated Colab VM or bypass runtime limits. An AI Pro account
does not guarantee uninterrupted execution after closing the browser. Colab can terminate
runtimes and Drive has I/O limits; see the
[official FAQ](https://research.google.com/colaboratory/faq.html).
Python environment setup follows [uv's environment documentation](https://docs.astral.sh/uv/pip/environments/).
For the completed R25 run, Colab installation, the allocated L4 GPU and the 2k smoke stage
were verified. All three formal seeds finished training and shared evaluation; the final
models/results package was verified in Drive and downloaded locally with a matching SHA-256.
See [T34 results and source checks](results/ablation_sparse_size12m_cuda_500k/reward_comparison.md).

After all three seeds complete, the queue runs
`plots/summarize_results.py --exp ablation_sparse_size12m_cuda_500k` and saves both summary
files to the backup folder. Small per-seed results are also available there separately.
The imported result package contains final agent files and result tables. It does not include
replay or intermediate models; those files are unnecessary for regenerating comparison figures.
Final remains the last two shared-harness checkpoints pooled across all three seeds. Keep
checkpoints/replay/raw logs under ignored `runs/` or private cloud storage.
The summarizer's historical `gate_a_return` compares against the Standard-reward Random
reference and is not a valid T34 reward-setting comparison; use the success curves and rates.

## Demo videos

T17 uses existing checkpoints and saved games; no additional training is needed. Videos are
selected illustrations, not estimates of performance. Source configs and the original sampling
policy are retained. The two gameplay methods use the same maps, but choose their own actions.

- `scripts/collect_heldout.py` now accepts Dreamer and SB3 training configs. It reuses the same
  recording wrapper, shared harness and schema version 1 described in P9. The PPO demo config
  collects only 8 fixed held-out worlds with 8 slots (seed 0); it does not replace the formal
  100-world Dreamer dataset or the main last-two-checkpoint evaluation. PPO-LSTM and DQN loading
  use the existing SB3 adapter; their checkpoints are needed separately to record their videos.
- `scripts/make_demo.py` exports complete `.npz` episodes without loading a policy. It reads
  model/world information from the collection metadata and annotates actions, rewards,
  achievements and the ending reason. It retains the initial and final observations.
- `scripts/imagine_demo.py` loads the Dreamer checkpoint that produced a recording and reuses
  the pinned upstream `Agent.report` open-loop video (`third_party/dreamerv3/dreamerv3/agent.py`,
  lines 281–315). Each clip initializes a fresh model state: 16 recorded pictures provide context,
  then 16 future pictures are predicted using the **recorded actions**. The first half is labeled
  observed reconstruction; only the second half is future prediction. This is action-conditioned
  prediction, not a rollout with newly sampled imagined actions. Each window must fit within one
  episode. Inference uses batch size 1, replay context 0 and report length 32; it does not load
  replay or update/save model weights. These diagnostic overrides do not change the network.
  The configured verification changes future real pictures and checks that model outputs stay
  identical with a fixed report RNG seed. It also checks every displayed real frame against the
  source recording. No new third-party patch is needed, and this tool does not implement T16's
  per-achievement error analysis.

Install the optional video dependencies **separately in each exporting environment**. A system
`ffmpeg` is used if available; otherwise `imageio-ffmpeg` supplies its binary. On this Linux
setup the local environments are `venv_baseline` and `venv_dreamer`; substitute the matching
environment paths on other machines:

```bash
uv pip install --python venv_baseline/bin/python -r requirements-demo.txt
uv pip install --python venv_dreamer/bin/python -r requirements-demo.txt
venv_baseline/bin/python scripts/collect_heldout.py \
  --config configs/collect_heldout_ppo_500k.yaml --seed 0
venv_baseline/bin/python scripts/make_demo.py --config configs/demo_gameplay.yaml
venv_dreamer/bin/python scripts/imagine_demo.py --config configs/demo_imagination.yaml
```

For environments with pip, `python -m pip install -r requirements-demo.txt` is also sufficient.
The gameplay config also requires the existing seed-0 Dreamer collection from P9. Video choices,
playback speed and enlargement are in the demo YAML files; `start_frame` is a zero-based index
in the recorded pictures. The example prediction window starting at frame 74 includes the table
placement at frame 98 in its predicted half. At 4 pictures/s each 32-frame comparison lasts 8 s;
this slower playback is for inspection, not a timing measurement.

Outputs default to `runs/demos/{gameplay_500k,imagination_500k}/`, with `meta.json` and a
`manifest.json` recording input/output SHA-256, frame counts, sizes and decode verification.
Each MP4 is fully decoded and its frame count checked before it is published. Existing output
directories are refused; use `--output-dir` with a fresh directory for another export. Small
copies of the verified manifests and the PPO audit are in [results/demos](results/demos/README.md).
The full records, checkpoints and MP4s are local; no shared download location is configured yet.
Branch and artifact sharing are deferred until the team decides how to distribute them.

## Acknowledgements
AI coding assistants were used to help with parts of the implementation.

## References
- Hafner, *Benchmarking the Spectrum of Agent Capabilities* (Crafter), arXiv:2109.06780.
- Mnih et al., *Human-level control through deep reinforcement learning* (DQN), Nature 2015.
- Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv:1707.06347.
- Hafner et al., *Mastering Diverse Domains through World Models* (DreamerV3), arXiv:2301.04104.
- Raffin et al., *Stable-Baselines3*, JMLR 2021.
