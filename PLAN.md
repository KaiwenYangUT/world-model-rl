# PLAN — DQN / PPO / PPO-LSTM / DreamerV3 on Crafter (Apple Silicon and CUDA)

> **Source of truth for the project.** Anyone who finishes a work session must:
> (1) update task statuses in §Task list, (2) update **Current status**, (3) add a dated entry to §Progress log.
> Statuses: `todo` · `in progress` · `done` · `blocked`.

## Current status
- **Date:** 2026-12-17
- **Stage:** Stage 4. Preliminary results exist for RQ1–RQ3. DreamerV3 `size12m` (ratio 128, standard reward) matches PPO at 500k: **93.3% / 77.0%** vs **88.0% / 75.0%** place-table success (train / held-out, intervals overlap). `size1m` stays near random at 500k (1.7% / 3.0%).
- **Where the plan lives:** README [Problem log](README.md#problem-log) (P1–P22, each with observed → hypothesis → tried → status → alternative → new problems), [Experiment map](README.md#experiment-map) (E1–E11), [Model scope](README.md#model-scope-start-broad-then-trim) and [Plan and work split](README.md#plan-and-work-split). Every task below names its problem ID.
- **How we work:** each person owns a set of problems end to end on their own machine (design, code, test, run, analysis, problem-log update). Everyone is welcome to add their own ideas as new problem entries. Jobs over one night on the M2 Max go to a GPU; `size12m` work goes to the fastest GPU (setup C). Each comparison stays on one setup.
- **Focus:** design and analysis over raw compute (setup A is far slower than the GPU setups). No internal deadlines.
- **Running (setup A):** nothing. T33 (R17–R19) and T39 PPO (R20–R23) are done; the recovery helper found no crashed runs.
- **Latest completed runs (setups C/D):** T32 seed 0 (R24) and all three T34 seeds (R25, Colab L4/setup D) completed training and shared evaluation. Imported result checksums, original summaries and all 15,300 Sparse evaluation games passed consistency checks. Final Sparse success is 100% train / 87% held-out. Models, archives and raw logs stay under ignored runs/.
- **Setup B:** T35a, T36, T37, T39b and T40 complete. No jobs running. The DreamerV3 gap fell from +64.0 to +3.7 points across 1–500 training worlds. In the equal-time comparison, unseen success was 94.7% for PPO and 75.3% for DreamerV3. [Results](results/analysis/setup_b/) · [Seed analysis](results/analysis/seed_auc/README.md).
- **Setup B follow-up (Stage 4).** T43b, T44 and T45 complete. [DoorKey](README.md#doorkey-results) adds the random reference and three model-free methods. [Tree relocation](README.md#resource-shift) reuses R27 and R29. No new training is needed for the paired analysis.
- **Latest completed runs (setup C).** T42 completed DQN 3-step, PPO-LSTM and PPO CNN under Sparse reward, 500k × 3 seeds per method (R32–R34). All 45,900 new evaluation games passed the map and success-count checks. Dreamer sustains 50% held-out success from 40k versus 80k for PPO CNN. Over 490k–500k, PPO CNN reaches 94.7% versus 87.0% for Dreamer. Results and regeneration commands are recorded in the report draft and README. [Sparse analysis](results/ablation_sparse_sb3_cuda_500k/sparse_research_summary.md)
- **Next actions.** Use T34/T42 in report §4.4 and §5 and the T34 replay diagnostics in §6.1. T35b needs a matched baseline/setup. Resolve R13 seed-2 provenance and complete T31. Kevin implements the T16 trajectory reader, then model owners run prediction-error analysis locally. Use setup B results in §4.5, §4.6 and §6.2.
- **DoorKey DreamerV3 (T43).** Haozhe completed three `size12m` seeds on Colab L4, each with all 11 shared evaluations. At 100k action steps, goal success was 100% on training layouts and 93.1% on held-out layouts. [Results](results/doorkey_overnight/dreamerv3_size12m/)
- **DoorKey comparison (E9).** R35–R38 cover the same 11 action-step checkpoints and three seeds per method. This comparison spans setups B and D and addresses success at equal interaction budgets only. Use the [four-method figure](report/doorkey-figures/05-method-comparison.pdf) and [checkpoint counts](results/analysis/doorkey_checkpoints.csv) to discuss progress after key pickup alongside [Kevin's findings](report/doorkey-findings.md).
- **RG-SI extension (T46, E11).** Haozhe designed and implemented reliability-gated self-imitation (RG-SI): an extra actor loss on real replay sequences, weighted by how well the reward head already predicts real reward events. It ran on setup C at 250k, standard reward, 3 seeds per method (R39–R42, compared with R13 and R15). `size12m` early held-out success (20k–100k) rose from 9.3% to 24.0%, level with PPO, and late success did not suffer (240k–250k: 64.0% vs 58.0%). `size1m` final success rose from 1.7% to 28.7%. On all 22 achievements, `size12m`'s Crafter score at 240k–250k rose from 3.67 to 6.22 (PPO 4.99). Fixed-weight SI matches RG-SI early but ends lower at `size12m` in 2 of 3 seeds. DreamerV3 needs fewer steps than PPO only when its reward head already predicts the target reward. Mechanism evidence is single runs. [Results](README.md#rgsi-results) · [Problem P22](README.md#p22) · [Write-up](report/rgsi/extension_research_doc_en.md)
- **Scope (P14):** no fixed review date. We keep exploring and decide together which results get report space once the 500k and mechanism runs are in. Trimming only decides report space: every result stays in the repo, and trimmed ones get 1–2 sentences in the report. Current proposal for the main figure: PPO, PPO-LSTM, DQN 3-step, DreamerV3 `size12m`.
- **Blockers:** T16's trajectory reader is not implemented in the repo yet. T15 collection and T17 demo tools are complete locally; artifact sharing is pending. Historical P12 remains as recorded in the README. The cause of the R30 seed-1 dip remains open.
  No blocker remains for the four-method DoorKey comparison or T45.
- **Course deadlines:**
  - Presentation: 2nd week of December.
  - Final code and report: Dec 13–18.

---

## Preliminary results (2026-11-04, overnight; all provisional)
Setting: Crafter, target `place_table`, standard reward unless stated, 250k env steps (DreamerV3 100k).
- **Eval:** shared harness, 50 episodes per split per checkpoint, every 10k steps, fixed worlds and eval RNG.
- **"Final":** the last 2 checkpoints × all seeds, pooled; 95% Wilson CI.
- **Random policy:** 2.0% train / 4.5% held-out (n=200 each).
- **Sources:** `results/main/summary.md` and `figures/main_*.png`.

| Method | Seeds | Final success, train worlds | Final success, held-out worlds | Gap (pp) | Return (train) | §6 gate |
|---|---|---|---|---|---|---|
| PPO (CnnPolicy) | 3 | **62.0%** [56.4, 67.3] | **52.0%** [46.4, 57.6] | +10.0 | 4.42 | pass |
| PPO-LSTM | 3 | 45.0% [39.5, 50.7] | 40.3% [34.9, 46.0] | +4.7 | 3.75 | pass |
| DQN | 3 | 16.3% [12.6, 20.9] | 17.7% [13.8, 22.4] | −1.3 | 2.42 | pass (barely; seed-dependent) |
| DQN 3-step (try 2) | 3 | 47.0% [41.4, 52.7] | 37.0% [31.7, 42.6] | +10.0 | 3.88 | pass |
| DreamerV3 size1m, ratio 32, 100k | 3 | 4.7% [2.3, 9.3] (harness, latest ckpts ≈ 96k / 70k / 79k, n=150) | 2.7% [1.0, 6.7] | +2.0 | 1.37 | "completing": pass; learning: no |
| DreamerV3 size1m, **ratio 64**, 100k | 1 | 2.0% (harness, latest ckpt ≈ 85k, n=50) | 6.0% | – | 0.56 | "completing": pass; learning: no |
| DreamerV3 size1m, **ratio 128**, 100k | 1 | 0.0% [0.0, 7.1] (harness, latest ckpt ≈ 97k, n=50) | 0.0% [0.0, 7.1] | – | 1.84 | "completing": pass; learning: yes, but not the target |
| PPO, **sparse reward** (ablation) | 3 | **96.0%** [93.1, 97.7] | 82.3% [77.6, 86.2] | +13.7 | – | – |
| DreamerV3 size1m ratio 128, **sparse reward** (ablation), 100k | 3 | 17.7% [13.8, 22.4] (harness, step ckpts 90k + 100k, n=300) | 17.0% [13.2, 21.7] | +0.7 | – | learning: yes, from ~80–90k (3 of 3 seeds) |

- **RQ1 (learning efficiency):**
  - PPO learns fastest and best: `place_table` goes 4% → 62% in 250k. The Crafter paper reports 66% for PPO at 1M.
  - PPO-LSTM is slower and lower (45%).
  - DQN is slow and seed-dependent: one seed stays at random level, one reaches ~50% after 150k.
  - 3-step returns plus longer exploration (DQN try 2) raise DQN to 47% (3 seeds), close to PPO-LSTM.
  - DreamerV3 at size1m does not learn a policy in 100k steps at train ratio 32 (3 seeds) or 64 (1 seed). At ratio 128 (1 seed) it learns the easy achievements but not `place_table` (below).
- **RQ2 (generalization):**
  - Held-out success is lower than train for PPO (+10 pp gap, CIs barely overlap), DQN 3-step (+10, CIs barely overlap), PPO-LSTM (+4.7), and sparse-reward PPO (+13.7, CIs disjoint).
  - The gap opens after ~100k steps (`figures/main_learning_curves_train_heldout.png`).
  - DQN shows no gap at its low success level.
- **RQ3 (world-model reliability, preliminary):**
  - DreamerV3's world model clearly learns: image loss 1566 → 117, reward loss 5.5 → 0.26, continuation loss 0.72 → 0.05.
  - Measured on the ~96k checkpoint over replay buffers (`figures/main_wm_error.png`), overall reward MAE is small (~0.03) and flat over k = 0..16.
  - **But the reward head never predicts an achievement unlock** (|r̂| > 0.5): recall is 0 at every horizon, including the posterior, although 1.5% of replay steps are unlocks. Replicated on seed 1, whose in-training `report/wm/` logs show unlock recall 0 at 13k, 52k, and 92k steps while posterior reward MAE falls 0.13 → 0.04.
  - Reward MAE on reward steps is ~0.4–0.6, and terminal recall is 0.
  - Likely link to RQ1: the actor learns only from imagined rewards, which never contain the +1 unlocks.
- **DreamerV3 at train ratio 64** (1 seed, 2.35 h):
  - Slightly better world model: reward loss 0.20 vs 0.26; the posterior now catches 5% of unlocks (precision 0.85).
  - Open-loop unlock recall is still 0.
  - The policy is still at random level (2% / 6%).
  - So doubling the ratio is not enough at 100k steps. Candidates: a larger model (size12m+), ratio ≥ 128, a longer budget, or the sparse reward (see the PPO ablation).
- **DreamerV3 at train ratio 128** (1 seed, `configs/dreamer_size1m_r128_100k.yaml`, 4.61 h wall, the only job on the machine; load avg 2 at start):
  - **World model now predicts unlocks.** Unlock recall at the posterior is 0.30 (precision 0.85) on the training replay and 0.30 (precision 0.98) on the eval replay, vs 0.05 at ratio 64 and 0 at ratio 32. Open-loop recall stays at 0.1–0.6 over k = 1..16 instead of 0 (`figures/main_wm_error_dreamerv3_r128.png`). Final losses: reward 0.18 (r64 0.20), image 86 (r64 107).
  - **The policy learns, but not the target.** Harness eval of the ≈ 97k checkpoint (n=50 per split) vs the random policy (n=400): collect_sapling 97% vs 51%, collect_wood 41% vs 21%, collect_drink 23% vs 8%, eat_cow 8% vs 1%, defeat_zombie 7% vs 0%; return 1.84 vs 1.32. But `place_table` is 0/100, and in training episodes its rate falls from 7.6% (first 20k steps) to 0/111 (last 20k).
  - Reading (guess): with the standard reward, the cheapest +1s (sapling, wood, drink) dominate what the actor sees in imagination, and nothing pushes it to keep wood and place a table. This is the case for the sparse-reward DreamerV3 ablation, which PPO says is worth +34 pp.
  - Compute: policy fps 6.0 vs 11.9 at ratio 64 (train fps ≈ 770 replayed steps/s in both), so wall-clock scales about linearly with the ratio.
- **DreamerV3 ratio 128 with the sparse reward** (3 seeds, `configs/ablation_sparse_dreamer_size1m_r128_100k.yaml`, `results/ablation_sparse/dreamerv3_r128/`; first run with harness-scored step checkpoints, `figures/ablation_sparse_dreamerv3_r128.png`):
  - **3 seeds (2026-11-10):** "final" (90k + 100k, n=300) **17.7% [13.8, 22.4] train / 17.0% [13.2, 21.7] held-out**; at 100k alone 24.7% [18.5, 32.1] / 22.7% [16.7, 30.0] (n=150). Per seed at 90k → 100k (train / held-out): seed 0 8/4 → 20/26, seed 1 20/18 → 24/18, seed 2 4/12 → 30/24. All three are at 2–14% from 0 to 80k. PPO with the same reward at 100k: 49.3% / 39.3% (n=150). Reward-head unlock recall at the posterior on training replay: 0 (seed 0), 1 of 15 (seed 1), no reward events in the sampled batches (seed 2); 0 on the eval replay for all three. Training episodes with a table, 0–90k vs 90k–100k: seed 0 3% → 22%, seed 1 6% → 30%, seed 2 3% → 7% (seed 2's jump shows in the harness at 100k but barely in its training episodes).
  - **Seed 0 detail — it learns the target, late.** Harness place_table (n=50 per split): 0–10% on every checkpoint from 0 to 90k (random 2% / 4.5%), then 20% [11, 33] train / 26% [16, 40] held-out at 100k. "Final" (90k + 100k) = 14.0% / 15.0%. Training episodes agree: 0–10% per 10k-step bin until 90k, then 22% (14/63) in 90k–100k. PPO with the same reward at 100k: 49% / 39% (3 seeds).
  - **The reward head still misses the table reward.** Unlock recall 0 at every horizon, posterior included (reward MAE on reward steps 0.998, i.e. it predicts ~0), on both replay buffers (`figures/ablation_sparse_wm_error_dreamerv3_r128.png`).
  - **Likely path of the signal (guess, from the code):** the critic is also trained on real replay rewards (`repval` loss, `third_party/dreamerv3/dreamerv3/agent.py:219-226`, weight 0.3 in `configs.yaml`), and imagined returns bootstrap from the critic. The repval loss climbs from 0.17 (50k) to 0.90 (end) as table rewards enter replay. To test: ablate `repval_loss`, or inspect critic values before table placements.
  - A near-duplicate final checkpoint (step 100,008, saved 8 steps after step 100,000: the driver runs 10 steps per call) was removed from the results before computing "final"; scored, it gave 28% / 20%, so including it would have raised "final" to ~24% / 23%. The launcher now skips such a save.
  - Wall-clock seed 0: 17,121 s (4.76 h), **not reportable**: a power outage put the laptop on battery for part of the run (20k → 30k took 37 min vs 28). Peak memory 10.8 GB.
  - Wall-clock seeds 1 and 2 (only job, on AC throughout per `pmset -g log`): 16,751 s (4.65 h) and 16,685 s (4.63 h); peak memory 11.4 GB and 13.3 GB (`/usr/bin/time -l` max RSS).
- **Sanity check against the literature: PPO at 1M steps** (1 seed, `configs/ppo_cnn_1m.yaml`, `results/budget1m/`; 18 min training).
  - Harness eval of the final checkpoints: place_table 94% train / 87% held-out, collect_wood 100%, make_wood_pickaxe 74–78%.
  - Paper-style metric (success over all 5,151 training episodes in the budget, as the Crafter paper reports it): collect_wood 86.4% / place_table 72.9% / make_wood_pickaxe 40.1%, vs the paper's PPO at 1M of 83.0 / 66.1 / 21.1%.
  - So our PPO pipeline is on par or slightly better.
  - Possible reasons (guess): SB3 Atari hyperparameters; our 50-world training pool vs fresh worlds every episode in the paper.
  - At 1M steps the generalization gap persists (+7 pp on place_table).
- **Reward ablation:** with the target-only sparse reward PPO reaches 96% train / 82% held-out, against 62% / 52% with the standard reward. Optimizing exactly the measured target helps a lot, but the generalization gap grows.
- **Caveats:**
  - DreamerV3's final numbers now come from the shared harness on its final checkpoint (T12, `scripts/eval_dreamer.py`; upstream keeps only the latest checkpoint). Its learning curve is still the in-loop eval (randomly sampled worlds, ~10 episodes per split per round).
  - RQ3 uses replay buffers (eval buffer mixes train and held-out worlds), not T15 trajectories.
  - DQN and the ablation follow rl-zoo Atari settings scaled to 250k, with no tuning.
  - Single machine, provisional timings.

---

## 0. Context
Three-person grad RL course project (~4–5 weeks).
- **Proposal:** compare DQN, PPO, PPO-LSTM, and DreamerV3 on a sparse-reward, partially observable visual task under a matched env-step budget.
- **RQ1 (learning efficiency):** success rate and mean return vs. env steps.
- **RQ2 (generalization):** performance drop on unseen map seeds.
- **RQ3 (world-model reliability):** DreamerV3 reward and continuation prediction error vs. open-loop horizon.
- **TA feedback:** watch compute and implementation cost; start with the simplest well-supported setup and get initial results early.

**Decisions (2026-11-04):**
- **Primary machine: MacBook Pro M2 Max, 32 GB.**
  - Secondary: iMac M1, 8 GB, for extra seeds of cheap methods.
  - Teammates' laptops: extra capacity for model-free seeds, plotting, and analysis.
  - No CUDA GPU is assumed.
- **Environment:** Crafter. **Algorithms:** SB3 / sb3-contrib (PPO, RecurrentPPO, DQN) and the official DreamerV3 (JAX, CPU).
- **Rewards:** main experiments use the **standard Crafter reward**. The ablation uses the **target-only sparse reward**.
- **Compute-cost numbers** in the report come **only from the M2 Max**, with timing benchmarks run alone. Runs on other machines are fine for learning curves. Every run logs its hardware.
- A teammate's earlier Craftium plan was unverified. Craftium was checked and rejected (see §2).

---

## 1. Machine check
### iMac M1 (secondary), measured 2026-11-04
| Item | Value | Note |
|---|---|---|
| Model | iMac21,1, Apple M1 | |
| CPU | 8 cores (4 performance + 4 efficiency) | |
| GPU | 8-core, Metal 4 | MPS available |
| RAM | **8 GB** | run one heavy job at a time |
| Disk free | 23 GB (89% used) | prune checkpoints |
| macOS | 26.1 (25B78) | |
| Python | Homebrew 3.14.3 (default), **3.11** at `/opt/homebrew/bin/python3.11`, system 3.9.6 | use **3.11** |
| PyTorch | 2.8.0 only in system py3.9 (MPS True) | py3.9 is too old for SB3; install fresh in the 3.11 venv |
| Tools | cmake, git; **no** ffmpeg, uv, or conda | GIF via imageio is enough for demos |

### MacBook Pro M2 Max (primary), measured 2026-11-04 (T00)
| Item | Value | Note |
|---|---|---|
| Model | MacBook Pro, Mac14,5, Apple M2 Max | arm64 |
| CPU | 12 cores (8 performance + 4 efficiency) | `sysctl hw.perflevel0/1.physicalcpu` |
| GPU | **30-core**, Metal 4 | `system_profiler SPDisplaysDataType` |
| RAM | **32 GB** (34359738368 B) | at check time: 5.6 GB of 7 GB swap in use, 72% memory free |
| Disk free | 533 GB (41% used) | plenty for checkpoints |
| macOS | 26.6.2 (25G83) | |
| Python | **3.11.18** at `/opt/homebrew/bin/python3.11` (`brew install python@3.11`, installed 2026-11-04; arm64, OpenSSL 3.6.3). Also present: `python3` on PATH = Anaconda 3.13.5 (`/opt/anaconda3`); Homebrew 3.14.6; python.org 3.12.2 (`/usr/local/bin/python3`); conda env `usc` 3.12.14; system 3.9.6 | use **3.11**. Always create venvs with the explicit path `/opt/homebrew/bin/python3.11`; Anaconda shadows `python3` |
| PyTorch | **2.15.0 in `.venv-sb3` (MPS True)** (T01). Outside the project: 2.9.1 in Anaconda base, 2.8.0 in system py3.9 | |
| JAX | **0.4.33 CPU in `.venv-dreamer`** (T02), device `TFRT_CPU_0` | |
| Tools | git (`/usr/bin/git`), Homebrew 6.0.15, conda 25.5.1, Xcode CLT (Apple clang 14.0.3); **no** cmake, ffmpeg, or uv | brew has `libomp`, `openblas`, `ollama` (not running) |
| Background load | load avg ≈ 2.3–2.5 at check time; WindowServer ≈ 44% CPU | close apps before timing benchmarks |

Commands used:
```bash
sw_vers; sysctl -n machdep.cpu.brand_string hw.ncpu hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu hw.memsize; df -h ~ | tail -1
ls /opt/homebrew/bin | grep -E '^python3\.[0-9]+$'; which git cmake ffmpeg uv
system_profiler SPHardwareDataType SPDisplaysDataType; uptime; sysctl -n vm.swapusage
python3.11 -c "import torch;print(torch.__version__, torch.backends.mps.is_available())"   # after T01, inside .venv-sb3
```
- With 32 GB, 2–3 concurrent jobs fit in memory, but **timing benchmarks must run alone**.

**CPU vs MPS:**
- The SB3 PPO docs say PPO "is meant to be run primarily on the CPU, especially when you are not using a CNN".
- SB3 documents no MPS support, so we measure both devices (T05). CPU may beat MPS for a small CNN on 64×64 inputs.
- **Measured (T05, 2026-11-04, provisional load):** for PPO `CnnPolicy` with the Atari hyperparameters, **MPS wins**: 1,660 sps vs 347 sps on CPU, both with 8 `SubprocVecEnv` envs. The PPO update is ~19× faster on MPS. Single-observation rollout inference is somewhat slower on MPS, but the update dominates. SB3's `get_device` passes `"mps"` straight to `torch.device` (it only special-cases CUDA), and it works.
- Re-check the device for DQN (batch 32, an update every 4 steps) and RecurrentPPO; small batches may favour CPU.
- JAX runs CPU-only here.

### RTX 3070 workstation (CUDA experiment host), verified 2026-11-12 (T23)
| Item | Value | Note |
|---|---|---|
| CPU | Intel Core i7-11700KF | x86-64, 16 logical CPUs |
| GPU | NVIDIA GeForce RTX 3070, **8 GiB VRAM**, Windows driver 621.01 | `nvidia-smi` |
| RAM | 31.9 GiB usable on Windows | WSL2 reports 15 GiB RAM and 4 GiB swap |
| Host OS | Windows 11 Home 25H2 (build 26200) | WSL2 enabled |
| Linux environment | Ubuntu 24.04.3 LTS under WSL2 | kernel `6.6.87.2-microsoft-standard-WSL2` |
| Python | **3.11.14** in `.venv-dreamer-cuda` | separate DreamerV3 environment |
| JAX | **0.4.33**, CUDA 12 plugin | training and evaluation logged `cuda:0` |
| SB3 | **2.9.2**, torch **2.11.0+cu128** in `.venv-sb3-cuda` | T37 and T40 train on the RTX 3070. T40 scores PPO on CPU. |

Run-level process durations and device provenance accompany the evaluation records. The
M2 Max remains the source of the compute-cost benchmarks in §5.
[Run timing records](results/standard_cuda_250k/dreamerv3_r128/standard_vs_sparse_250k_timing.csv) · [Setup B, seed 0, 10k–50k training window](results/analysis/setup_b/t37_timing.csv)

---

## 2. Feasibility research (sources checked 2026-11-04)
### Environments
| Env | macOS arm64 | Facts checked | Verdict |
|---|---|---|---|
| **Crafter** v1.8.3 (`pip install crafter`) | Pure Python (numpy, pillow, imageio, opensimplex, ruamel.yaml) | 64×64×3 obs, 17 actions, local view (partially observable), 22 achievements. Reward +1 for the first unlock of each achievement per episode, ±0.1 for health changes. `Env(area=(64,64), view=(9,9), size=(64,64), reward=True, length=10000, seed=None)`. World seed per episode = `hash((seed, episode))`. Last commit Dec 2023 (stable, no longer maintained). **No published env FPS.** | **Primary.** The proposal names it as the fallback; built into every DreamerV3 implementation |
| MiniGrid v3.2.0 (2026-10-15) | "Python 3.11+ on Linux and macOS" | Pixels need `RGBImgPartialObsWrapper` → `ImgObsWrapper` (`ImgObsWrapper` alone is not pixels). Sparse reward `1-0.9*t/T`. No DreamerV3 implementation ships a MiniGrid config. rl-zoo MiniGrid hyperparameters use `FlatObsWrapper` + MLP | Fallback only |
| Craftium (`ChopTree-v0` exists) | **Effectively Linux-only.** Only a manylinux x86_64 wheel; a source build compiles Luanti. Issue #32 (open): Docker on an M2 Pro Mac fails | User report: 100–200 FPS capped, ~3k uncapped (Ryzen + 4090) | **Rejected** on Mac |

Crafter paper success rates (arXiv 2109.06780):

| Achievement | Random (no-reward table) | PPO, 1M steps | DreamerV2, 1M steps |
|---|---|---|---|
| collect_wood | 24.4% | 83.0% | 92.7% |
| place_table | 4.4% | 66.1% | 85.7% |
| make_wood_pickaxe | 0.3% | 21.1% | 59.6% |
| collect_stone | 0.0% | 3.0% | 42.7% |

### Algorithms
| Library | Python | Status | Fit |
|---|---|---|---|
| **Stable-Baselines3 2.9.2 (2026-10-26) + sb3-contrib** | ≥3.10, torch ≥2.8 | Active | **PPO (`CnnPolicy`), RecurrentPPO (`CnnLstmPolicy`), DQN (`CnnPolicy`)** — one API, one adapter |
| CleanRL | `>=3.8,<3.11`, torch 2.4.1, gym 0.23.1 | Docs-only commits in 2026 | Conflicts with py3.11; use only as a hyperparameter reference |
| **danijar/dreamerv3** (JAX) | 3.11+ | Active (last commit 2026-10-04). README: "tested on Linux and Mac"; supports `--jax.platform cpu` | **Primary DreamerV3.** Built-in `crafter` config, `size1m` preset, `--run.train_ratio`, open-loop `report()` to extend for RQ3 |
| SheepRL v0.8.5 (2026-10-27) | 3.10–3.13 | Active. README has an M-series Mac install section; default `fabric.accelerator=cpu`; no MPS config seen | **Fallback DreamerV3** (`dreamer_v3_XS`: 256 units, recurrent 256). Open issue #336 reports slow DreamerV3 |
| NM512/dreamerv3-torch | 3.11, torch 2.4.1 | **Archived 2026-07-05** | Rejected |
| NM512/r2dreamer | 3.11 only, torch 2.8 | Active; tested on Ubuntu only | Not chosen |

**Facts verified in the official DreamerV3 source** (`agent.py`, `rssm.py`, `configs.yaml`, `requirements.txt`, `embodied/envs/crafter.py`):
- **Requirements:** pins `jax[cuda12]==0.4.33`, `nvidia-cuda-nvcc-cu12`, `ale_py==0.9.0`, and `numpy<2`. On Mac, install CPU `jax==0.4.33` and skip the CUDA and ALE pins.
- **Configs:**
  - `size1m` = `rssm {deter 512, hidden 64, classes 4}`, depth 4, units 64.
  - Defaults: `batch_size 16`, `batch_length 64`, `run.envs 16`, `run.train_ratio 32`, `replay.size 5e6`.
  - The **crafter block overrides train_ratio to 512**, far too expensive on CPU; we use ≤ 32.
- **Script modes:** `train`, `train_eval`, `eval_only`, `parallel*`.
- **Logging and checkpoints:** logs to `metrics.jsonl` and `scores.jsonl`. `--run.from_checkpoint`; `save_every` is in **seconds** (900).
- **Crafter wrapper:** builds `crafter.Env(size, reward, seed)` and does **not** pass `length` or `area`, so we register our own env through a launcher.
- **Open-loop report:**
  - `report()` observes the first `T//2` steps, then calls `dyn.imagine(carry, secondhalf(prevact), length=T-T//2)` with the recorded actions.
  - `RSSM.imagine(carry, policy, length, training)` accepts an action sequence or a policy function.
- **Heads:** `self.rew(feat, 2).pred()` and `self.con(feat, 2).prob(1)`.
- **Unverified:** no published speed numbers exist for M1 or M2 CPUs. The `MLPHead` semantics in `embodied/jax` have not been read yet.

**Setup:** two venvs, both Python 3.11, so their pins never conflict:
- `.venv-sb3`: torch, sb3, sb3-contrib, crafter, gymnasium.
- `.venv-dreamer`: CPU jax 0.4.33, numpy<2, dreamerv3 deps, crafter.

Our shared harness depends only on numpy, crafter, and gymnasium, so it runs in both.

---

## 3. Experimental design
- **`CrafterTask` wrapper:**
  - Parameters: `target` (default `place_table`; `collect_wood` = sanity check, `make_wood_pickaxe` = stretch), `reward_mode ∈ {crafter, sparse}`, `length` (default 10000; lower only if eval cost requires it), and a seed pool.
  - **Main reward: `crafter`** (standard reward).
  - **Ablation reward: `sparse`**: +1 only on the first unlock of the target, no health reward, episode ends on success.
  - Always log success on collect_wood, place_table, and make_wood_pickaxe. **place_table is the headline metric.**
- **Metrics:**
  - **Success:** target unlocked in the episode.
  - **Steps-to-success:** in-episode step of the first unlock (successful episodes only).
  - **Sample efficiency:** env steps until eval success first reaches 50% of the final value, plus area under the learning curve.
  - The Crafter score (geometric mean over 22 achievements) is reported as secondary context.
- **Generalization:**
  - Default train pool `N_train` = 50 world seeds (0–49). Held-out pool = 100 seeds (10000–10099). E6 varies the training pool over 1, 10, 50 and 500 worlds.
  - The wrapper forces the world seed on reset, which touches Crafter internals `_seed` and `_episode`, so it needs a **determinism test**. (Done in T03. The test also exposed a Crafter set-order nondeterminism, now fixed in the wrapper; see `third_party/PATCHES.md`.)
  - Gap = success(train) − success(held-out).
- **Evaluation (single source of truth):**
  - Fixed-step runs checkpoint every `eval_every` env steps (typically 10k).
  - `scripts/eval.py` and `scripts/eval_dreamer.py` use the shared harness with a fixed evaluation RNG. The original design called for 20 episodes per split. The reported learning curves use 50 per split.
  - T35a and T39b score every 10k starting at 0. T40 scores PPO at initialization and its time limit, with 50 episodes per split. T37 measures training only.
  - Eval policies: PPO and LSTM sample; DQN is ε-greedy with ε=0.05; DreamerV3 samples.
- **Compute logging:** each run writes `meta.json` with git hash, config, hardware, device, total wall-clock, and wall-clock per 10k steps.

---

## 4. Staged plan with gates
### Stage 0 — setup and baselines (Nov 4–6, M2 Max)
- **Deliverables:**
  - T00 machine check.
  - Both venvs with `requirements-*.txt` and `pip freeze` locks.
  - `CrafterTask` with a determinism test.
  - `random_baseline.py` → `results/stage0/random.csv`: success per target over 200 episodes, episode-length distribution, raw env steps/sec (1 process and 4 subprocesses).
  - `bench_device.py`: PPO-CNN steps/sec on cpu vs mps over 20k steps.
  - DreamerV3: the `debug` config, then `size1m` crafter for 2k steps, on `--jax.platform cpu`.
- **Verify:**
  - The same seed gives an identical first frame and an identical 100-step trajectory under fixed actions.
  - Random success is roughly consistent with the paper.
  - Dreamer prints `fps` and `train/loss/*`.
- **Gate:** choose the target whose random success is non-zero and ≤ ~10% (expected `place_table`). If `place_table` is ≥ 20%, use `make_wood_pickaxe`. **Result (T04, 2026-11-04): `place_table`** (2.0% train, 4.5% held-out, n=200 each).
- **If slow or broken:**
  - JAX install fails → SheepRL XS.
  - Env < 300 sps → use 4 subprocess envs and fewer eval episodes.

### Stage 1 — PPO-CNN end-to-end + eval pipeline (Nov 6–9) → FIRST RESULT
- **Deliverables:**
  - `train_sb3.py --config configs/ppo_cnn_100k.yaml` (SB3 PPO, `CnnPolicy`, 8 envs, Atari-style hyperparameters).
  - `eval.py`; CSVs in `results/ppo_cnn/seed0/`.
  - `plot_learning_curves.py`: success vs env steps (train and held-out) with a random-baseline line.
  - Budget: 100k first; 250k if cheap.
- **Verify:** curves rise above random (§6); re-running eval on a checkpoint reproduces the same numbers; the CSV schema matches §7.
- **If slow:** 50k budget, 4 envs, fewer eval episodes, `collect_wood` to prove the pipeline.

### Stage 2 — DreamerV3 smallest model, one full run (Nov 6–10, in parallel with Stage 1)
- **Deliverables:**
  - `train_dreamer.py`: a launcher that registers `CrafterTask` and runs `--configs crafter size1m --run.train_ratio 32 --run.envs 4 --replay.size <budget> --jax.platform cpu`.
  - One 50k–100k-step run with a learning curve.
  - A throughput report: env steps/h, gradient updates/h, seconds per update, XLA compile time, peak RSS.
  - The Dreamer harness adapter.
- **Verify:**
  - `loss/rew`, `loss/con`, and image loss decrease.
  - `metrics.jsonl` and `scores.jsonl` are written.
  - A checkpoint plays 20 harness episodes.
- **Then:** fill §5 "Measured" and fix the Stage 4 budget B (100k or 250k).
- **If slow:** train_ratio 16, 50k budget, `run.envs 2`. If seconds per update > 3 → compare SheepRL XS.
- **Checkpointing:** `save_every` is time-based; find a step-indexed option, or read the step from the checkpoint.

### WEEK-1 GATE — Wed Nov 11 (see §6)

### Stage 3 — PPO-LSTM + DQN on the same harness (Nov 11–16)
- **Deliverables:**
  - `RecurrentPPO` (`CnnLstmPolicy`) and `DQN` (`CnnPolicy`, `buffer_size` ≤ 100k, `optimize_memory_usage=True`).
  - The memory settings matter: a 250k buffer storing both obs and next_obs is about 6 GB.
- **Verify:** each method gets a 50k smoke curve; a unit test confirms the LSTM adapter carries hidden state across steps and resets it on episode start.
- **If slow:** smaller LSTM budget, or n_envs=4. If DQN doesn't learn after 2–3 tries, report that as a finding.

### Stage 4 — final experiments (no internal deadline; course deadlines below)
- **Main runs:**
  - 4 methods × 3 seeds × B, with generalization eval on every checkpoint.
  - DreamerV3 runs can use the M2 Max or the RTX 3070 test copy. Model-free seeds can go to the
    iMac or teammates' laptops.
- **RQ3:** world-model error vs horizon (§8).
- **Ablation:** reward sparsity (`crafter` vs `sparse`) for PPO and DreamerV3 × 3 seeds. Alternative: DreamerV3 train_ratio {16, 32, 64}, only if the team prefers it and it fits.
- **Demos:** GIFs of the best seed per method on held-out seeds, plus an imagined-vs-real strip for Dreamer.
- **Run order:** PPO → Dreamer → DQN → LSTM per seed, so partial results stay balanced across methods.
- **Cut order if behind:**
  1. B=100k.
  2. LSTM at 2 seeds.
  3. Ablation on PPO only.
  4. DQN at 2 seeds.
  5. Never cut PPO, DreamerV3, or the held-out eval.
- **After the main runs:** presentation figures and slides, then fixes from presentation feedback and the final README and report.

---

## 5. Compute budget (M2 Max, one job at a time) — **ALL GUESSES until "Measured" is filled**
- The guesses were reasoned for an M1. The M2 Max is likely 1.2–1.5× faster per core (also a guess), so treat these as upper bounds.
- **Dreamer wall-clock:** `B/sps_env + (B·train_ratio/1024)·t_update + compile`, where 1024 = batch 16 × length 64. At ratio 32, that is B/32 updates.

| Method | Guessed throughput | 50k | 100k | 250k | Measured |
|---|---|---|---|---|---|
| PPO-CNN (SB3, CPU) | 150–600 sps | 2–6 min | 3–11 min | 7–28 min | T05 benchmark (random-ish early policy, no eval): **MPS + 8 subproc 1,660 sps** → 100k ≈ 1 min, 250k ≈ 2.5 min; CPU + 8 subproc 347 sps. Full runs (Stage 1): 250k in 162 s (1,553 sps, load ≈ 2) to 268 s (938 sps, load ≈ 20), + ~25 s cache warm-up and ~2.5 min eval (26 ckpts × 100 episodes, 8 workers); **idle re-time 2026-11-10 (only job, AC): 6.2 s / 10k steps training (1,609 sps, mps + 8 subproc) → 250k ≈ 2.6 min, 1M ≈ 10 min** (`results/timing/summary.md`) |
| PPO-LSTM | 0.3–0.5× PPO | 5–20 min | 10–40 min | 25–90 min | 250k: 9–10 min training (404–454 sps, mps + 8 subproc), +~3 min eval; **provisional (load avg 10–20)**; **idle re-time 2026-11-10: 16.2 s / 10k (616 sps, mps) → 1M ≈ 27 min** |
| DQN (train_freq 4) | 100–300 sps | 3–8 min | 6–17 min | 14–42 min | 250k: 20–24 min (173–210 sps, mps, 1 env); **provisional**; **idle re-time 2026-11-10: 27.9 s / 10k after learning_starts (358 sps, mps, 1 env); DQN 3-step the same → 1M ≈ 47 min** |
| DreamerV3 size1m, ratio 32 | t_update 0.3–1.5 s | 0.2–0.8 h | 0.3–1.5 h | 0.8–3.5 h | 100k: **93 min** wall incl. 7 eval rounds (fps/train 420–630 replay steps/s ≈ t_update 1.6–2.4 s; peak RSS 9.9 GB); **provisional (shared CPU)** |
| DreamerV3 size1m, ratio 64 | 2× updates | 0.4–1.5 h | 0.7–3 h | 1.6–7 h | 100k: 2.35 h wall (load avg ~10, other jobs at times); **provisional** |
| DreamerV3 size1m, ratio 128 | 4× updates | – | – | – | 100k: **4.61 h** wall, only job (≈ 28 min / 10k steps; fps/train ≈ 770 replay steps/s; peak memory 10.5 GB). Sparse-reward seeds 1 / 2, only job: 4.65 h / 4.63 h, peak 11.4 / 13.3 GB |
| DreamerV3 **size12m** (10.5M params), ratio 128 | – | – | – | – | Timing run 2026-11-10 (2k steps, only job, AC; `configs/timing_dreamer_size12m_r128.yaml`): fps/train ≈ 196 replay steps/s vs 764 for size1m, fps/policy ≈ 1.53 env steps/s vs 6.0 → **~3.9× slower; 100k ≈ 18 h projected**. Peak RSS 6.5 GB in the short run (replay holds only 2k steps; a full run will need more — guess) |

**Totals (guess, including ~20% eval overhead):**
- B=100k: ≈ 6–10 machine-hours for the main runs (4 methods × 3 seeds) + 3–5 h for the ablation.
- B=250k: ≈ 15–25 h + 8–12 h.
- Either fits in Stage 4 overnight runs on the M2 Max.

**Memory:**
- Dreamer replay at 250k × 12 KB ≈ 3 GB, which is fine on 32 GB.
- On the 8 GB iMac, run one job at a time.

---

## 6. Week-1 kill criterion (Wed Nov 11)
Continue only if **both** of the following hold. Otherwise consider switching to the recommendation-system project.

**PPO is "learning".** Conditions: standard reward, train-seed pool, a run of ≤ 250k steps, measured over the last 2 eval points × 20 episodes.
- (a) Mean eval return is ≥ random + 1.0, with non-overlapping 95% CIs; **and**
- (b) Success on place_table (minimum: collect_wood) is ≥ max(2× random, random + 10 pp), with the Wilson CI lower bound above random's upper bound;
- and the curve trends upward.
- If only collect_wood passes, continue, but flag the risk.

**DreamerV3 is "completing".**
- A `size1m` run with train_ratio ≥ 16 and ≥ 50k env steps finishes with no crash, NaN, or OOM in ≤ 8 h.
- Final `loss/rew` and image loss are below their first-1k-step values.
- The checkpoint plays ≥ 20 harness episodes.
- The extrapolated Stage 4 main-run cost (B ≥ 50k × 3 seeds) is ≤ ~40 machine-hours.

**Rescue ladder (only if time remains in week 1):**
- PPO → `collect_wood`.
- DreamerV3 → SheepRL XS.
- Still failing → switch projects.

---

## 7. Repo structure
```
ECE1508_RL_Project/
├── PLAN.md  README.md  CONTRIBUTING.md
├── requirements-sb3.txt  requirements-dreamer.txt  (+ *.lock from pip freeze)
├── rlproj/                       # OUR code; core has no torch/jax imports
│   ├── envs/crafter_task.py      # CrafterTask, seed pools, make_env(cfg, split, seed)
│   ├── eval/harness.py           # evaluate(adapter, env_cfg, split, n_episodes, rng_seed) -> rows
│   ├── eval/metrics.py           # success, Wilson CI, steps-to-success, AUC
│   ├── adapters/sb3.py  adapters/dreamer.py   # Adapter protocol: reset(n) / act(obs, first) -> action
│   └── utils/{config.py, csvlog.py, meta.py}
├── scripts/  random_baseline.py bench_device.py train_sb3.py train_dreamer.py eval.py
│             collect_heldout.py wm_eval.py make_demo.py
├── configs/  stage0_random.yaml ppo_cnn_100k.yaml ppo_lstm_100k.yaml dqn_100k.yaml
│             dreamer_size1m_r32_100k.yaml ablation_*.yaml   # one file per experiment
├── third_party/dreamerv3/        # git submodule pinned to a commit; PATCHES.md lists every local change
├── results/<exp>/<method>/seed<k>/{eval.csv, train_episodes.csv, meta.json}   # small, committed
├── runs/                         # gitignored: checkpoints, raw logdirs
├── plots/  plot_learning_curves.py plot_generalization.py plot_wm_error.py plot_compute.py
├── figures/
└── tests/                        # seed determinism, harness, LSTM state reset
```
- **`eval.csv` columns:** `exp, method, seed, ckpt_env_steps, wall_clock_s, split, n_episodes, success_rate, success_ci_lo, success_ci_hi, mean_return, mean_len, mean_steps_to_success, target, reward_mode`
- **`wm_error.csv` columns:** `exp, seed, k, n, rew_mae, rew_mae_event, rew_event_recall, rew_event_precision, cont_brier, cont_bce, term_recall, cum_rew_err`

---

## 8. World-model reliability metric (RQ3)
**Held-out data.**
- `collect_heldout.py` runs the final DreamerV3 policy on the 100 held-out seeds. The PPO policy is an optional second distribution.
- It saves npz files (`image, action, reward, is_first, is_terminal`). None of this data goes into replay.

**Procedure, for each start index t0:**
1. Encode and run the posterior over context `[t0−C+1 … t0]` with `dyn.observe(carry, tokens, prevact, is_first)`, with C=16. This gives the posterior state at t0.
2. Imagine open-loop with `dyn.imagine(carry, actions[t0+1 … t0+H], length=H)` using the **recorded** actions. H=15 (= `imag_length`); go to 32 if stable.
3. Compute r̂_k = `rew(feat,2).pred()` and ĉ_k = `con(feat,2).prob(1)`. Compare them with the real r and with c = 1 − is_terminal.
4. Stop each rollout at the episode end.

**Metrics for each k:**
- Reward MAE, overall and on **event steps** (r≠0; the sparse reward makes overall MAE look small).
- Event precision and recall at |r̂| > 0.5.
- Continuation Brier score and BCE, plus terminal recall.
- Cumulative reward error.
- k=0 (posterior) as the reference point.
- Report mean ± 95% CI over episodes and seeds.
- Optional: plot errors for checkpoints at 25%, 50%, and 100% of training.

**Hook.**
- Add `wm_eval(self, data, context, horizon)` next to `report()` in the vendored `dreamerv3/agent.py`. It reuses `self.enc`, `self.dyn.observe/imagine`, `self.rew`, and `self.con`, and is jitted the same way as `report`.
- Record the change in `third_party/PATCHES.md`.
- `scripts/wm_eval.py` loads the checkpoint (`--run.from_checkpoint`).
- **Verify first:** `MLPHead` `.pred()/.prob()` semantics in `embodied/jax`.

---

## 9. Task list (work breakdown — no assignments)
★ = cleanly separable: a teammate can pick it up without blocking anyone. T00–T12 is the critical path to the first results. Put your name in **Owner** when you start a task.

| ID | Task | Produces | Depends | Effort | Parallel | Status | Owner |
|---|---|---|---|---|---|---|---|
| T00 | Machine check on M2 Max (§1) + log entry | hardware row | – | 15 min | yes | done | Kevin |
| T01 | SB3 venv, py3.11 (torch, sb3, sb3-contrib, crafter, gymnasium) | requirements-sb3 + lock | – | 1–2 h | yes | done | Kevin |
| T02 | Dreamer venv (CPU jax 0.4.33, numpy<2, deps minus CUDA/ALE) + pinned submodule | requirements-dreamer + lock, debug run log | – | 2–4 h | yes, with T01 | done | Kevin |
| T03 | `CrafterTask` wrapper + seed pools + determinism test | `rlproj/envs`, tests | T01 | 3–5 h | – | done | Kevin |
| T04 | Random baseline + env sps benchmark | `results/stage0/random.csv`, target choice | T03 | 2 h | – | done (sps to re-time idle) | Kevin |
| T05 | CPU vs MPS PPO benchmark | device decision | T01 | 1 h | yes | done (mps + subproc) | Kevin |
| T06 | Eval harness + adapter protocol + CSV schema + Wilson CI | `rlproj/eval`, tests | T03 | 4–6 h | – | done | Kevin |
| T07 | `train_sb3.py` + PPO config + checkpointing | PPO run | T06 | 3–4 h | – | done | Kevin |
| T08 | PPO 100k run + eval → **first result** | `results/ppo_cnn`, plot | T07, T09 | 0.5 day | – | done (250k × 3 seeds) | Kevin |
| T09 | ★ Plotting scripts against the §7 schema (start with fake CSVs) | `plots/*.py` | schema only | 4–6 h | **yes** | done (first version) | Kevin |
| T10 | Dreamer launcher registering `CrafterTask`; size1m 2k-step smoke | `train_dreamer.py` | T02, T03 | 4–6 h | yes, with T06–T08 | done | Kevin |
| T11 | Dreamer 50–100k run + throughput report | `results/dreamer`, §5 measured | T10 | 0.5 day + overnight | – | done (ratio 32 × 3 seeds, ratio 64 × 1 seed, ratio 128 × 1 seed) | Kevin |
| T12 | Dreamer checkpoint adapter for harness | `adapters/dreamer.py` | T06, T10 | 4–6 h | – | done (every 10k-step checkpoint for runs with `ckpt_every_steps`, else final checkpoint only; eval reproducible byte for byte) | Kevin |
| T13 | ★ PPO-LSTM config + adapter state handling + test | LSTM run | T06, T07 | 0.5 day | **yes** | done (250k × 3 seeds; recurrent-state adapter test in `tests/test_sb3_adapter.py`) | Kevin |
| T14 | ★ DQN config (memory-safe) + 50k smoke | DQN run | T06, T07 | 0.5 day | **yes** | done (250k × 3 seeds + 3-step variant) | Kevin |
| T15 | ★ Held-out trajectory collector (P9) | `collect_heldout.py` + npz | T12 | 3–4 h | **yes** | done (2026-12-09: shared-harness collector, 3 final 500k size12m policies x 100 worlds, 300 episodes) | Haozhe |
| T16 | ★ `wm_eval` patch + script + plot | `wm_error.csv`, figure | T10 (any checkpoint), T15 | 1 day | **yes** | in progress (design in README P9; T15 schema and sample available for reader integration) | Kevin |
| T17 | ★ Demo video tool (incl. Dreamer imagined-vs-real) | `make_demo.py`, `imagine_demo.py` | T06 | 4 h | **yes** | done (2026-12-09: shared tools, 8 PPO games, 4 full-episode MP4s and 3 prediction comparisons; verified on Dreamer/PPO, videos local) | Haozhe |
| T18 | ★ TA update note (§10) | email text | T04 | 1 h | **yes** | todo | |
| T19 | ★ README with exact reproduction commands (kept current) | `README.md` | ongoing | ongoing | **yes** | in progress (first version 2026-11-05) | Kevin |
| T20 | Stage 4 main runs (4 methods × 3 seeds) | `results/main`, `results/main_500k`, `results/haozhe_stage2` | T08, T11–T14, gate | 1–2 weeks of nights | split by machine | done (audited 2026-12-11: PPO, PPO-LSTM, DQN and Dreamer size12m all have 3 seeds at 500k; DQN 3-step also complete; T16/T35/report work remain separate) | Kevin / Haozhe (method subsets) |
| T21 | Ablation runs (reward sparsity) | `results/ablation` | T20 setup | compute | split by machine | done for PPO and DreamerV3 ratio 128 (3 seeds each) | Kevin |
| T22 | ★ Report skeleton + related work | report draft | – | ongoing | **yes** | in progress (skeleton in `report/REPORT.md`) | Kevin |
| T23 | CUDA path on the RTX 3070 | machine check and run verification | T11 | 2–4 h | yes | done (WSL2 CUDA verified) | Cosmo |
| T24 | ★ Multi-machine run sheet + results merge procedure | run sheet in this file | T07 | 1–2 h | **yes** | todo | |
| T25 | Presentation figures and slides (from frozen results) | slides | T20, T21, T16 | 1–2 days | partly | todo | |
| T26 | Re-time PPO / PPO-LSTM / DQN / DQN 3-step on the idle M2 Max | `results/timing/summary.md` | – | 15 min | – | done (2026-11-10) | Kevin |
| T27 | DreamerV3 size12m CPU timing | §5 row | – | 10 min | – | done (2026-11-10; ~18 h per 100k projected → GPU only) | Kevin |
| T28 | RQ3: critic value before table placements (`scripts/value_check.py`) | `value_check.csv`, figure | T21 | 2 h | – | done (2026-11-10; motivated T35a, now complete. T35b pending) | Kevin |
| T29 | Sparse-reward DreamerV3 size1m, ratio 128, CUDA, 250k × 3 seeds | `results/ablation_sparse_cuda_250k`, two figures | T23 | see run records | no | done (2026-11-12) | Cosmo |
| T30 | Matched 250k × 3-seed standard-reward DreamerV3 run in the GPU test copy | `results/standard_cuda_250k`, two figures | T29 | see run records | no | done (2026-11-12) | Cosmo |
| T31 | P12: commit the `size12m` resume launcher + figure/summary scripts, with a resume test | code in `scripts/`, `plots/` | – | 2–3 h | yes | todo | Haozhe |
| T32 | P7: `size12m` from scratch to 500k, seed 0, vs R14 seed 0; confirm R13 seed 2; one CUDA lock + `compute_dtype` in configs | run + comparison | – | 4.41 h train + 20.85 min eval (R24) | yes | in progress (2026-12-10: R24 training, evaluation and comparison complete, 93%/85% vs R14 seed-0 96%/81%; historical seed-2 provenance remains) | Haozhe (C) |
| T33 | P6: PPO-LSTM, DQN and DQN 3-step to 500k × 3 seeds | 500k rows for E1 | – | ~4 h with eval (M2 Max) | yes | done (2026-12-01: R17–R19, `results/main_500k/`; README P6) | Kevin (A) |
| T34 | P8: `size12m` sparse reward, 500k × 3 seeds | E5 at the main model size | – | 6.37–6.38 h train + 19.9–23.4 min shared eval per L4 seed | yes | done (2026-12-10: R25 all seeds imported and verified; 100%/87% final success, analysis + per-seed table + figure; C/D setup caveat recorded) | Haozhe (L4 Colab, setup D) |
| T35 | P2: sparse `repval` ablation. T35a `size1m` 250k × 3 vs R12 (B), T35b `size12m` after T34 | E8 | T34 for T35b | 3 h 34 min incl. eval (B) | yes | T35a done (R26, 7,800 episodes). T35b todo (T34 complete, match the setup first) | Cosmo (T35a), Haozhe (T35b) |
| T36 | P10: per-seed curves and normalized AUC over common budgets | `plots/seed_curves_auc.py`, figures, tables | – | 0.5 day | yes | done (R1–R30, R7–R9 endpoint only. R31 paired in T40) | Cosmo |
| T37 | P11, P5: four methods and DQN 3-step, 50k each on setup B | `results/analysis/setup_b/t37_timing.csv` | – | 33 min GPU | yes | done (seed 0, training only, `size12m` fits in 8 GB) | Cosmo (B) |
| T38 | P4: success at each tech-tree step for every method, from existing `eval_episodes.csv` | figure | – | 2 h, no compute | yes | done (2026-12-01: `plots/tech_tree.py`, no significant trend; README P4) | Kevin |
| T39 | P3: number of training worlds (1/10/50/500). Kevin: `train_pool` key and PPO × 3 seeds on A. T39b: DreamerV3 × 3 seeds on B | E6 figures | – | ~3 h (A), ~47 h 34 min incl. eval (B) | yes | PPO done (2026-12-01: R20–R23, `results/worlds_500k/`, `plots/plot_worlds.py`). T39b done (2026-12-13: R27–R30, README P3) | Kevin (PPO), Cosmo (T39b) |
| T40 | P5: PPO given the same training time as `size12m` | `figures/t40_walltime.png`, paired table | T37, R29 | 9 h 5 min incl. PPO eval | yes | done (R29 vs R31, three paired seeds) | Cosmo (B) |
| T41 | P1 (optional): `size25m`, 250k, 1 seed, only if the scope decision keeps it | E4 third point | T31 | ~5 h GPU (guess) | yes | todo | Haozhe (C) |
| T42 | P8: add DQN 3-step, PPO-LSTM and PPO CNN under Sparse reward, 500k × 3 seeds per method | E5 learning curves, reward comparison and final place-table success | T33, T34 | Background CUDA training, shared CPU eval | yes | done (2026-12-14: R32–R34 trained and evaluated; 2026-12-15: archived tables and five figures reproduced) | Haozhe (C) |
| T43 | DoorKey second-environment study: DreamerV3 `size12m`, 100k action steps × 3 seeds | Shared goal-success evaluations at 0–100k | DoorKey protocol at `c89777c` | ~81 min training + 2 min shared eval per seed (Colab L4) | yes | done (2026-12-16: all three seeds trained, evaluated, and imported) | Haozhe (Colab L4) |
| T43b | P21: DoorKey random reference, PPO and PPO-LSTM, 100k × 3 seeds per trained method | E9 goal curves and milestone rates | DoorKey queue | 19 min 51 s train + 14 min 44 s eval, plus random | yes | done (2026-12-16, R35–R36) | Cosmo (B) |
| T44 | P21, P10: parameter-free PPO residual encoder on DoorKey, 100k × 3 | E9 paired final success, AUC and initialization check | T43b | 7 min 25 s train + 6 min 45 s eval | yes | done (2026-12-16, R37) | Cosmo (B) |
| T45 | P3: paired tree relocation on unseen Crafter worlds | E10 change in table success at 490k and 500k | T39b | 46 min 13 s incl. controls | yes | done (2026-12-16, R27 and R29) | Cosmo (B) |
| T46 | P22, P2: design, implement and test RG-SI (real-experience actor loss with a reward-head reliability gate, DreamerV3 patch 2), then train and evaluate SI and RG-SI at `size1m` and `size12m`, 250k, standard reward | E11: R39–R42, shared evaluations, mechanism diagnostics, figures, write-up | R13, R15 (baselines), R24 (diagnostics) | 1.04–1.06 h per `size1m` seed, 2.55–3.99 h per 250k `size12m` seed; `size12m` RG-SI seeds 1–2: 1.54–1.89 h to 150k + 1.32–1.72 h resumed to 250k (setup C) + shared eval | yes | done (2026-12-17: R39–R42 at 3 seeds × 250k, trained and evaluated; analysis, all-achievement evaluation and report material complete. Open: repeated mechanism runs, more gate-ablation seeds) | Haozhe (C) |

**Suggested split:**
- **Critical path:** T00–T08 and T10–T11 on the M2 Max.
- **Separable from day 1:** T09, T18 (after T04), T19, T22.
- **Separable after T06/T07:** T13, T14, T17, T24.
- **Separable after a Dreamer checkpoint exists:** T15, T16.

---

## 10. Gaps vs. proposal — what to tell the TA (T18)
1. **Environment:** Crafter (2D top-down Minecraft-like), not 3D. Craftium is Linux-only and fails in Docker on Apple Silicon (craftium issue #32). The proposal pre-authorized this fallback.
2. **Scale:**
   - DreamerV3 `size1m` (≈1M params, vs up to 200M+ in the paper).
   - train ratios 32–128 in the local `size1m` runs (vs Crafter's default 512).
   - Budgets 100k–250k (vs the 1M benchmark).
   - So this is a small-compute study, not comparable to published scores.
3. **Compute:** M2 Max (32 GB) for the original DreamerV3 CPU runs and RTX 3070 under WSL2
   for both 250k CUDA reward settings. The report's compute-cost benchmark uses the idle M2 Max.
4. **Generalization:** finite train-seed pool vs held-out seeds.
5. **Metric:** training on the standard Crafter reward. Headline = place_table success (also collect_wood and make_wood_pickaxe) and mean return. Crafter score is secondary.
6. **Ablation:** reward sparsity (standard vs target-only) for PPO and DreamerV3.
7. **Possible downgrades:** fewer LSTM or DQN seeds (cut order in §4).

---

## Progress log

Newest entry first. Template:
```
### YYYY-MM-DD — <name> — <machine>
- Completed: ...
- Measurements: env sps=..., wall-clock/10k steps=..., learning observed: yes/no (evidence)
- Issues / blockers: ...
- Next: ...
```

### 2026-12-17 — Haozhe — setup C (RTX 5070 Ti, 16 GB), RG-SI extension (T46) completed to 3 seeds
- **Completed.** Extended `size12m` RG-SI seeds 1–2 (R41) from 150k to 250k and trained SI seeds 1–2 for `size1m` (R40) and `size12m` (R42) to 250k, so every T46 arm now has 3 seeds at 250k. All new checkpoints went through the shared evaluation (50 training and 50 held-out worlds every 10k steps). Added an all-achievement evaluation (Crafter score, achievements per episode, wood-branch milestones, all 100 worlds) and a steps-to-20%/50% comparison against the Standard and Sparse baselines. Updated the four write-ups, README results and P22. [Composite table](results/analysis/extension/composite_table.md) · [Steps to threshold](results/analysis/extension/steps_to_threshold.md) · [All achievements](figures/extension/final/fig7_all_achievements.png) · [Steps to learn](figures/extension/final/fig9_steps_to_learn.png)
- **Resume method.** `scripts/run_ext_queue.py` gained an `extend_from` plan entry. It checks the first part's config hash, keeps `meta.json` and `execution.json` as `*_part1.json`, resumes `train_dreamer.py` from the run's own last saved state (146,352 and 148,044 steps; weights, optimizer and replay), removes the off-grid restart checkpoint, then re-evaluates every step checkpoint and compares the 0–150k rows with a backup. Both seeds matched episode by episode (1,600 / 1,600). Their `train_episodes.csv` covers 0–150k only; T46 uses checkpoint evaluations only.
- **Measurements.** Training: R41 extension 1.72 h and 1.32 h; R40 seeds 1–2 1.05 h and 1.04 h (overlapping with the extension); R42 seeds 1–2 2.56 h each, run alone. Evaluation 0.19–0.22 h per `size12m` seed. GPU free memory stayed at 6–15 GB and available RAM at 11–20 GB; the queue logged no alert, failure or restart.
- **Learning observed.** Yes. `size12m` at 240k–250k: RG-SI 64 / 65 / 63% vs original 63 / 48 / 63% (pooled 64.0% vs 58.0%); first step at 50% 160k / 190k / 190k vs 220k / 200k / 210k. SI: early 23.9% (= RG-SI) but 47 / 38 / 63% at 240k–250k, with fewer episodes collecting wood (72% vs 88%). `size1m` SI: 9.5% early, 24.7% final (RG-SI 12.7%, 28.7%). Crafter score on all worlds at 240k–250k: `size12m` 3.67 → 6.22 (SI 5.79, PPO 4.99); curve mean 0–250k 2.92 → 4.11 (PPO 3.60), every RG-SI seed above every original and PPO seed.
- **Issues.** Runs used commit `d59b16b` with local uncommitted changes (the queue's `extend_from` code and unrelated files); the DreamerV3 submodule carries the same patch as `third_party/patches/`. The single-seed reading that SI has the higher Crafter score did not hold with 3 seeds. SI varies widely between seeds, so the gate's benefit is moderately supported.
- **Next.** More seeds for the gate ablation; repeat the mechanism probes; a per-reward gate; training beyond 250k; RG-SI under the Sparse reward against R25.

### 2026-12-16 — Haozhe — setup C (RTX 5070 Ti, 16 GB), RG-SI extension (T46)
- **Completed.** New problem [P22](README.md#p22) and experiment E11. Designed and implemented reliability-gated self-imitation as DreamerV3 patch 2 (`agent.loss_scales.sil`, `agent.sil_gate`, `agent.sil_event`; off by default, see [PATCHES.md](third_party/PATCHES.md)). Ran 2k smoke tests, then R39–R42 with the shared harness (50 training and 50 held-out worlds every 10k steps). [Results](README.md#rgsi-results) · [Detailed write-up (zh)](report/rgsi/extension_research_doc.md) · [English](report/rgsi/extension_research_doc_en.md) · [Summary table](results/analysis/extension/summary_table.md)
- **Measurements.** Training per seed: 1.04–1.06 h for `size1m` (250k), 2.55 h (SI) and 3.99 h (RG-SI) for `size12m` seed 0 (250k), 1.54–1.89 h for `size12m` RG-SI seeds 1–2 (150k). Jobs overlapped on one GPU through `scripts/run_ext_queue.py`, so these are run records, not compute benchmarks. Over 50k–150k, the extra loss raised `size12m` training time by about 15% (3164 s original, 3641 s SI, 3650 s RG-SI).
- **Learning observed.** Yes. `size12m` held-out success over 20k–100k: 9.3% → 24.0% (per seed 12.9 / 14.9 / 0.2% → 24.7 / 20.9 / 26.4%); PPO is 24.8%. At 240k–250k, seed 0 reaches 64% vs 63% for the original seed 0. `size1m` at 240k–250k: 1.7% → 28.7% (0 / 1 / 4% → 29 / 33 / 24%). Among episodes that collected wood at 20k–60k, `size12m` placed a table in 37% vs 1%.
- **Issues.** All runs used commit `c89777c` with the then-uncommitted submodule patch; the patch files in `third_party/patches/` match the submodule changes used for the runs. Mechanism diagnostics and the SI vs RG-SI comparison have one run each; for `size12m` at 240k–250k the intervals overlap (47% [38–57] vs 64% [54–73]). `size12m` RG-SI seeds 1–2 stop at 150k.
- **Next.** Extend `size12m` RG-SI seeds 1–2 to 250k; repeat the gate ablation and mechanism measurements on more seeds; test RG-SI under the Sparse reward against R25.

### 2026-12-16 — Cosmo — setup B (RTX 3070, WSL2)
- **Completed.** T43b and T44 used [DoorKey](configs/doorkey_overnight.yaml) at `c89777c`, with 99 scored checkpoints across nine training runs and a separate random reference (4,800 episodes). T45 reused 12 standard-reward T39b checkpoints for [paired tree relocation](configs/crafter_shift_dec16.yaml). The 744 episodes on exposed maps in T45 yield 72 shared summary rows.
- **Measurements.** [Run records](results/analysis/setup_b/t43b_t44_timing.csv) for the nine training jobs give 27 min 16 s of training and 21 min 29 s of evaluation by queue timestamps, including process startup and excluding smoke tests and the 15.55 s random reference. The training loops recorded 860.5–895.9 env steps/s (11.16–11.62 s/10k) for PPO, 469.8–517.6 (19.32–21.29 s/10k) for PPO-LSTM and 899.4–938.5 (10.66–11.12 s/10k) for residual PPO. These are setup B provenance only. Compute-cost comparisons use the idle M2 Max.
- **Learning.** [Held-out goal success](results/analysis/doorkey_summary.csv) at 100k was 6.94 ± 12.03%, 2.78 ± 4.81% and 19.44 ± 30.14%, respectively. Residual PPO had higher normalized AUC in all three pairs, but seed 0 contributed eight of the nine extra final successes. [Curves](figures/doorkey_success.png) · [Milestones](figures/doorkey_milestones.png)
- **T45.** In 46 min 13 s we verified 600 original episodes, 228 unchanged pairs and 372 exposed pairs. Table success changed by +2.15 ± 3.36 pp for one training world and +2.69 ± 0.93 pp for 50. The 50-world change minus the one-world change averaged +0.54 ± 2.46 pp (+2.15 at 490k and −1.08 at 500k). [Paired table](results/analysis/setup_b/t45_resource_shift.csv) · [Figure](figures/resource_shift.png)
- **Issues.** T45 used the local T39b checkout at `7183cd3` with uncommitted changes. The harness and adapter match that revision. The submodule diff matches the documented [report patch](third_party/PATCHES.md). The archived metadata retains the original git state and source hashes. Both arms share the same evaluation time per pool and seed. Count it once. Moving trees shortened access on 22 of 31 exposed maps, limiting claims about visibility alone.
- **Cross-method check (T43, T43b, T44).** Combined Haozhe’s three seeds with the setup B runs. The 4,800 setup B episodes and 1,584 setup D episodes give 6,384 DoorKey evaluations. The shared harness reproduced all 798 DoorKey and 72 T45 summary rows. At 50k, held-out goal counts were 71/72 for DreamerV3, 2/72 for PPO, 1/72 for PPO-LSTM and 4/72 for residual PPO. At 100k, DreamerV3 and residual PPO picked up the key in 67 and 65 episodes but finished in 67 and 14, respectively. [Comparison](report/doorkey-figures/05-method-comparison.pdf)
- **Next.** Keep the fixed-layout and cross-device limits explicit in the report. Use the seed-level curves to show the uncertainty in the residual effect. A future Crafter test should match access distance as well as tree count.

### 2026-12-16 — Haozhe — DoorKey DreamerV3 on Colab L4
- **Completed.** Trained `size12m` with seeds 0–2 under the fixed DoorKey protocol. Imported all 33 checkpoint evaluations and checked the per-episode success counts against the shared summaries. [Colab notebook](notebooks/train_doorkey_colab.ipynb) · [Results](results/doorkey_overnight/dreamerv3_size12m/)
- **Measurements.** Training took 4,871–4,883 s per seed (about 20.5 action steps/s or 8.1 min per 10k). Shared evaluation took 104–141 s per seed. Held-out goal success rose from 0/72 at step 0 to 67/72 at 100k, with 72/72 on training layouts at 100k.

### 2026-12-15 — Haozhe — local T42 results audit
- **Completed.** Recounted the shared evaluation outcomes for R32–R34 and the R25 comparison, verified fixed map order and Sparse termination, and reproduced the comparison CSV and five plots from saved evaluations. Aligned the README, experiment map and report sections with the 500k PPO CNN run (R34). [Results and regeneration](results/ablation_sparse_sb3_cuda_500k/sparse_research_summary.md)
- **Measurements.** The archived training metadata gives 520–657 env steps/s for DQN 3-step (15.2–19.2 s/10k), 1,013–1,249 for PPO-LSTM (8.0–9.9 s/10k), and 1,804–1,869 for PPO CNN (5.4–5.5 s/10k). These rates divide the actual recorded environment steps by training wall time. Concurrent runs and machine differences limit timing comparisons. All three baselines learn under Sparse, with 89.7–94.7% final held-out success.
- **Open issues.** Early T34 prediction windows sampled few worktable rewards. The replay diagnostics leave T16's independent held-out analysis and T35b's larger-model learning-signal comparison open. The compact result tables and figures are ready for a focused review branch.

### 2026-12-14 — Haozhe — setup C, RTX 5070 Ti (16 GB)
- **Started (T42):** DQN 3-step and PPO-LSTM with the T34 Sparse task rule (+1 for the first worktable placement, then end the episode). Both carry over their 500k baseline model settings and use the shared evaluation protocol at 10k-step intervals (50 training-map and 50 held-out-map episodes per checkpoint). Configs: `configs/ablation_sparse_dqn_nstep3_cuda_500k.yaml` and `configs/ablation_sparse_ppo_lstm_cuda_500k.yaml`.
- **Run status:** DQN 3-step seed 0 started first. PPO-LSTM training began alongside it, with separate PyTorch memory limits of 50% for the main queue and 30% for the parallel PPO-LSTM jobs. The main queue owns checkpoint evaluation on CPU. T37 timings provided the initial serial estimate.
- **PPO CNN:** Started three fresh 500k seeds using `configs/ablation_sparse_ppo_cnn_cuda_500k.yaml`. The reward, model hyperparameters and evaluation settings match R6. The local PPO CNN queue limits PyTorch CUDA allocation to 15% and checks GPU headroom before each seed.
- **Map check:** The new configs use the same 50 training maps (0–49) and 100 held-out maps (10000–10099) as the PPO CNN Sparse run (R6) and DreamerV3 Sparse run (R25). The two prior runs used identical maps in the same order for shared evaluation at 100k. PPO-LSTM retains the 8 parallel training environments used by PPO CNN.
- **Completed:** R32–R34 trained nine seeds and verified 45,900 shared evaluation games. Training throughput in these runs was 531–675 steps/s for DQN 3-step, 1,086–1,321 for PPO-LSTM and 2,023–2,044 for PPO CNN. The runs overlapped. Checkpoints and logs are under local `runs/ablation_sparse_sb3_cuda_500k/`.
- **Measurements:** Held-out success over 490k and 500k is 89.7% for DQN 3-step, 94.0% for PPO-LSTM, 94.7% for PPO CNN and 87.0% for DreamerV3 R25. The corresponding sustained 50% checkpoints are 90k, 130k, 80k and 40k. [Sparse analysis and figures](results/ablation_sparse_sb3_cuda_500k/sparse_research_summary.md)
- **Research and presentation update:** Recounted the four-method evaluation, including the first of three consecutive checkpoints at or above 50%, full-curve held-out AUC and the final two-checkpoint results. The main RQ1 finding is earlier learning for Dreamer under Sparse and higher late success for both PPO variants. Added compact held-out figures for the report and presentation. The original 250k PPO run remains the source of the single-map training example. The contribution of individual Dreamer learning signals remains open.
- **Sparse presentation view:** The first 250k steps of the matched 500k runs show DreamerV3 and PPO CNN reaching sustained 80% held-out success at 120k and 180k, respectively. At the single 250k checkpoint their scores are 88.0% and 90.0%. The talk uses this view to show both the early difference and the later convergence. Full curves remain available for the report and Q&A.

### 2026-12-13 — Cosmo — setup B, RTX 3070 (8 GB), WSL2
- **Completed:** T35a, T36, T37, T39b and T40. Shared evaluation covers 69,600 episodes across 18 new training seeds (R26–R31). The five T37 runs measure training only. GPU durations below describe these runs. The idle M2 Max reference in §5 is unchanged.
- **T35a (P2):** `size1m`, ratio 128, sparse reward, 250k × 3. With zero direct `repval` weight, held-out success at 250k was 64/16/54% vs 60/38/42% for R12. Learning persisted. The exact-endpoint change was −2.0 ± 17.8 points across seeds. [Paired scores](results/analysis/setup_b/t35a_paired.csv) · [Curves](figures/t35a_repval.png).
- **T36 (P10):** [82 run/seed combinations](results/analysis/seed_auc/README.md) across R1–R30. On setup C the full 0–500k held-out AUC was 46.88% for R14 and 50.39% for R16. R7–R9 have one observation per seed. R31 has no intermediate evaluations.
- **T37 (P11):** over 10k–50k, seconds per 10k (env steps/s) were 8.19 (1,221.1) for PPO, 21.32 (469.1) for PPO-LSTM, 33.60 (297.6) for DQN, 34.51 (289.8) for DQN 3-step and 224.25 (44.6) for `size12m`. [Process and interval times](results/analysis/setup_b/t37_timing.csv).
- **T39b (P3):** standard reward, `size12m` bf16, ratio 128, 500k per seed. Over 490k + 500k, unseen success for 1/10/50/500 worlds was 36.0/60.0/77.0/75.0%, with gaps of +64.0/+39.0/+16.3/+3.7 points. [Per seed](results/analysis/setup_b/t39b_seeds.csv) · [Figure](figures/t39b_worlds.png).
- **T40 (P5):** PPO used 11.18M steps on average in the time paired DreamerV3 runs took for 500k. At the endpoint, PPO led 100% vs 92% on training worlds and 94.7% vs 75.3% on unseen worlds. [Paired times and results](results/analysis/setup_b/t40_walltime.csv). T40 reuses R29, so the Dreamer time counts once.
- **Issues:** R30 seed 1 scored 0% on both splits at 490k and 98%/94% at 500k. All 300 records from 480k through 500k matched on re-evaluation. Retain both final checkpoints and report the 500k-only sensitivity ([P3](README.md#p3)).
- **Next:** check the action distribution around 490k and use the paired results in the report. T35b remains a separate experiment for Haozhe.

### 2026-12-12 — Portable comparison figures and generated result explanations
- Completed: both comparison figures regenerate using shared configuration and CSV/JSON files only. The T32 script exposes optional --verify-local-run for the original source/checkpoint inventory; default validation reports that local-model verification was not requested instead of claiming it was performed.
- Result explanations now derive success rates, differences, full-curve averages and first-50% crossings from the same computed rows as their tables. Regenerated metric CSVs and all original per-seed result files are byte-for-byte unchanged.
- Verification: all 64 repository tests passed, including regenerating both figures in a temporary project without runs/, notebooks or third-party model code, and checking that altered metrics update the numerical prose. Project documentation links resolve. No training or new evaluation games were needed.

### 2026-12-11 — Task and result consistency checks — Linux
- Verified: R25 has 15,300 shared-evaluation episodes across three seeds; final successes are 300/300 train and 261/300 held-out. R24 has 5,100 episodes and a complete 51-checkpoint evaluation grid. Result checksums, episode/aggregate consistency and fixed world ordering pass. T17's seven video files match their manifests.
- Main training: PPO, PPO-LSTM, DQN, DQN 3-step and Dreamer size12m each have three seeds at 500k with both final checkpoints evaluated. T20 is complete; numerical prediction analysis, mechanism experiments and report/presentation remain separate tasks.
- Validation: 62 repository tests passed. Report source links are registered; unwritten sections retain their existing writing status.

### 2026-12-10 — T34/R25 completion and reward-setting comparison — Colab L4
- Completed: three fresh size12m Sparse seeds at 500k, with 51 shared-evaluation checkpoints and 5,100 games each. Training/evaluation statuses, config/source fingerprints, imported result checksums, episode aggregates and fixed world order passed verification.
- Results: final (490k + 500k, 300 games/split) success is 100% train / 87% held-out, versus historical Standard R14's 93.3% / 77%. Sparse held-out results by seed are 92/83/86%. Every Sparse seed first crosses 50% success at 40k–50k; fresh Standard R24 seed 0 crosses at 150k/200k (train/held-out).
- Artifacts: original small CSV/JSON results and derived comparison tables/interpretation are in results/ablation_sparse_size12m_cuda_500k/. Regenerate figures/ablation_sparse_size12m_cuda_500k/reward_comparison.png using plots/compare_reward_size12m.py. Models, original archives and raw logs remain under ignored runs/.
- Measurements: L4 training took 6.37–6.38 h and shared evaluation 19.9–23.4 min per seed. These are run records, not matched compute benchmarks.
- Interpretation: reward and success termination change together, and the Standard and Sparse runs use different GPU setups. The single fresh Standard curve is supporting evidence; retain the original three-seed main comparison. T34 closes the missing size12m reward-setting experiment, not T16 prediction accuracy or the T35b mechanism question. A matched mechanism setup remains to be decided.

### 2026-12-10 — T32/R24 completion and seed-0 comparison — Linux
- Verified: launcher training/evaluation both completed without errors. All 51 agent checkpoints from 0 to 500k have complete markers and matching metadata; 5,100 shared-harness episodes match aggregate success/return tables and identical per-split world order across the compared runs. Configuration matches R14 except experiment namespace; config hash and all recorded Python-source hashes still match. Training 15,875.27 s (4.41 h), shared evaluation 1,250.90 s (20.85 min); run records only, not a matched compute benchmark.
- Result: final pools 490k and 500k, n=100 games/split per run. Fresh train/heldout success 93% [86.3,96.6] / 85% [76.7,90.7]; R14 seed 0 96% [90.2,98.4] / 81% [72.2,87.5]. Fresh reaches high task success independently; no equivalence or causal resume claim. Fresh training return is lower (6.18 vs 7.18); heldout returns 6.13 vs 6.27.
- Curves: full 0–500k normalized success AUC is 62.86%/53.36% fresh and 60.34%/51.85% historical (train/heldout). Historical R13 points stop strictly before the restored 247,020-step checkpoint; R14 then supplies the continued branch, avoiding overlap with R13's later 250k endpoint. No smoothing or new evaluations.
- Deliverables: existing summary tool generated `summary.csv/md`; `plots/compare_scratch_resume.py` generates comparison CSV/Markdown, provenance/validation JSON and one 2×2 success/return figure under experiment-named results/figures directories. Figure visually checked. Original configs/evaluation tables/checkpoints/logs unchanged; no additional training, commit or push.
- Status: T32 training/evaluation/comparison complete; keep the task in progress solely because R13 seed-2 history remains unconfirmed. Cross-setup precision/version issues are also not resolved by this one-run check. Preserve the original three-seed headline and use R24 as supporting evidence; no automatic seed-1/2 reruns.

### 2026-12-10 — T34 unattended local/Colab queue — Linux
- Completed: replaced manual notebook RUN toggles and seed changes with a single execution cell and `scripts/run_t34.py`. The operational YAML queues the existing 2k smoke, three independent 500k seeds, shared evaluation, backups and the existing summarizer; scientific configurations and training/evaluation code are unchanged.
- Restart behavior: completed seeds publish verified small result copies and completion markers and are skipped on restart; trained seeds pending evaluation restore their full archive and run evaluation only. Incomplete training attempts are preserved and restarted fresh, never resumed from agent-only copies. One automatic evaluation retry is allowed; smoke failure prevents formal training. Local queue locking prevents duplicate launches in the same workspace.
- Notebook: authorizes Drive and uploads the new source zip once at startup, installs the separate Python 3.11 environment, then runs the queue without editing variables. After all results and summary are saved, it calls Colab's documented runtime.unassign(). Runtime lifetime/background execution and GPU allocation remain platform-controlled; no keep-alive or limit-bypass mechanism is added.
- Verification: subprocess-fixture tests cover the full queue, same-workspace and new-runtime restarts, completed-training restoration, partial-attempt preservation, evaluation retries, corrupt backups and smoke failure. Existing single-run tests and notebook/bundle checks are retained. Actual Colab installation and model training remain untested.
- Measurements: no training/inference, cloud upload or compute-unit use; no new third-party change, commit or push. Next: upload the refreshed notebook/source pair, choose GPU and Run all, complete initial authorization/upload, then let the queue execute.

### 2026-12-09 — T34 size12m sparse training preparation — Linux
- Completed: added the formal 500k T34 config and a separate 2k installation/VRAM/checkpoint/harness smoke config. The formal config preserves size12m's batch 16 x 64, train_ratio 128, float32, replay capacity and evaluation protocol; only the target reward/termination setting changes relative to the standard task. All seeds initialize fresh; repval remains at the upstream default.
- Tooling: `scripts/run_dreamer_experiment.py` invokes existing training, log conversion and shared checkpoint evaluation, with fresh-directory guards, execution/source/GPU metadata, evaluation-only retries and optional backups. `scripts/package_colab.py` bundles the current source bytes, including uncommitted code and the existing documented upstream patch, with per-file checksums. `notebooks/train_t34_colab.ipynb` handles upload, isolated Python 3.11 installation, Drive saving and one-seed-at-a-time execution. This is an operational notebook, separate from the ignored personal research guide.
- Backups: only completed step-agent checkpoints are copied during training. Full run/results archives are made after subprocesses stop and are labeled by execution state; intermediate model copies are not advertised as complete resumable replay snapshots. No automatic resume is introduced.
- Verification: all 49 repository tests passed; the 9 new subprocess-fixture tests cover output isolation, incomplete grids, evaluation failures/retries, source packaging and backup publication. Both YAMLs parse through the upstream config system without loading a model; formal flags/evaluation match the standard size12m 500k config. Notebook cells and the generated source bundle are validated locally; the target Colab installation and actual 2k run remain unverified.
- Measurements: none; no training, model inference, cloud upload, compute-unit consumption, new third-party changes, commits or pushes. Next: upload the generated notebook/source zip, validate the selected runtime with the separate smoke config, then run T34 seeds 0/1/2 and the shared evaluations. T32 remains separate and unstarted.

### 2026-12-09 — T17 shared gameplay and prediction-video tools — Linux
- Completed: extended the T15 collector with the existing SB3 loaders/adapters; added config-driven `make_demo.py` and `imagine_demo.py`, demo configs, optional video requirements and alignment/export tests. No core environment/harness changes, training, new third-party edits, commits or pushes.
- PPO: the saved seed-0 500k model played 8 fixed held-out worlds (1,910 transitions, unchanged 10,000-step limit). Every observation, reward, achievement and ending was replay-verified; the episode tables exactly match a separate shared-harness run. This small demo selection is not a new headline evaluation.
- Videos: 4 complete gameplay clips (Dreamer/PPO, both on worlds 10042 and 10059) plus 3 Dreamer real/prediction comparisons. Each comparison uses 16 observed frames then 16 predicted frames with recorded actions and a fresh model state. The report uses batch size 1 and replay context 0. Checkpoint files are unchanged. All MP4s passed full decode/frame-count checks; representative observed and predicted frames were visually inspected. All 40 repository tests pass, including MP4 decode/failure cleanup and observation/action alignment tests.
- Prediction validity: for every window, replacing future real pictures while holding context/actions/RNG fixed left all model reconstructions/predictions identical. The upstream video truth rows exactly match source images. This reuses the existing upstream report and does not replace Kevin's T16 numerical analysis.
- Outputs: local under `runs/demos/`; small manifests and PPO verification in `results/demos/`. The video dependency was isolated under `/tmp/world-model-video-deps` for these exports; no project virtual environment or existing lock file was modified. Other machines install `requirements-demo.txt` in each exporting environment.
- Measurements: collection/inference only, no new learning or comparative compute-cost measurement. Next: T16 reader/analysis; discuss artifact sharing later. T34 and the other training tasks are unchanged.

### 2026-12-09 — T17 real-game MP4 previews — Linux
- Exported 5 complete recorded episodes from the T15 files at 10 game steps per second, with nearest-neighbor enlargement and labels for the model, world, action, reward and achievements.
- Selection: all 3 trained models on world 10042, seed 0's quick success on world 10072, and seed 0's unsuccessful episode on world 10059. MP4s, the local rendering settings and source manifest are under `runs/demo_previews/heldout_500k/`.
- Verified every MP4 by decoding the complete video and visually checked a table-placement frame. These previews use the recorded observations directly. The shared demo tool and model-predicted frames remain pending.

### 2026-12-09 — T15 held-out trajectory collector — Linux
- Design: load one explicit final step checkpoint, use the shared harness with its fixed held-out world order, and record raw observations and transitions through an environment wrapper. Formal collection uses 100 worlds, eval RNG 1234, 8 environment slots and the unchanged training environment settings.
- Output: one compressed NumPy file per episode under `runs/heldout_500k/<method>/seed<k>/step_500000/`, plus metadata and shared-harness summaries. Frames include the initial and terminal observations. Transitions retain rewards, termination and time-limit flags, and all achievement unlocks. The scalar draft `unlock` field uses -2 for simultaneous unlocks, with the full labels in `unlock_mask`.
- Verification: synthetic and real-environment tests check shared-harness equivalence, death, time limits, simultaneous achievements, episode boundaries and NumPy round trips. The original size12m seed-0 checkpoint at 500k collected 3 held-out worlds on CPU with the unchanged 10,000-step episode limit, yielding 183, 226 and 177 transitions. Every recorded transition was replayed and checked against the original environment.
- Measurements: the CPU sample took 15.49 s total, of which 3.26 s was game collection (586 transitions). This is a functional verification with 3 environment slots, not a comparative compute-cost benchmark.
- GPU follow-up: the RTX 5070 Ti and driver 595.99.02 work outside the agent sandbox. Missing device nodes inside the sandbox caused the initial diagnosis. All 3 final 500k policies have completed the same 100 worlds with 8 environment slots: 18,235 / 16,735 / 20,493 transitions, 300 episodes total. Every episode ended by true termination. Small tables and per-file checksums are in `results/heldout_500k/`, with raw trajectories in `runs/heldout_500k/`.
- Next: Kevin adds the T16 reader for schema version 1, then the model owners run it locally on these records and their saved checkpoints. The collection uses existing model files; weights remain local under CONTRIBUTING rule 4.

### 2026-12-03 — README pass and commits — MacBook Pro M2 Max
- **Completed:** README brought up to date: status line; P3 → partly solved, P4 → closed, P10 gets the new seed-variance cases from T33/T39 (DQN 3-step peak-then-drop, per-seed unseen spread, PPO +13 on C vs +6 on A), new P20 (runs on uncommitted code; mid-run edit broke one eval; solved); R22 added as the same-setup PPO baseline to the main table, E1 and the tech-tree analysis (wood pickaxe: PPO 39%, PPO-LSTM 18%, DQN 3-step 2%, DQN 1%); work split, layout and reproduce commands updated. Dec 1 work committed as a series of commits.
- **Measurements:** none new.
- **Next:** T39b (Cosmo or Haozhe); T15 format with Haozhe, then T16; fill report sections.

### 2026-12-01 — 500k model-free runs, number of worlds, tech tree, report skeleton — MacBook Pro M2 Max
- **Completed:** removed internal deadlines (results freeze, scope-review date) from PLAN and README; kept the course deadlines. T38 tech-tree analysis (`plots/tech_tree.py`): at 500k `size12m` leads PPO by 2–10 points at each step from wood to stone, intervals overlap at every step, no method passes `collect_stone`. T39 design + `train_pool` env key (`split_pool` in `rlproj/envs/crafter_task.py`, used by the harness and `train_sb3.py`; 3 new tests, 32/32 pass; 10-world smoke run checked: training and train-split eval stay on worlds 0–9). T22 report skeleton (`report/REPORT.md`). T16 design and proposed T15 file format (README P9).
- **Measurements:** cached world ~0.07 MB, new world ~0.52 s (so a 500-world pool costs ~35 MB and ~4 min warm-up per process).
- **Running:** T33 (9 runs), then T39 (12 runs), queued on setup A.
- **T33 result (evening):** R17–R19 done. Final train / held-out place-table: PPO-LSTM 67.3% / 57.7%, DQN 3-step 67.0% / 52.7%, DQN 24.7% / 24.3% (1 of 3 seeds at 0%). Train time per seed 0.20 h (LSTM), 0.36–0.39 h (DQN). PPO-LSTM seed 0's first eval crashed (module edited mid-run) and was re-run; nothing else failed. Tech-tree table and figure regenerated with the 500k rows.
- **Issues:** code changes are uncommitted, so these runs record `git.dirty = true`. They are committed together with the `train_pool` key (README P20).
- **T39 result (night):** R20–R23 done (PPO, 500k, setup A, 0.08–0.09 h per seed). Final train / unseen place-table (gap): 1 world 100.0% / 50.3% (+50), 10 worlds 89.3% / 72.0% (+17), 50 worlds 80.7% / 74.3% (+6), 500 worlds 86.7% / 80.3% (+6). Learning: yes, every run. With 1 or 10 worlds the gap opens early and stays; with 50 or 500 it stays within about ±10 points. R22 uses R16's settings on setup A and ends at +6, not R16's +13, so PPO's gap growth is not robust. Figure `figures/worlds_500k_gap.png`; table `results/worlds_500k/gap_by_worlds.md`. Recovery helper: nothing needed re-running.
- **Next:** T39b DreamerV3 50 vs 500 worlds (Cosmo or Haozhe); agree the T15 format with Haozhe; implement T16 on R10 seed 0.

### 2026-11-18 (night) — key figures, no per-task dates — MacBook Pro M2 Max
- **Completed:** README has a short "Key figures" section with the most recent comparison for each model: all methods at 250k, PPO vs DreamerV3 `size1m` / `size12m` at 500k, generalization at 500k, the `size1m` reward ablation, and world-model error by size. Other figures stay in `figures/`. Removed the per-task dates from the work split; tasks now say when they can start (now, or after which task). Timing is up to each owner. The scope review on Nov 29 is the only date in the plan. Removed the results-freeze sentence from the README status line; it stays in the key dates above.
- **Observations from Haozhe's figures:** `size1m` seed 2 reaches 48% at ~440k and then loses it. The dynamics loss rises during training for both sizes, more for `size12m` (not yet explained). Per-seed curves for R14–R16 already exist (figure 06), so T36 covers the other runs and the full-run AUC.

### 2026-11-18 (evening) — problem log, experiment map, scope and per-person plan — MacBook Pro M2 Max
- **Completed:** reorganized the README into an experiment map (E1–E8: method, budget, train ratio, model size, reward, number of training worlds, world-model horizon, `repval`) and a problem log (P1–P19). Each problem records observed → why it matters → hypothesis → what was tried (run IDs and results) → status → alternative if it fails → new problems raised, and every task names its problem ID. Added a model-scope rule and a plan per person and machine. Each person now owns their problems end to end, including code and analysis. Shared-code changes go through a reviewed PR.
- **Tasks:** T31–T40 renamed to the new problem IDs; T35 split into T35a (setup B) and T35b (setup C); T36 moved to Cosmo; T41 (`size25m`, optional) added.
- **Scope rule:** keep exploring broadly until the Nov 29 review. Trimming only decides report space (1–2 sentences instead of a figure). Every result stays in the repo.
- **Next:** share the plan with Haozhe and Cosmo; start T33 tonight.
- **Note:** the problem numbers (P1–P10) in the two earlier 2026-11-18 entries come from the first draft. The current IDs are in the README problem log.

### 2026-11-18 (later) — README restructured by experiment — MacBook Pro M2 Max
- **Completed:** rewrote the README around one shared protocol, a run inventory (setups A/B/C, runs R1–R16 with steps, seeds, precision, train time, config and results path), one main table and one ablation table pooled the same way (last 2 checkpoints × 3 seeds, Wilson CI), an "Unfinished or to confirm" list, P1–P10, and a per-machine job queue. Removed the per-person README section; its content is in the inventory and setup sections.
- **Measurements (recomputed from the eval CSVs):** PPO at 250k: 62.0% / 52.0% on setup A vs 58.3% / 54.7% on setup C (intervals overlap). DreamerV3 `size1m` at 250k: 13.0% / 10.3% on B vs 0.3% / 1.7% on C (one B seed at 40%; JAX and dtype also differ). R11/R12 pooled: 13.0% / 10.3% standard, 42.7% / 38.3% sparse (earlier tables used the 250k checkpoint alone).
- **Next:** agree the split with Haozhe and Cosmo; write configs + launch scripts for T32–T35/T37 and CPU-smoke-test them; start T33 tonight.

### 2026-11-18 — review of teammates' CUDA runs and plan — MacBook Pro M2 Max
- **Completed:** pulled `993cab8` (Cosmo: `size1m` ratio 128, 250k × 3 seeds, standard and sparse, RTX 3070) and `d0541a9` (Haozhe: PPO 500k, `size1m` 500k, `size12m` 250k → 500k resumed, 3 seeds each). Checked configs, `meta.json` and the eval CSVs. Wrote the problem list (P1–P10), extensions and work split into the README and added T31–T40.
- **Measurements (from their records):** final train / held-out place-table success: PPO 88.0% / 75.0%, `size12m` 93.3% / 77.0%, `size1m` 1.7% / 3.0% (500k, pooled 490k + 500k, n=300). `make_wood_pickaxe`: `size12m` 51.0% / 46.3% vs PPO 41.3% / 39.0%. Training time on Haozhe's GPU: `size12m` 2.2 h per 250k, `size1m` 1.1 h per 500k, PPO 0.05 h per 500k. `size12m` seed 2 drops to 10% at 320k and is back to 82% at 330k.
- **Issues:** resume launcher and figure scripts are not committed (`git.dirty = true` in every CUDA `meta.json`); 12M 500k is a resumed run; the CUDA setups differ (JAX 0.4.33 + bf16 vs 0.6.2 + fp32); DQN/PPO-LSTM still at 250k; RQ3 still on replay memory.
- **Next:** T31 (commit launcher), T33 tonight on the M2 Max, T32/T34 on GPU, T15/T16.

### 2026-11-12 21:26 EST — Haozhe — Linux
- **Completed:** Set up and validated the two CUDA environments. Stage 1 completed DreamerV3 12M with the standard reward for 250k steps on seeds 0/1/2. Stage 2 completed PPO 500k and DreamerV3 1M 500k from scratch, and continued DreamerV3 12M from about 250k to a global 500k. Shared evaluation, replay-based world-model diagnostics, summaries, and eight final figures are complete. Final train / held-out `place_table` success is PPO 88.0% / 75.0%, DreamerV3 1M 1.7% / 3.0%, and DreamerV3 12M 93.3% / 77.0%. Results are stored in `results/haozhe_stage1/` and `results/haozhe_stage2/`; final figures are stored in `figures/haozhe_stage2_crafter_standard_reward_500k/`.
- **Issues / blockers:** Policy performance has already been evaluated on both training and held-out worlds. The current RQ3 world-model diagnostics use replay buffers rather than a separate held-out-only trajectory dataset. Dreamer also requires substantially more compute while achieving performance similar to, or only slightly better than, PPO. Nothing is currently running.
- **Next:** Implement the T15 held-out trajectory collector, then build the T17 policy and imagined-vs-real demos. Summarize the RTX 5070 Ti timing separately without taking the shared T23 task.

### 2026-11-12 — review of the 250k CUDA results for team sync
- **Completed:** checked the synchronized artifacts, README and PLAN against the Git baseline and
  contribution rules. Recomputed the fixed 250k results from the shared-harness episode records
  and verified the evaluation grids, fixed maps, timing records, figures, and links. The original
  experiment tables, M2 Max compute budget, and RQ3 protocol were preserved.
  [Endpoint comparison CSV](results/standard_cuda_250k/dreamerv3_r128/standard_vs_sparse_250k_summary.csv)
- **Next:** follow the [team notice step](CONTRIBUTING.md#rules) for the `main` sync, then continue
  with independent held-out trajectories for RQ3 and the controlled `repval` comparison.

### 2026-11-12 — standard-reward DreamerV3 at 250k — RTX 3070 (WSL2)
- **Completed:** trained `size1m` at ratio 128 in CUDA BF16 from scratch on seeds 0–2. The shared
  harness verified 78 checkpoints from 0 to 250k at 10k intervals and 7,800 episodes, using the
  same 50 fixed training and 50 fixed held-out worlds per checkpoint and seed as the sparse runs.
  [Configuration](configs/dreamer_size1m_r128_cuda_250k.yaml)
- **Measurements:** at 250k, training / held-out place-table success was 0% / 0%, 40% / 26% and
  0% / 0% for seeds 0, 1 and 2. Mean ± sample SD was **13.3% ± 23.1 pp** on training worlds and
  **8.7% ± 15.0 pp** on held-out worlds. The sparse setting averaged **50.0% ± 10.6 pp** and
  **46.7% ± 11.7 pp**, respectively, higher by 36.7 and 38.0 percentage points.
  [Endpoint comparison CSV](results/standard_cuda_250k/dreamerv3_r128/standard_vs_sparse_250k_summary.csv)
- **Run provenance:** process durations for training and shared evaluation include startup and
  compilation. Training and evaluation logged `cuda:0`.
  [Run timing records](results/standard_cuda_250k/dreamerv3_r128/standard_vs_sparse_250k_timing.csv)
- **Figures:** [three-seed learning curves](figures/standard_cuda_250k_dreamerv3_r128_place_table_3seeds.png)
  and [standard vs. sparse](figures/standard_vs_sparse_cuda_250k_place_table.png).
- **Interpretation:** the standard setting produced table placements at 250k in one of three
  seeds. The two settings differ in reward and episode termination. Standard episodes end at
  death or the time limit. Sparse episodes also end on the first table placement.
- **Next:** collect independent held-out trajectories for RQ3 (T15/T16) and test the `repval`
  contribution in a controlled sparse-reward run.

### 2026-11-12 — sparse-reward DreamerV3 at 250k — RTX 3070 (WSL2)
- **Completed:** trained `size1m` at ratio 128 in BF16 from scratch for seeds 0–2. The target-only
  task awards +1 and ends the episode on the first table placement. The shared harness evaluated
  every 10k checkpoint from 0 to 250k, using 50 fixed training and 50 fixed held-out worlds at
  each checkpoint per seed. All 78 checkpoints and 7,800 episodes were verified.
  [Configuration](configs/ablation_sparse_dreamer_size1m_r128_cuda_250k.yaml)
- **Measurements:** at the exact 250k checkpoint, training / held-out success for seeds 0, 1 and 2
  was 62% / 60%, 46% / 38% and 42% / 42%. Mean ± sample SD was **50.0% ± 10.6 pp** on
  training worlds and **46.7% ± 11.7 pp** on held-out worlds. The existing sparse PPO-CNN
  comparison uses the same checkpoint and eval worlds and averages 97.3% / 82.0%.
  [Endpoint CSV](results/ablation_sparse_cuda_250k/dreamerv3_r128/place_table_250k_summary.csv)
- **Run provenance:** process durations for training and shared evaluation include startup and
  compilation. The runtime logs recorded `cuda:0`.
  [Per-seed evaluations and run timing records](results/ablation_sparse_cuda_250k/dreamerv3_r128/)
- **Figures:** [three-seed learning curves](figures/ablation_sparse_cuda_250k_dreamerv3_r128_place_table_3seeds.png)
  and [sparse PPO comparison](figures/ablation_sparse_cuda_250k_ppo_comparison.png).
- **Next:** run the standard-reward 250k comparison on seeds 0–2 in the GPU test copy and
  score every checkpoint with the same harness. Standard Crafter mode ends episodes at
  death or the time limit.

### 2026-11-10 (afternoon) — value check and timing runs — MacBook Pro M2 Max
- **Completed:**
  - **T28** `scripts/value_check.py` + `configs/analysis_value_check_sparse_r128.yaml` + `plots/plot_value_check.py`: plays the sparse-reward ratio-128 step checkpoints (50k, 90k, 100k × 3 seeds, 50 train-world episodes each, harness world seeds) and records the critic's value per step. Agent.policy is replaced in our script (not in third_party) by a copy that also returns `val(...).pred()` de-normalised by `valnorm`. Check: on 8 episodes the actions are identical to the harness eval (same lengths, same 3 tables at the same steps). 2.5 min of compute.
  - **T26** timing configs `configs/timing_{ppo_cnn,ppo_lstm,dqn,dqn_nstep3}_50k.yaml` (same settings as the 250k configs, 50k steps, `--no-eval`) and `plots/summarize_timing.py` → `results/timing/summary.{csv,md}`.
  - **T27** `configs/timing_dreamer_size12m_r128.yaml` (2k steps).
  - Chained back to back as the only jobs, on AC (`runs/logs/timing_load.log`: load 1.5–5 during SB3, 9–14 during DreamerV3, its own threads).
- **Measurements:**
  - Value check (per-seed value relative to the same seed's baseline): at 100k, value in episodes that place a table vs episodes that don't: ×1.40 / ×1.17 / ×1.56 (seeds 0/1/2); with 1–3 wood vs 0 wood: ×1.17–1.98 on all seeds. At 50k and 90k: ×0.85–1.04 (no difference). No rise over the last 40 steps before placement (a perfect critic with disc 0.997 would rise only ~11% there). Absolute values small: 0.0005–0.12. **Supports** the repval explanation (the reward head predicts ~0 for tables, so the critic's table value has to come from real replay rewards); not proof.
  - Timing per 10k steps (training only): PPO 6.2 s, PPO-LSTM 16.2 s, DQN 27.9 s, DQN 3-step 27.9 s (all mps). The overnight numbers were 1.4–2× slower (shared machine).
  - DreamerV3 size12m (10,498,259 params vs 687,875): fps/train 196 vs 764, env 1.53 vs 6.0 steps/s → ~3.9× slower, 100k ≈ 18 h projected. Peak RSS 6.5 GB in the 2k-step run.
  - Stage 4 projection (training only, M2 Max): 1M × 3 seeds ≈ 0.5 h PPO, 1.4 h PPO-LSTM, 2.3 h DQN (+2.3 h DQN 3-step).
- **Issues / open items:** the value check is correlational; a run with `repval_loss: False` is the firm test. Values are small, so the critic is still far from calibrated.
- **Next:** repval-off run (~4.6 h) or the 200k sparse run (~9.5 h), one per night; teammates to try GPU compute.

### 2026-11-10 — DreamerV3 sparse reward, seeds 1–2 — MacBook Pro M2 Max
- **Completed:** DreamerV3 ratio 128, sparse reward, seeds 1 and 2 (`configs/ablation_sparse_dreamer_size1m_r128_100k.yaml`), run back to back as the only job, on AC, with `caffeinate -i`; each followed by `dreamer_results`, `wm_eval` (64 batches) and `eval_dreamer` (11 step checkpoints, 0–100k). No near-duplicate end checkpoint this time (the fix works). Summary and figures refreshed (`results/ablation_sparse/summary.md`, `figures/ablation_sparse_dreamerv3_r128.png`, `figures/ablation_sparse_wm_error_dreamerv3_r128.png`); README updated.
- **Measurements:**
  - 3-seed "final" (90k + 100k): 17.7% [13.8, 22.4] / 17.0% [13.2, 21.7]; at 100k: 24.7% / 22.7% (PPO sparse at 100k: 49.3% / 39.3%).
  - Learning: **yes, on all 3 seeds**, and late on all 3 (2–14% until 80k, 18–30% at 100k).
  - Reward head: still near-blind to the table reward (1 of 15 caught on seed 1; 0 on seeds 0 and 2).
  - Wall-clock 4.65 h / 4.63 h per 100k (≈ 28 min per 10k steps), consistent with the standard-reward r128 run (4.61 h). Peak memory 11.4 / 13.3 GB.
- **Issues / open items:** peak memory reached 13.3 GB on seed 2 (was 10.5–10.8 GB), so the iMac (8 GB) stays ruled out. The `repval` explanation is still untested.
- **Next:** one 200k-step sparse run (~9.5 h) to see where it levels off; standard-reward ratio-128 re-run with step checkpoints (~4.6 h).

### 2026-11-09 — DreamerV3 ratio 128; repo published — MacBook Pro M2 Max
- **Completed:**
  - README for teammates (key terms, results, problems fixed, limitations, next steps) and CONTRIBUTING.md with the project rules.
  - Repo pushed to GitHub (`KaiwenYangUT/world-model-rl`).
  - DreamerV3 size1m at train ratio 128, 100k steps, seed 0 (`configs/dreamer_size1m_r128_100k.yaml`; checkpoint every 10 min instead of 30, so the final one is at ≈ 97k), then log conversion, `wm_eval`, and harness eval.
  - Summary table and figures refreshed (`results/main/summary.md`, `figures/main_*.png`, new `figures/main_wm_error_dreamerv3_r128.png`); learning-curve legend now 3 columns so long labels fit.
- **Measurements:**
  - Wall-clock 16,610 s (4.61 h) for 100k steps, ≈ 28 min per 10k steps; only job running (load avg 2.1 at start, ~9.8 during the run from DreamerV3's own threads). Peak memory 10.5 GB.
  - Harness, ≈ 97k ckpt: place_table 0% / 0% (n=50 each), collect_wood 46% / 36%, return 1.84 (random 1.32).
  - Learning observed: **yes, but not on the target.** Unlock rates vs random: collect_sapling 97% vs 51%, collect_wood 41% vs 21%, collect_drink 23% vs 8%, eat_cow 8% vs 1%, defeat_zombie 7% vs 0%. place_table in training episodes falls 7.6% → 0%.
  - RQ3: unlock recall at the posterior 0.30 (was 0.05 at r64, 0 at r32); open-loop recall 0.1–0.6 over k = 1..16 (was 0).
- **Issues / open items:**
  - One seed only.
  - The standard reward pulls DreamerV3 towards the easy achievements; place_table is not one it chases at this budget.
- README: problems section rewritten with what this run showed (standard reward pulls DreamerV3 to the easy achievements; compute grows with the ratio; DreamerV3 needs >8 GB so it cannot run on the iMac; one seed each for r64/r128; in-loop curves too noisy).
- **Next:** DreamerV3 sparse-reward ablation at ratio 128 (~4.6 h); if it learns the table, add seeds 1–2.
- **Later the same day:**
  - Step-indexed DreamerV3 checkpoints: `scripts/train_dreamer.py` wraps upstream's `make_agent` / `make_logger` (no change to `third_party/`) and saves the agent every `ckpt_every_steps` env steps, plus step 0 and the end, to `runs/<exp>/<method>/seed<k>/ckpt_steps/step_<n>/` (~8.5 MB each). The env-step count is upstream's `logger.step`, which the train driver increments once per env step (checked in `embodied/run/train_eval.py`).
  - `scripts/eval_dreamer.py` scores every step checkpoint with the shared harness and writes `eval.csv` / `eval_episodes.csv` / `eval_meta.json` like `scripts/eval.py`; for these runs `dreamer_results.py` writes the in-loop eval to `eval_inloop*.csv`. Plots and the summary label a curve "in-loop" only when `eval_meta.json` is missing.
  - Smoke test (2.5k steps, checkpoint every 1k): 4 checkpoints written; weights differ between checkpoints; harness episodes change once training starts; harness re-run byte-identical; 30 tests pass.
  - Started the sparse-reward ratio-128 run (seed 0) at 13:20; finished 18:10 (training 4.76 h, partly on battery after a power outage, so the time is not reportable).
- **Sparse-reward run results:** place_table at random level until 90k, then 20% / 26% at 100k; final (90k + 100k) 14.0% / 15.0%. Reward head: unlock recall 0. Learning observed: **yes, on the target**, from ~90k (training episodes 22% in the last 10k vs 0–10% before).
- Fixed: the launcher saved a near-duplicate end checkpoint (step 100,008, 8 steps after 100,000); it now skips a final save within half an interval of the last one. The duplicate was moved to `ckpt_steps_excluded/` and the run re-scored without it (it scored 28% / 20%; with it "final" would read ~24% / 23%).
- `plots/plot_ablation.py` labels in-loop curves (the standard-reward ratio-128 run has no step checkpoints).
- **Next:** seeds 1–2 of the sparse run, a 200k-step sparse run, and a standard-reward ratio-128 re-run with step checkpoints (~4.6–9.5 h each, one per night).
- **Evening:** started sparse-reward ratio-128 seeds 1 and 2 back to back (same config, only job, on AC; `caffeinate -i` so the Mac does not sleep). Seed 1 started training cleanly (step-0 checkpoint written). Results and timing to be added when both finish.

### 2026-11-05 (early morning) — overnight runs, continued — MacBook Pro M2 Max
- **Completed after the entry below:**
  - DQN 3-step × 3 seeds.
  - T12 DreamerV3 harness adapter (`rlproj/adapters/dreamer.py`, `scripts/eval_dreamer.py`; byte-identical on re-run).
  - DreamerV3 ratio 32 seeds 1–2 and ratio 64 seed 0, each harness-scored.
  - T13 adapter tests (30 tests total).
  - README (T19).
  - PPO at 1M steps (budget/literature check).
- **Measurements:**
  - DQN 3-step 47.0% / 37.0% (3 seeds).
  - DreamerV3 r32 4.7% / 2.7% (3 seeds, harness); r64 2% / 6% (1 seed; 2.35 h wall).
  - PPO 1M: 94% / 87% final; paper-style 72.9% vs 66.1% (Crafter paper).
  - RQ3: unlock recall 0 at every horizon for all 3 r32 seeds; r64's posterior catches 5% of unlocks.
- **Issues / open items:**
  - Two DreamerV3 runs in parallel oversubscribe the CPU (load avg ~100), so run them one at a time.
  - Upstream saves only every 30 min and keeps one checkpoint, so DreamerV3 "final" checkpoints sit at 70–96k of 100k.
  - Shell gotcha: the Bash tool runs zsh, which does not word-split unquoted `$var`. A queued job silently waited on a wrong path for 30 min until fixed.
- **Next:** review; decide the Stage 4 plan (see Current status); re-time on an idle machine.

### 2026-11-04 (night) — overnight runs — MacBook Pro M2 Max
- **Completed:**
  - **T06** eval harness:
    - `rlproj/eval/harness.py` (fixed, policy-independent world seeds per split; `evaluate` / `summarize`);
    - `rlproj/adapters` protocol `reset(n, seed)` / `act(obs, first)` plus `RandomAdapter`;
    - `rlproj/eval/metrics.py` (Wilson CI, Crafter score with the formula from crafter `analysis/common.py`, AUC, steps-to-fraction);
    - `rlproj/utils/csvlog.py` (§7 schemas, schema-checked writer);
    - `tests/test_eval.py`. 26 tests pass in both venvs.
  - **T07** SB3 pipeline:
    - `rlproj/adapters/sb3.py`;
    - `scripts/train_sb3.py` (step-indexed checkpoints with training wall-clock, per-episode training log, meta.json);
    - `scripts/eval.py` (parallel per-checkpoint eval; **re-running eval gives a byte-identical eval.csv**).
  - **T08/T13/T14** runs (configs `ppo_cnn_250k`, `ppo_lstm_250k`, `dqn_250k`, `dqn_nstep3_250k`, all rl-zoo Atari blocks scaled to 250k; see each file's header):
    - PPO, PPO-LSTM, DQN: 250k × 3 seeds each;
    - DQN 3-step: 3 seeds.
  - **T21 (early):** PPO with the target-only sparse reward, 250k × 3 seeds (`configs/ablation_sparse_ppo_cnn_250k.yaml`).
  - **T10/T11** DreamerV3:
    - `rlproj/envs/embodied_crafter.py` + `scripts/train_dreamer.py`: official DreamerV3 on CrafterTask via a wrapped `train_eval`. Upstream is unmodified for training; eval env 0 uses the train pool, env 1 the held-out pool.
    - `scripts/dreamer_results.py` converts its logs.
    - size1m, ratio 32, 100k: 3 seeds; ratio 64: 1 seed. All harness-scored at their latest checkpoint (T12, added later that night).
  - **T16 (preliminary):**
    - Patched `Agent.report` to emit per-horizon open-loop reward/continuation errors (`third_party/patches/dreamerv3-report-wm-horizon.patch`, recorded in PATCHES.md).
    - `scripts/wm_eval.py` evaluates a checkpoint on its replay buffers.
    - `plots/plot_wm_error.py`.
  - **T09** plots: `plot_learning_curves.py`, `plot_generalization.py`, `plot_ablation.py`, `plot_wm_error.py`, and `summarize_results.py` (summary table and §6 gate). matplotlib added to `.venv-sb3`.
- **Measurements:**
  - See *Preliminary results* at the top for success, gap, and RQ3.
  - Training speed: PPO 938–1,553 sps (mps + 8 subproc); PPO-LSTM 404–454 sps (mps; cpu was 123); DQN 168–210 sps (mps, 1 env; cpu was 64); DreamerV3 size1m r32 100k = 93 min wall (peak RSS 9.9 GB).
  - Wall-clock per 10k steps: PPO 6.4–10.7 s, PPO-LSTM 22–25 s, DQN 48–60 s, DreamerV3 ~9.3 min including in-loop eval.
  - **All provisional:** many jobs ran at once; the load avg reached ~100 when two DreamerV3 runs overlapped.
  - Learning observed:
    - PPO yes (4% → 62% place_table);
    - PPO-LSTM yes (→ 45%);
    - DQN partly (1 of 3 seeds clearly; 3-step variant yes on seed 0);
    - DreamerV3 no (world-model losses fall, policy at random level).
- **Decisions to review with the team:**
  - Eval uses **50 episodes per split** (PLAN said 20), because CIs at n=20 are very wide.
  - The DQN 3-step variant counts as "DQN try 2" (§4 allows 2–3 tries).
  - I started the sparse-reward ablation early.
  - I stopped a DreamerV3 ratio-64 run that overlapped another DreamerV3 run (oversubscription) and requeued it sequentially.
- **Issues / open items:**
  - DreamerV3 evaluation is not through the shared harness yet (T12). Its "final" numbers rest on about 20 in-loop episodes.
  - RQ3 uses replay buffers. The eval buffer mixes train and held-out worlds and has no split label. Proper T15 trajectories are still needed.
  - DreamerV3's `train_eval` saves checkpoints only every 30 min, so the latest checkpoint can lag the end of training (the seed-0 one is at ~96k of 100k).
  - Upstream `report()` bug noted in PATCHES.md (`mets.update(mets)`); left unchanged.
  - T13's recurrent-adapter test is now done: `tests/test_sb3_adapter.py` checks state carry-over, per-slot reset on `first`, and seeded sampling; DQN ε rate is checked too. 30 tests in total.
  - No timing numbers are fit to quote (rule 5).
- **Next:**
  - Review results.
  - Decide whether DreamerV3 should get a higher train ratio or a larger model, based on the ratio-64 run.
  - T12 adapter; T15 + T16 proper.
  - Re-time on an idle machine.
  - Stage 4 budget: PPO is cheap enough for 1M steps.

### 2026-11-04 — T05 — MacBook Pro M2 Max
- **Completed:** T05.
  - `scripts/bench_device.py` and `configs/stage0_bench_device.yaml`. SB3 PPO `CnnPolicy` with the rl-zoo `atari` hyperparameters (checked in `hyperparams/ppo.yml`): 8 envs, n_steps 128, 4 epochs, batch 256, lr 2.5e-4, clip 0.1, vf 0.5, ent 0.01. For timing I used constant lr/clip instead of the linear schedules and no frame stack.
  - Grid: {cpu, mps} × {DummyVecEnv, SubprocVecEnv} × 2 repeats, interleaved. 20,480 steps (20 iterations) per run, with the world cache warmed first.
  - A callback splits each iteration into rollout and update time, with `torch.mps.synchronize()` at each timestamp (MPS is async).
  - Outputs: `results/stage0/bench_device/{bench_device.csv, meta.json}`. Commit `24ccf5b`, clean. Total 471 s.
- **Measurements (provisional: load avg 3.4 at start, up to 7 during runs):**

  | Device / vec env | sps (mean of 2) | Rollout s / run | Update s / run |
  |---|---|---|---|
  | cpu / dummy | 292 | 17.0 | 53.1 |
  | cpu / subproc | 347 | 5.8 | 53.2 |
  | mps / dummy | 848 | 21.3 | 2.9 |
  | **mps / subproc** | **1,660** | 9.6 | 2.8 |

  - Repeats agree within 1%. The first MPS iteration costs ~0.6–1.4 s (warm-up).
  - On CPU the PPO update dominates: 2.66 s per iteration, i.e. 16 gradient steps (1,024 samples / batch 256 × 4 epochs) at ~166 ms each, with 8 torch threads. On MPS it is 0.14 s (~9 ms per step), **~19× faster**.
  - Rollout is slower on MPS than CPU: per-step inference on 8 observations has GPU-sync overhead.
  - Losses are identical across repeats on the same device (deterministic given the seed); CPU and MPS differ slightly, as expected.
  - Learning: n/a (timing only).
- **Decision:** PPO-CNN runs on **`device="mps"` with `SubprocVecEnv`**. At this throughput a 100k-step PPO run is ~1 min of training (eval overhead not included), well under the §5 guesses.
- **Issues / open items:**
  - With MPS, rollout is now ~75% of PPO wall-clock. More envs (e.g. 16) might amortize inference; try it in T07 if it matters.
  - DQN and RecurrentPPO have different batch shapes; benchmark the device again in T13/T14.
  - Re-time on an idle machine before quoting any of this.
- **Next:** T06 (eval harness), T07 (`train_sb3.py` + PPO config). T10 can start in parallel.

### 2026-11-04 — world cache — MacBook Pro M2 Max
- **Completed:** per-process world cache in `CrafterTask` (`_DeterministicCrafterEnv.reset`, `cache_worlds=True` by default), as proposed in the T04 entry.
  - The first reset on a world seed generates the world and stores a deep copy of the world state and player. Later resets restore a copy.
  - Objects' `world` pointers are remapped to the env's own `World`, which the renderers hold. `world.random` is copied once, so all objects still share it.
  - Recorded in `third_party/PATCHES.md`.
- **Verification:**
  - 2 new tests (18 total, all pass in both venvs, 27 s):
    - 500-step fingerprints with cache off vs cache miss vs hit vs second hit vs hit from another instance (4 seeds) are identical;
    - after restore, every object points at the env's World, shares `world.random`, and zombies/skeletons point at the env's player.
  - Re-ran T04 with the cache. `random.csv` and `random_episodes.csv` are **byte-identical** to the uncached run.
- **Measurements (provisional: load avg 3.3–4.5 from other apps):**
  - Reset: **~490 ms → ~1.1 ms** on a cache hit. The first visit to each seed still costs ~0.5 s, so warming all 50 train seeds takes ~25 s per process, once.
  - Env sps, random actions, warm cache (uncached T04 values in parentheses):

    | Procs | sps |
    |---|---|
    | 1 | **1,617** (280) |
    | 4 | **3,805** (311) |
    | 8 | **6,181** (351) |

  - Lockstep vector envs now scale, since resets no longer stall them.
  - Memory: 150 cached worlds ≈ 37 MB RSS per process (33 KB/world pickled).
  - T04 wall-clock 233 s → 133 s. The episode phase barely changed (38 → 32 s) because most of its world visits are first visits per worker.
  - `env_sps.csv` gained `warmup_s` and `warm_cache` columns. Config: `sps.warm_cache: true`.
- **Implication:** the env is no longer a bottleneck for model-free training (PPO's compute will dominate). The Stage 0 "< 300 sps" fallback no longer applies.
- **Next:** T05 (CPU vs MPS), T06 (eval harness). Re-time env sps on an idle machine before quoting it.

### 2026-11-04 — T04 — MacBook Pro M2 Max
- **Completed:** T04.
  - New code:
    - `scripts/random_baseline.py` and `configs/stage0_random.yaml`;
    - `rlproj/utils/config.py` (YAML via ruamel.yaml, a crafter dependency in both venvs);
    - `rlproj/utils/meta.py` (meta.json: git hash + dirty flag, config, hardware, packages, load averages, wall-clock);
    - `rlproj/eval/metrics.py` (`wilson_ci`, to be reused by T06).
  - Episodes are deterministic and don't depend on the worker count. Episode i uses world seed `pool[i % len(pool)]` and action RNG `default_rng([seed, split, i])`.
  - Outputs in `results/stage0/`:
    - `random.csv` (§7 eval.csv schema, one row per split × achievement-as-target);
    - `random_episodes.csv` (400 episodes, first-unlock step for all 22 achievements);
    - `env_sps.csv`;
    - `meta.json`.
  - Run: `.venv-sb3/bin/python scripts/random_baseline.py --config configs/stage0_random.yaml`. 233 s total. Made from commit `c7f6ea5` + uncommitted changes (`dirty: true` in meta.json).
- **Random baseline (200 episodes per split, 95% Wilson CI):**

  | Achievement | Train (0–49) | Held-out (10000–10099) | Paper random (§2) |
  |---|---|---|---|
  | collect_wood | 21.0% [15.9, 27.2] | 21.5% [16.4, 27.7] | 24.4% |
  | place_table | **2.0% [0.8, 5.0]** | **4.5% [2.4, 8.3]** | 4.4% |
  | make_wood_pickaxe | 0.0% [0.0, 1.9] | 0.0% [0.0, 1.9] | 0.3% |
  | collect_stone | 0.0% [0.0, 1.9] | 0.0% [0.0, 1.9] | 0.0% |

  - Others (train / held-out):
    - wake_up 96% / 94%;
    - collect_sapling 50% / 52%;
    - place_plant 48% / 48%;
    - collect_drink 5.5% / 10.5%;
    - eat_cow 0.5% / 0.5%.
  - Mean return 1.32 / 1.40.
  - Episode length: median 164 / 172 (p25–p75 149–186 / 154–192, max 282 / 371). **Every episode ended in death; none reached the 10k length limit.**
  - Consistent with the paper. Train vs held-out CIs overlap, so for a random policy the "gap" is noise.
- **Gate decision: target = `place_table`** (non-zero and ≤ 10% on both splits).
  - Week-1 criterion (b), §6: PPO place_table success on train must be ≥ max(2×2.0%, 2.0% + 10 pp) = **12%**, with its Wilson lower bound above **5.0%**.
- **Env throughput** (random actions, train pool; **provisional: load avg ≈ 3 from other apps**):

  | Procs | sps (incl. resets) | Notes |
  |---|---|---|
  | 1 | 280 | step() alone = **1,652 sps**; 121 resets at **0.494 s each** = 60 s of the 71 s |
  | 4 (AsyncVectorEnv) | 311 | startup 0.72 s (excluded) |
  | 8 (AsyncVectorEnv) | 351 | startup 0.77 s (excluded) |

  - **Reset (Python world generation, `crafter/worldgen.py`) is ~84% of env time for a random policy.** One reset costs as much as ~800 steps.
  - Vectorized envs barely help: they step in lockstep, so any env's 0.5 s reset stalls all of them. The Stage 0 fallback "< 300 sps → 4 subprocess envs" therefore does not work here; 4 procs give +11%.
  - Trained agents should survive longer, so they reset less often.
  - Not checked: whether SB3 `SubprocVecEnv` behaves the same. It should, since it is also lockstep.
- **Fix during T04:** `CrafterTask` `first_unlock` now uses `-1` (`NOT_UNLOCKED`) instead of `None`. gymnasium's AsyncVectorEnv crashed stacking mixed None/int infos (SB3 VecEnvs would not have). Added a regression test, which fails on the old code; 16/16 tests pass.
- **Issues / open items:**
  - **Possible speed-up (not done, needs a decision):** world seeds come from fixed pools (150 seeds), so `CrafterTask` could cache each seed's freshly generated world (map, objects, player, `world.random` state) and restore a copy on reset instead of regenerating. That would turn a 0.5 s reset into ~ms. It must keep the determinism tests passing.
  - **Eval noise:** the plan's 20 eval episodes per split give wide CIs. At p≈5%, the Wilson 95% CI with n=20 is ~[0.9%, 24%]. Consider more eval episodes in T06, or rely on pooling over the last eval points and seeds.
  - Re-time env sps on an idle M2 Max before quoting it.
- **Next:** decide on world caching; then T05 (CPU vs MPS) and T06 (eval harness).

### 2026-11-04 — T03 — MacBook Pro M2 Max
- **Completed:** T03.
  - `rlproj/envs/crafter_task.py`: `CrafterTask` (gymnasium env), `TRAIN_SEEDS` (0–49), `HELDOUT_SEEDS` (10000–10099), and `make_env(cfg, split, seed)`.
  - `target` defaults to `place_table`. `reward_mode` is `crafter` or `sparse` (sparse terminates on the target's first unlock).
  - Each reset draws a world seed from the pool using gymnasium's `np_random`; `options={"world_seed": s}` forces one.
  - `info` adds `world_seed`, `episode_step`, `success`, `first_unlock` (collect_wood, place_table, make_wood_pickaxe, plus the target), and `crafter_reward`.
  - Death → `terminated`; the length limit → `truncated`.
  - Tests: `tests/test_crafter_task.py`, 15 stdlib-`unittest` tests (no pytest). Run with `.venv-sb3/bin/python -m unittest discover -s tests -t .`. **All pass, 37 s.**
  - What the tests cover:
    - same seed → identical first frame and 100-step trajectory;
    - a 500-step trajectory with other envs alive;
    - episode history doesn't matter;
    - identical across processes with PYTHONHASHSEED=0 and 12345;
    - 20 seeds → 20 distinct maps;
    - pool sampling is reproducible and stays in the pool; train and held-out pools are disjoint;
    - reward modes (unlock faked by patching Crafter's step), truncation, gymnasium `check_env`.
  - SB3 `PPO("CnnPolicy")` trains 256 steps on `make_vec_env(make_env)` without errors. SB3 transposes the obs to (3,64,64) itself.
- **Found and fixed (key result):**
  - **Crafter 1.8.3 is not deterministic given seed + actions.** `Env._balance_object` picks the creature to despawn by indexing a list built from a per-chunk `set` (`crafter/engine.py` `World._chunks`), and set order follows memory addresses.
  - Two envs with the same seed diverged within the same process at steps 50, 125, and 143 (seeds 0, 3, 7). Cross-process runs happened to match.
  - Fix: `_DeterministicCrafterEnv` sorts the chunk's objects by position before Crafter's unchanged random pick, so the distribution is the same. After the fix: 4 seeds × full episodes, no divergence. Recorded in `third_party/PATCHES.md` (no third-party files edited).
  - `info["player_pos"]` aliased Crafter's live array across steps (`check_env` caught it). It is now copied.
- **Measurements (rough; machine not idle):**
  - `reset()` takes **~0.52 s** (Python world generation).
  - Stepping: ~260 sps, 1 process, random actions.
  - Random-action episodes ended by death after ~150–260 steps in the 4 seeds checked. So for a random policy, reset is roughly a third of wall-clock. T04 should report sps both with and without resets.
  - Learning: n/a.
- **Follow-up (same day):**
  - Installed gymnasium 1.4.0 (+ farama-notifications 0.0.6) into `.venv-dreamer`; numpy stays 1.26.4. Updated `requirements-dreamer.txt` and the lock.
  - The 15 tests pass in `.venv-dreamer` (39 s).
  - The same 500-step trajectory fingerprints (seeds 0, 7, 10000) match exactly across `.venv-sb3` (numpy 2.4.6) and `.venv-dreamer` (numpy 1.26.4), so training in one venv and evaluating in the other sees the same worlds.
- **Issues / open items:**
  - Reset cost may matter for eval: 40 episodes × 0.5 s = 20 s per checkpoint, which is small next to the stepping cost.
- **Next:** T04 (random baseline + sps on an idle machine), T05, T06.

### 2026-11-04 — T01/T02 — MacBook Pro M2 Max
- **Completed:**
  - **T01** `.venv-sb3` from `/opt/homebrew/bin/python3.11`: torch 2.15.0, stable-baselines3 2.9.2, sb3-contrib 2.9.2, crafter 1.8.3, gymnasium 1.4.0, numpy 2.4.6. Files: `requirements-sb3.txt` (top-level pins) and `requirements-sb3.lock` (`pip freeze`, 20 packages).
  - **T02** `third_party/dreamerv3` submodule pinned at `e01491f` (2026-10-03). `.venv-dreamer` from python3.11: jax/jaxlib 0.4.33 (CPU), numpy 1.26.4, optax 0.2.5, chex 0.1.90, ninjax 3.6.3, elements 3.22.4, portal 3.8.3, granular 0.24.2, scope 0.8.1, crafter 1.8.3. Files: `requirements-dreamer.txt`, `requirements-dreamer.lock` (94 packages), and `third_party/PATCHES.md` (no patches yet).
  - Changes from upstream `requirements.txt`: `jax[cuda12]` → CPU `jax`+`jaxlib==0.4.33`. Dropped `nvidia-cuda-nvcc-cu12`, `ale_py`, `autorom`, `ipdb`. Added `crafter` and `cloudpickle`.
- **Smoke tests:**
  - `.venv-sb3`: all imports load. `torch.backends.mps.is_available()` = True and a conv runs on MPS. `crafter.Env(seed=0)` gives a (64,64,3) uint8 obs and 17 actions. PPO (1024 steps) and RecurrentPPO (256 steps) train on CartPole on CPU without errors.
  - `.venv-dreamer`: `jax.devices()` = `[CpuDevice(id=0)]`.
  - DreamerV3 debug run: `python dreamerv3/main.py --configs crafter debug --jax.platform cpu --run.steps 2000 --logdir runs/stage0/dreamer_debug`. Exit 0, no warnings, wrote `metrics.jsonl`, `scores.jsonl`, and a checkpoint. Console log copied to `logs/t02_dreamer_debug_crafter_cpu.log`.
- **Measurements (rough; machine not idle, so not for the cost table):**
  - Crafter raw env, 1 process, random actions, 2000 steps: **~300 sps**, measured while the Dreamer pip install was running. Proper benchmark is T04.
  - Dreamer debug run (11,735-param debug net, 4 envs, train_ratio 8): **62 s wall-clock** for ~2k env steps, including XLA compile. Peak RSS 2.4 GB. `fps/policy` 45–57, `fps/train` 330–455.
  - Learning: **not expected and not observed.** The debug net is a smoke test only. `loss/image` went 1684 → 1588; `loss/rew` (1.61) and `loss/con` (0.90) stayed flat.
- **Issues / open items:**
  - Crafter 1.8.3 uses the old gym API: `reset()` returns obs only and `step()` returns a 4-tuple. T03's `CrafterTask` must adapt it to gymnasium for SB3.
  - Random-action Crafter at ~300 sps is right at the Stage 0 "< 300 sps → 4 subprocess envs" line. Re-measure on an idle machine in T04.
  - `.venv-sb3` has no matplotlib or pandas yet. T09 (plots) needs them; add them to `requirements-sb3.txt` then.
  - `git submodule add` staged `.gitmodules` and `third_party/dreamerv3`. Nothing is committed.
- **Next:** T03 (`CrafterTask` + determinism test). T05 and T10 can run alongside it.

### 2026-11-04 — T00 — MacBook Pro M2 Max
- **Completed:** T00 machine check; filled the M2 Max table in §1.
- **Measurements:**
  - Hardware: Mac14,5, Apple M2 Max, 12 CPU cores (8P + 4E), **30-core GPU** (Metal 4), 32 GB RAM, 533 GB disk free, macOS 26.6.2 (25G83).
  - Raw output: `sw_vers` → 26.6.2 / 25G83; `sysctl` → `Apple M2 Max`, 12, 8, 4, 34359738368; `df -h ~` → 926Gi size, 364Gi used, 533Gi avail, 41%.
  - `/opt/homebrew/bin` has only `python3.14`. `which` → git `/usr/bin/git`; cmake, ffmpeg, uv not found. `python3.11` → command not found.
  - No env sps or training numbers yet.
- **Issues / open items:**
  - **No Python 3.11 on this machine at first.** Found: Anaconda base 3.13.5 (first on PATH as `python3`, with torch 2.9.1, MPS True), Homebrew 3.14.6, python.org 3.12.2, conda env `usc` 3.12.14, system 3.9.6. **Resolved:** ran `brew install python@3.11` → 3.11.18 at `/opt/homebrew/bin/python3.11` (matches CONTRIBUTING.md and the iMac). Default `python3` is unchanged (still Anaconda).
  - Anaconda shadows `python3`, so venvs must be created with an explicit interpreter path, never bare `python3`.
  - Background load at check time: load avg ≈ 2.3–2.5, 5.6 GB swap in use. Close other apps before T04/T05 timing runs (CONTRIBUTING.md rule 5).
- **Next:** T01 and T02 in parallel, both created from `/opt/homebrew/bin/python3.11`.

### 2026-11-04 — planning — iMac M1
- **Completed:**
  - Machine check of the iMac (§1).
  - Feasibility research from READMEs, source, and issues (§2).
  - Staged plan, `git init`, `.gitignore`, PLAN.md, CONTRIBUTING.md.
- **Measurements:** none yet. All §5 numbers are guesses.
- **Issues / open items:**
  - The M2 Max has not been inspected (T00).
  - Official DreamerV3 pins `jax[cuda12]`, so the CPU-jax install on macOS is unverified.
  - Crafter seed forcing touches private attributes (needs the determinism test).
  - No published Apple Silicon DreamerV3 speeds exist.
- **Sources:**
  - github.com/danijar/crafter, github.com/danijar/dreamerv3 (agent.py, rssm.py, configs.yaml, requirements.txt, embodied/envs/crafter.py)
  - github.com/Eclectic-Sheep/sheeprl (incl. issue #336), github.com/NM512/dreamerv3-torch, github.com/NM512/r2dreamer
  - github.com/mikelma/craftium (incl. issues #19, #32), minigrid.farama.org
  - github.com/vwxyzjn/cleanrl, stable-baselines3.readthedocs.io, sb3-contrib.readthedocs.io, github.com/DLR-RM/rl-baselines3-zoo
  - arXiv 2109.06780 (Crafter)
- **Next:** move the repo to the M2 Max and start Stage 0 (T00 → T01/T02 → T03).
