# Extension study at a glance: Reliability-Gated Self-Imitation (RG-SI)

> Short version (updated 2026-12-17: SI and RG-SI now have 3 seeds at 250k steps; new all-achievement evaluation and analysis of learning with fewer steps), English counterpart of [extension_research_doc_brief.md](extension_research_doc_brief.md). The full version (design rationale, Algorithm 1, actual code, all figures) is [extension_research_doc_en.md](extension_research_doc_en.md).
> All numbers come from [summary_table.md](../../results/analysis/extension/summary_table.md) and the raw evaluation files.

## 0. Read this first: the task and the metrics

- **Environment.** Crafter (version 1.8.3) is a 2D Minecraft-like survival game. At every step the agent picks one of 17 actions, such as moving, collecting, placing or crafting.
- **Task.** Place a crafting table (place_table). The agent first collects wood from trees, then uses two pieces of wood to place a table on open ground.
- **Reward (standard setting).** Crafter's original reward. The game has 22 achievements (collect wood, place table, drink water, make a wood sword, …). The first time an achievement is completed in an episode gives +1, and health changes give ±0.1. Placing a table does not end the episode.
- **Success rate.** On 50 maps not seen in training, one episode per map, the share of episodes in which a table was placed at least once.
- **Checkpoint.** During training the model is saved and evaluated as above every 10k steps; each of these is one checkpoint.
- **Steps.**
  - Steps count real interactions between the agent and the environment.
  - "20k–100k steps" pools the 9 checkpoints at 20k, 30k, …, 100k steps.
  - "End of training" pools the checkpoints at 240k and 250k steps.
- **Methods.**
  - DreamerV3 is a model-based method. It first learns a world model from real experience: a neural network that predicts the next observation and the reward. It then trains its policy network (actor) on trajectories simulated by the world model. The DreamerV3 paper calls this imagination.
  - We use two sizes: DreamerV3-12M (about 10.5M parameters) and DreamerV3-1M (about 0.7M parameters).
  - PPO is a model-free method that learns directly from real interaction. It serves as a background reference for learning speed and overall performance.
- **Seed (random seed).**
  - One seed is one independent training run from scratch: same method and configuration, different random seed.
  - "3 seeds" means three independent runs, used to check that a result is not a fluke.
- **Evaluation maps.** Training uses 50 maps and evaluation another fixed 50. Every method, every seed and every checkpoint uses the same 50 evaluation maps, one episode each.
- **Pooling.**
  - All relevant episodes are put together, and the number with a placed table is divided by the total.
  - For example, DreamerV3-12M's 9.3% at 20k–100k steps is the share of 3 seeds × 9 checkpoints × 50 maps = 1,350 episodes.
  - Each seed contributes the same number of episodes, so this also equals the mean of the three per-seed rates.
- **Brackets.**
  - Brackets give 95% confidence intervals (Wilson intervals) over the pooled episodes.
  - If two methods' intervals do not overlap, the difference is unlikely to be chance from the limited number of evaluation episodes.
- The number of episodes behind each figure is listed in the appendix table at the end.
- **Figure conventions.**
  - Each model keeps one colour: DreamerV3-12M dark blue, DreamerV3-1M light blue.
  - The original is dashed, + RG-SI is solid, and SI (self-imitation with the weight fixed at 1) is dash-dot. In bar charts the original is a hatched hollow bar, SI a dotted light bar and RG-SI a filled bar.
  - Model-free methods are solid: PPO dark grey, PPO-LSTM green, DQN (3-step) amber.
  - Exception: figure 1 only recaps the algorithms of the main project and involves no before/after comparison, so all of its lines are solid, one colour per algorithm.
- **Notation** (as in the DreamerV3 paper):

  | Symbol | Meaning |
  |---|---|
  | x_t | Observation |
  | a_t | Action |
  | r_t | Reward |
  | s_t = (h_t, z_t) | Model state |
  | r̂_t | Reward head's prediction |
  | π_θ | Actor |
  | v_ψ | Critic |
  | S | Return scale of the original algorithm |

## 1. Conclusion in one sentence

We gave the DreamerV3 actor a new training signal: besides practising on simulated trajectories, it directly imitates its own actions **in the real game** that turned out better than expected. With it:

- **DreamerV3-12M.** Early in training (20k–100k steps), the share of episodes on unseen maps in which a table is placed rises from **9.3% to 24.0%**, matching PPO's 24.8% over the same period.
- **DreamerV3-12M at the end of training** (240k–250k steps): **58.0% → 64.0%**, no drop. The overall score over all 22 achievements (Crafter score) rises from 3.67 to 6.22, above PPO's 4.99.
- **DreamerV3-1M.** At 240k–250k steps, the share of episodes in which a table is placed rises from **1.7% to 28.7%**. The small model, which previously barely learned to place a table, now learns it.

All results come from 3 independent runs (3 seeds) per method.

This also answers the proposal's expectation that DreamerV3 learns with fewer steps: **it does so when its world model can already predict the reward of the target behaviour**. Under the standard reward this fails for the first ~100k steps, and RG-SI covers that period (section 4.6).

## 2. The problem we observed

**What the base study showed.** The main project compared 5 methods under the standard reward, each with 3 seeds and 500k training steps (figure 1):
- **model-free**: PPO, PPO-LSTM (PPO with memory), DQN (3-step);
- **model-based**: the original DreamerV3-12M and DreamerV3-1M.

![Figure 1](../../figures/extension/brief/figB0_standard_recap.png)

*Figure 1: The main project's standard-reward experiment (all algorithms, 3 seeds pooled). One colour per algorithm, all lines solid; all DreamerV3 runs are the original algorithm. PPO-LSTM and DQN (3-step) were run on a different machine.*
- *(a) Place-table success over training.*
- *(b) Success early in training at 20k–100k steps (outlined bars) and at the end of training at 490k–500k steps (filled bars).*
- *(c) Among episodes that collected wood, the share that also placed a table; the horizontal dotted line is an untrained random policy.*

Figure 1 shows three things:

- **At the end of training, DreamerV3-12M places tables as well as PPO.** At 490k–500k steps, DreamerV3-12M reaches 77%, PPO 75%, PPO-LSTM 58% and DQN (3-step) 53% (filled bars in figure 1b).
- **But early on, DreamerV3-12M is clearly behind.**
  - At 20k–100k steps, DreamerV3-12M reaches only 9.3%, against 24.8% for PPO and 21.0% for PPO-LSTM (outlined bars in figure 1b).
  - DQN (3-step) is also low early (0.7%), for a different reason: its share of random actions decreases linearly from 100% to 5% only over the first 100k steps (20% of the 500k-step training), so its early actions are close to random.
- **DreamerV3-1M never learns the task within 500k steps** (3% at 490k–500k steps).

**The early behaviour in detail.** Early in training, the original DreamerV3-12M almost never places a table, **even in episodes where it has already collected wood** (figure 1c).
- At 20k–60k steps, among episodes that collected wood, only **1%** also placed a table.
- For comparison, an untrained random policy does so in about 16% of such episodes, and PPO in 42%.

**Why this happens.** The DreamerV3 actor learns only from trajectories simulated by its world model, and the rewards in those trajectories come from the part of the world model that predicts rewards (the reward head).
- Placing a table consumes wood, and the world model learns this quickly: after placing, the wood is gone.
- But the reward head learns "placing a table gives +1" only at about 100k steps.

In the simulation, placing a table therefore looks like a loss with no gain, and the actor learns not to do it. In reality, the game records already contain episodes in which the agent happened to place a table and received +1.

**Research question.** When the rewards predicted by the world model are lower than the rewards actually received, can the actor learn directly from these real successes and so learn the right action sooner?

## 3. Method: Reliability-Gated Self-Imitation (RG-SI)

The method has two parts; the orange part ④ in figure 2 is new.

**Part 1: self-imitation (SI).** The actor imitates its own actions in the real game that turned out better than expected.

1. **Reuse repval's returns.**
   - DreamerV3 stores real game records in a replay buffer.
   - The original algorithm already has a loss called **repval** (replay value loss). On these real records, it computes from the real rewards the discounted λ-return after each step, written R^rep_t, and uses it to train the critic v_ψ, the network that judges how good a state is.
   - In the official code, this return bootstraps with the simulated return R^λ_t from that state.
   - RG-SI reuses R^rep_t directly, with no extra computation.
2. **Compare with what was expected.** The critic also gives the expected value v_ψ(s_t) of that state. If R^rep_t > v_ψ(s_t), the action a_t actually taken at that step turned out better than expected.
3. **Imitate only the better-than-expected actions.**
   - The self-imitation advantage is A⁺_t = max(R^rep_t − v_ψ(s_t), 0) / max(1, S). Dividing by max(1, S) puts it on the same scale as the original actor loss.
   - The new loss is −A⁺_t · log π_θ(a_t | s_t). It raises the actor's probability of choosing a_t again in the same state, in proportion to how much better than expected the outcome was. Actions whose outcome was worse than expected are not imitated.
   - This form comes from Self-Imitation Learning (Oh et al. 2018).

**Part 2: weighting by how accurate the reward head is (the reliability gate).**

1. At every training step, take all steps in the batch of real records that received an achievement reward, E = {t : |r_t| > 0.5}. The ±0.1 health changes are not counted.
2. At each such step compute |r̂_t − r_t|, cap it at 1, and average; this is the weight g. If the batch has no such step, g = 1.
3. Multiply the self-imitation loss by g, giving L_SI = −g · mean_t [A⁺_t · log π_θ(a_t | s_t)].
   - The less accurate the reward head, the larger g, and the more the actor relies on real experience.
   - Once the reward head is accurate, g becomes small and the actor returns mainly to learning from simulated trajectories.

**What changes.**
- Only the actor's training objective changes. The world model, the critic and data sampling are unchanged.
- Training time rises by about 15%.
- Pseudocode and the actual code are in sections 2.4–2.5 of the full version.

![Figure 2](../../figures/extension/final/fig2b_dreamerv3_rgsi.png)

*Figure 2: DreamerV3 with RG-SI. The slate-blue parts ①②③ are the original training procedure: interact with the environment, train the world model, train the actor and critic on simulated trajectories. The orange part ④ is new.*
- *The inputs to ④ branch off the replay sequences used by the original repval and pass no gradient.*
- *The dashed orange line only reads the reward head's prediction.*
- *The thick orange line is the only new gradient, and it updates only the actor π_θ.*
- *The original counterpart is `fig2a_dreamerv3_original.png`.*

**Compared methods:**
- **Original DreamerV3**: the main comparison, run on the same machine with the same configuration as the new runs.
- **SI**: self-imitation only, with the weight fixed at 1, independent of how accurate the reward head is. It tests whether weighting by the reward head's accuracy helps.
- **PPO**: a background reference for learning speed and overall performance.
- All new runs train to 250k steps with 3 seeds. 12M + RG-SI seeds 1 and 2 were first trained to 150k steps and then resumed to 250k with the same configuration from the automatically saved training state; their 0–150k evaluations are identical before and after the resume (section 3 of the full version).

## 4. Results

### 4.1 Place-table success (figure 3, table 1)

![Figure 3](../../figures/extension/brief/figB1_main_results.png)

*Figure 3: Each model keeps one colour: the original is dashed and + RG-SI is solid; the solid grey line is PPO.*
- *(a)(c) Place-table success over training, 3 seeds pooled.*
- *(b)(d) Success in the time window each result uses. Each dot is one seed; each bar pools the 3 seeds (hatched for the original, filled for + RG-SI); vertical lines are 95% confidence intervals.*

- **DreamerV3-12M, 20k–100k steps** (figure 3b).
  - The original's 3 seeds reach 12.9%, 14.9% and 0.2%; with RG-SI they reach 24.7%, 20.9% and 26.4%. Every RG-SI seed is above every original seed.
  - The first step at which success reaches 20% at two consecutive checkpoints is 70k, 80k and 130k for the original, and 40k, 60k and 40k with RG-SI.
- **DreamerV3-1M, 240k–250k steps** (figure 3d).
  - The original's 3 seeds reach 0%, 1% and 4%; with RG-SI they reach 29%, 33% and 24%.
  - No original seed reaches 20% at two consecutive checkpoints within 250k steps. With RG-SI the 3 seeds do so at 140k, 110k and 180k steps.
- **DreamerV3-12M late in training.**
  - At 240k–250k steps, the original's 3 seeds reach 63%, 48% and 63%; with RG-SI they reach 64%, 65% and 63%. Pooled, 58.0% vs 64.0% with overlapping intervals, so what we can say is "no drop, and very consistent across the 3 seeds".
  - The first step at which success reaches 50% at two consecutive checkpoints moves from 220k, 200k and 210k to 160k, 190k and 190k.

**Table 1: Key metrics**

| Method | Independent runs (seeds) | First step with success ≥ 20% at two consecutive checkpoints (per seed) | Success, 20k–100k steps | 20k–60k steps: share of episodes with wood that placed a table | Success, 240k–250k steps |
|---|---|---|---|---|---|
| PPO (background reference) | 3 | 60k / 60k / 30k | 24.8% [23–27] | 42% | 54.7% [49–60] |
| DreamerV3-12M (original) | 3 | 70k / 80k / 130k | 9.3% [8–11] | 1% | 58.0% [52–63] |
| 12M + SI | 3 | 60k / 60k / 30k | 23.9% [22–26] | 41% | 49.3% [44–55] |
| **12M + RG-SI** | 3 | **40k / 60k / 40k** | **24.0% [22–26]** | **37%** | **64.0% [58–69]** |
| DreamerV3-1M (original) | 3 | Not reached by 250k in any seed | 2.6% [2–4] | 15% | 1.7% [1–4] |
| 1M + SI | 3 | 200k / 110k / 100k | 9.5% [8–11] | 24% | 24.7% [20–30] |
| **1M + RG-SI** | 3 | **140k / 110k / 180k** | **12.7% [11–15]** | **33%** | **28.7% [24–34]** |

*Table notes.*
- *All percentages pool episodes over 3 seeds and several checkpoints; the appendix table lists the number of episodes behind each cell. Per-seed values: [per_seed_table.md](../../results/analysis/extension/per_seed_table.md).*

### 4.2 Why it works (figure 4)

![Figure 4](../../figures/extension/brief/figB2_mechanism_loop.png)

*Figure 4: From left to right: the agent's actual behaviour, the actor's choice probability, the number of successes in the real records, and the reward head's prediction. (a) uses 3 seeds; (b)–(d) use one run per method: the original is a separate independent run, R24, and RG-SI is seed 0.*

- **(a) Does the agent place a table after collecting wood?** At 20k–60k steps, among episodes that collected wood, the share that placed a table rises from 1% to 37% (PPO: 42%).
- **(b) The actor's probability of choosing "place table".** We picked 64 moments from the game records at which the agent actually placed a table right afterwards, and read the actor's probability of choosing "place table" at those moments.
  - The original gives only 0.0008 at 40k–60k steps, about 1/70 of choosing at random among 17 actions (1/17 ≈ 0.059). The actor is actively suppressing this action. This was measured on one run of the original model (R24).
  - With RG-SI it is about 0.03.
- **(c) More successes pile up in the real records.** At 40k–60k steps, the replay buffer holds 4–6 times as many real table placements as the original's.
- **(d) The reward head learns "placing a table gives +1" sooner.**
  - On the same set of real placements, at 80k steps the reward head predicts 0.44 (original: 0.11).
  - The share of placements predicted above 0.5 is 42% (original: 6%).
  - Overall, it learns about 20k steps earlier than the original.

Together these four steps form a chain: the actor stops suppressing table placement → it places tables more often in the real game → the replay buffer holds more successes → the reward head learns the reward sooner.

Note that RG-SI does not make the simulated trajectories correct. At 20k–60k steps, in 59%–72% of states, the simulation still rates placing a table below the actor's average choice (figure 3d of the full version). The actor stops avoiding table placement because the new real-experience signal offsets the wrong signal from the simulation, not because the simulation has been fixed.

### 4.3 How the weight g changes, and whether it is needed ([figure 5 of the full version](../../figures/extension/final/fig5_gate_ablation.png))

- **DreamerV3-12M.** g is 0.97 at the start of training, falls to 0.41 at 40k steps and to 0.21 at 240k steps (mean of 3 seeds, which nearly coincide).
- **DreamerV3-1M.** Its reward head stays fairly inaccurate, so g is still 0.43 at 240k steps; 1M keeps relying more on real experience throughout.
- **A flaw.**
  - For 12M, g has already fallen to about 0.6 at 20k steps, when the reward head still predicts only 0.05 for placing a table.
  - The reason is that g is the mean error over all achievement rewards, so it is dominated by frequent rewards such as waking up and collecting saplings, and is insensitive to a rare reward like placing a table.
- **Comparison with SI, whose weight is fixed at 1** (3 seeds per method).
  - **Equally effective early.** For 12M at 20k–100k steps, SI reaches 23.9% and RG-SI 24.0%. Self-imitation itself removes the avoidance.
  - **12M at the end of training SI is lower.** At 240k–250k steps SI reaches 49.3% [44–55] and RG-SI 64.0% [58–69]; per seed 47%, 38%, 63% vs 64%, 65%, 63%. Two SI seeds are clearly lower and one matches RG-SI. The seeds vary widely, so this is moderate evidence: the gate very likely helps 12M late in training, mainly by making the outcome more stable.
  - **The direct reason SI is lower is that fewer episodes collect wood** (72% vs 88% for RG-SI); among episodes with wood, the share that places a table is similar for all three (about 70%).
  - **1M.** RG-SI is slightly better early (12.7% vs 9.5% at 20k–100k steps; every RG-SI seed is above every SI seed), and the two are close at the end of training (28.7% vs 24.7%, intervals overlap).

### 4.4 Other achievements (figure 6 of the full version)

The new loss is not specific to tables: any action whose real outcome was better than expected gets imitated. Figure 6 of the full version shows three achievements:

- **Placing a sapling** (place_plant, consumes one sapling).
  - The original 12M drops to 17% at 20k steps, and the original 1M drops to 10% at 40k steps. This is the same kind of drop as for placing a table.
  - With RG-SI there is no such drop.
- **Making a wood sword** (make_wood_sword, consumes wood next to a table). 12M with RG-SI reaches 20% at 240k–250k steps; the original stays close to 0% within 250k steps, and PPO reaches 6%.
- **Drinking water** (collect_drink, consumes nothing; used as a control).
  - 12M shows no consistent direction, and at the end of training the two are the same (77% vs 78%).
  - 1M with RG-SI is slightly higher from about 80k steps.
  - The claim that only resource-consuming actions are affected therefore holds for 12M but not fully for 1M.

### 4.5 All-achievement evaluation ([figure 7](../../figures/extension/final/fig7_all_achievements.png) and [figure 8](../../figures/extension/final/fig8_achievement_breakdown.png) of the full version)

Under the standard reward, the 22 achievements form a tech tree (collect wood → place a table → make a wood pickaxe or sword → …), and each gives +1 the first time it is unlocked. Placing a table is one milestone in it: the sooner it is learned, the sooner later achievements can appear. We therefore also look at overall performance across all achievements (all 100 evaluation maps, 3 seeds per method):

| Method | Crafter score, mean of curve 0–250k | Crafter score, end | Collect wood, end | Place table, end | Wood pickaxe / sword, end |
|---|---|---|---|---|---|
| PPO | 3.60 ± 0.11 | 4.99 | 80% | 56% | 15% / 6% |
| DreamerV3-12M (original) | 2.92 ± 0.20 | 3.67 | 84% | 58% | 0% / 0% |
| 12M + SI | 4.01 ± 0.41 | 5.79 | 82% | 60% | 16% / 14% |
| **12M + RG-SI** | **4.11 ± 0.29** | **6.22** | **91%** | **72%** | **22% / 20%** |
| DreamerV3-1M (original) | 1.92 ± 0.11 | 2.38 | 42% | 1% | 0% / 0% |
| **1M + RG-SI** | 2.98 ± 0.20 | 4.33 | 62% | 33% | 7% / 6% |

*The Crafter score is the official summary score of the Crafter paper (a geometric mean of the 22 achievement success rates), so any achievement at 0 pulls it down markedly. "Mean of curve" averages each seed's score over all checkpoints from 0 to 250k, then gives the mean ± SD over 3 seeds; it reflects both how fast and how well the agent learns. "End" is 240k–250k steps. These numbers include the training maps, so place-table rates are higher than the held-out-only numbers above. Data: [composite_table.md](../../results/analysis/extension/composite_table.md).*

- **The original 12M's tech tree stops at the table.** It places tables about as often as PPO but never makes a wood pickaxe or sword within 250k steps, so its overall score is below PPO's.
- **With RG-SI, 12M overtakes PPO on overall performance.** Every seed's curve mean (4.04, 4.43, 3.86) is above every original and PPO seed; wood pickaxe and sword reach about 20%. Learning the table earlier leaves more time for what follows.
- **The gate matters little for the overall score.** SI and RG-SI are close; the gate mainly affects collecting wood and placing tables.
- **Early learning.** The achievements on which the original 12M lags early are placing a table, placing a sapling, and making a wood pickaxe or sword, all of which consume resources; collecting saplings, waking up, drinking and fighting zombies are not slower than PPO. RG-SI brings the lagging achievements to PPO's level.

### 4.6 Does DreamerV3 learn with fewer steps? ([figure 9 of the full version](../../figures/extension/final/fig9_steps_to_learn.png))

The proposal and the presentation both stated that DreamerV3 should learn with fewer real environment steps. We compare the steps at which each seed's place-table success reaches 20% and 50% at two consecutive checkpoints (data: [steps_to_threshold.md](../../results/analysis/extension/steps_to_threshold.md)):

| Reward | Method | Steps to 20% (per seed) | Steps to 50% (per seed) |
|---|---|---|---|
| Sparse (table only) | PPO | 60k / 30k / 40k | 90k / 70k / 90k |
| Sparse | **DreamerV3-12M** | **30k / 20k / 30k** | **60k / 50k / 40k** |
| Standard | PPO | 60k / 60k / 30k | 180k / not reached / 240k |
| Standard | DreamerV3-12M (original) | 70k / 80k / 130k | 220k / 200k / 210k |
| Standard | **12M + RG-SI** | **40k / 60k / 40k** | **160k / 190k / 190k** |

- **With the sparse reward, DreamerV3-12M is fastest**, needing about half PPO's steps to reach 50%.
- **With the standard reward, the original starts later than PPO but then catches up fast**; all 3 seeds reach 50% by 220k steps.
- **With RG-SI it starts as early as PPO and reaches 50% first.**
- **Explanation.** DreamerV3 saves steps by reusing each real step many times and practising in imagination, which amplifies whatever signal the world model gives. When the world model can predict the target reward (the sparse reward; or drinking under the standard reward, where DreamerV3 reaches 50% at 60k steps and PPO at 160k), it amplifies a correct signal. When the target reward is rare and its cost easy to predict (the table early under the standard reward), it amplifies a wrong one. RG-SI lets the actor learn directly from real successes during that period and restores the advantage.
- **Limits.** Fewer steps is not less compute: in the main project's T40, in the time DreamerV3-12M trained for 500k steps PPO trained for about 11.18M steps and ended higher. 1M with RG-SI is still slower than PPO.

## 5. How far the evidence goes

**Verified (3 seeds)**
1. **Early in training, the original DreamerV3-12M does avoid placing tables.**
   - Behaviour: at 20k–60k steps, among episodes that collected wood, only 1% placed a table, below the random policy's ~16%.
   - Inside the actor: at real moments right before a table was placed, the actor chooses this action with only 1/70 of the random probability. This was measured on a single run of the original model (R24).
2. **RG-SI raises 12M's success at 20k–100k steps from 9.3% to 24.0%.** The two intervals do not overlap, and all 3 seeds reach 20% earlier (table 1, figure 3b).
3. **12M does not get worse late in training**: 64.0% vs 58.0%, with all 3 seeds at 63%–65%.
4. **RG-SI raises 1M's success at 240k–250k steps from 1.7% to 28.7%.** The two intervals do not overlap, and all 3 seeds learn the task (figure 3d).
5. **Overall performance rises**: every seed's Crafter score curve mean for 12M + RG-SI is above every original and PPO seed.
6. **Self-imitation itself drives the early effect**: fixed-weight SI is as effective as RG-SI early.
7. **The weight g falls as the reward head becomes more accurate, and more slowly for 1M than for 12M** (figure 5c of the full version).

**Moderate or weak evidence**
1. **The gate helps.** For 12M, 2 of 3 SI seeds are lower late in training, but the seeds vary widely; for 1M the difference is small.
2. **The four-step chain in section 4.2.** Figure 4b–d uses one run per method, and the actor measurement imagines only one step ahead.
3. **The effect extends to other actions that consume resources and whose reward is rare.** We see it for placing saplings and making wood swords and pickaxes, but only in Crafter.
4. **Beyond 250k steps.** Not trained to 500k steps.

**Future work and possible applications (speculative, not backed by experiments)**
- **Better g.** Compute the error separately for each reward type, so that g responds to rare rewards.
- **More runs.** More seeds for SI and RG-SI to settle the gate's role; training to 500k steps; repeated mechanism measurements.
- **Compare with other fixes.** For example, give the reward head more training weight on rare rewards, or replay rare-reward records more often. These change the world model, while RG-SI changes the actor, so they may be complementary.
- **Possible use cases.** RG-SI may suit tasks where real interaction is expensive, successes are rare, and "what an action costs" is easy to predict while "what it yields" is hard. For example:
  - robotic assembly, where an occasional success should be used immediately;
  - reusing a trained world model for a new task with a different reward;
  - multi-step decisions that require investing resources before any return, such as production scheduling;
  - settings where only a small world model can be deployed.

## Appendix: how many episodes each number uses

All evaluations use the same 50 evaluation maps, one episode per map per checkpoint, i.e. 50 episodes per seed per checkpoint.

| Metric | Episodes per seed | Total after pooling |
|---|---|---|
| Success, 20k–100k steps | 9 checkpoints (20k, 30k, …, 100k) × 50 = 450 episodes | 3 seeds: 1,350 episodes |
| 20k–60k steps: share of episodes with wood that placed a table | 5 checkpoints × 50 = 250 episodes, counting only those that collected wood | 750 episodes over 3 seeds, of which those with wood: PPO 367, DreamerV3-12M 319, 12M + SI 358, 12M + RG-SI 371, DreamerV3-1M 169, 1M + SI 235, 1M + RG-SI 251 |
| Success, 240k–250k steps | 2 checkpoints (240k, 250k) × 50 = 100 episodes | 3 seeds: 300 episodes |
| Overall measures in section 4.5 | All 100 evaluation maps, 100 episodes per checkpoint | Early: 3 seeds × 9 × 100 = 2,700 episodes; end: 3 × 2 × 100 = 600 episodes |
| First step with success ≥ 20% at two consecutive checkpoints | Each seed on its own, 50 episodes per checkpoint | Not pooled; listed per seed in the table |
| Figure 4b: the actor's probability of choosing "place table" | Not counted in episodes: 64 fixed moments from R24's game records at which a table was placed right afterwards, the same moments at every training step | One run each for the original and RG-SI |
| Figure 4d: the reward head's prediction | Not counted in episodes: 48 fixed real table placements from R24's game records, the same set at every training step | One run each for the original and RG-SI |

## Figure index for the final report

| Figure | What it shows | Suggested report section | Main / supplementary | Reading notes |
|---|---|---|---|---|
| [figB0_standard_recap.png](../../figures/extension/brief/figB0_standard_recap.png) (figure 1 here) | All five algorithms of the main project's standard-reward experiment | Motivation | Main | 500k steps, 3 seeds pooled; all lines solid; PPO-LSTM and DQN ran on another machine |
| [fig2b_dreamerv3_rgsi.png](../../figures/extension/final/fig2b_dreamerv3_rgsi.png) (figure 2 here) | Structure and data paths with RG-SI added | Method | Main | The original counterpart is [fig2a](../../figures/extension/final/fig2a_dreamerv3_original.png), with the same layout |
| [figB1_main_results.png](../../figures/extension/brief/figB1_main_results.png) (figure 3 here) | 12M early success and 1M end-of-training success, with every seed | Results | Main | 3 seeds per method |
| [figB2_mechanism_loop.png](../../figures/extension/brief/figB2_mechanism_loop.png) (figure 4 here) | Behaviour → actor choice probability → successes in the replay buffer → reward-head prediction | Results (mechanism) | Main | (b)–(d) one run per method; the probe imagines one step |
| [fig5_gate_ablation.png](../../figures/extension/final/fig5_gate_ablation.png) | SI vs RG-SI, and the weight g | Ablation | Main | 3 seeds per method; SI varies widely between seeds |
| [fig7_all_achievements.png](../../figures/extension/final/fig7_all_achievements.png) | All-achievement evaluation: Crafter score, collecting wood, placing a table | Results (overall performance) | Main | All 100 evaluation maps |
| [fig9_steps_to_learn.png](../../figures/extension/final/fig9_steps_to_learn.png) | Steps each seed needs to reach 20% and 50%, standard vs sparse | Discussion ("learning with fewer steps") | Main | Environment steps only, not compute |
| [fig4_main_results.png](../../figures/extension/final/fig4_main_results.png) | Success, share of episodes with wood that placed a table, Crafter score | Results or Appendix | Supplementary | 3 seeds per method |
| [fig3_mechanism.png](../../figures/extension/final/fig3_mechanism.png) | Mechanism diagnostics, including the imagined advantage of placing a table | Appendix | Supplementary | One run per method |
| [fig6_other_achievements.png](../../figures/extension/final/fig6_other_achievements.png) | Placing saplings, making wood swords, drinking water (control) | Results (supplementary) or Limitations | Supplementary | The drinking control is not clean for 1M |
| [fig8_achievement_breakdown.png](../../figures/extension/final/fig8_achievement_breakdown.png) | Share of episodes unlocking each achievement, early and at the end of training | Results or Appendix | Supplementary | All 100 evaluation maps |
| [fig0_recap_base_study.png](../../figures/extension/final/fig0_recap_base_study.png) | Standard vs sparse reward | Motivation or Appendix | Supplementary | All lines solid; 1M has no sparse run |
| [fig1_problem.png](../../figures/extension/final/fig1_problem.png) | The problem in the first 250k steps, with the sparse comparison | Motivation or Appendix | Supplementary | Partly overlaps with figure 1 |

## Supplementary results

| File | Contents |
|---|---|
| [summary_table.md](../../results/analysis/extension/summary_table.md) | Summary table for all methods, 3 seeds each |
| [composite_table.md](../../results/analysis/extension/composite_table.md) / [achievement_rates.csv](../../results/analysis/extension/achievement_rates.csv) | All-achievement measures and per-achievement rates (section 4.5) |
| [steps_to_threshold.md](../../results/analysis/extension/steps_to_threshold.md) | Steps each seed needs to reach 20% and 50%, including the sparse reward (section 4.6) |
| [per_seed_table.md](../../results/analysis/extension/per_seed_table.md) / [per_seed_table.csv](../../results/analysis/extension/per_seed_table.csv) | Per-seed values, with episode counts in brackets |
| [ext_curves_table.md](../../results/analysis/extension/ext_curves_table.md) | Curve values at the main steps (old names: V1 = SI, V2 = RG-SI) |
| [diag_actor_probe.csv](../../results/analysis/extension/diag_actor_probe.csv) | Actor probe data (figure 4b) |
| [diag_reward_head_place_table.csv](../../results/analysis/extension/diag_reward_head_place_table.csv) | Reward-head predictions at real place-table events, and event counts in the replay buffer (figure 4c–d) |
| [diag_gate_internals.csv](../../results/analysis/extension/diag_gate_internals.csv) | The weight g and loss values during training (figure 5c of the full version) |

---

## Report handoff

**Motivation.**
- Task: in Crafter (a 2D Minecraft-like survival game), the agent must collect wood and then use two pieces of it to place a crafting table.
- Reward: we use Crafter's standard reward (+1 the first time each of 22 achievements is unlocked in an episode, ±0.1 for health changes).
- Success: the fraction of evaluation episodes on 50 unseen maps in which a table is placed.
  - Each evaluation, run every 10k steps, plays one episode per map.
  - A "seed" is one independent training run.
  - Reported rates pool all episodes across seeds and evaluations in the stated step range. For example, 3 seeds × 9 evaluations × 50 maps = 1,350 episodes for 20k–100k.
  - Brackets are 95% Wilson intervals.
- Under this setting, DreamerV3 lags PPO early in training. Among episodes in which it had collected wood, the 10.5M-parameter DreamerV3 placed a table in only 1% at 20k–60k environment steps. A random untrained policy does this in ~16% of such episodes, and PPO in 42%.
- A probe on one training run shows that at real states just before a table was placed, the actor assigns this action probability ≈ 0.0008, about 1/70 of uniform over the 17 actions.
- Our explanation: the DreamerV3 actor learns only from rollouts imagined by the world model. The world model quickly learns that placing a table consumes wood, but its reward predictor learns the +1 for this rare event only after ~100k steps. In imagination, the action therefore looks costly and unrewarded, even though real successful placements are already stored in the replay buffer.

**Proposed method.**
- Reliability-Gated Self-Imitation (RG-SI) adds a second actor loss computed on real replay sequences: L_SI = −g · mean_t[A⁺_t log π_θ(a_t | s_t)], with A⁺_t = max(R^rep_t − v_ψ(s_t), 0) / max(1, S).
  - a_t is the action actually taken in the replay.
  - R^rep_t is the λ-return of real rewards that DreamerV3 already computes for its replay value loss (repval). The official code bootstraps it with the imagined return R^λ_t.
  - v_ψ is the critic, and S is DreamerV3's return scale.
  - The actor thus imitates its own past real actions that turned out better than the critic expected (self-imitation, Oh et al. 2018).
- The weight g is the reward predictor's mean error, min(|r̂_t − r_t|, 1), over the steps in the batch with an achievement reward (|r_t| > 0.5); g = 1 if there are none. Real experience therefore counts more while the reward predictor is inaccurate and less once it becomes accurate.
- The world model, critic, and replay sampling are unchanged. Training time rises by ~15%.

**Main results** (3 seeds per method, 250k environment steps).
- **DreamerV3-12M (≈10.5M parameters):** the table-placement success rate pooled over 20k–100k environment steps rises from 9.3% to 24.0%, matching PPO's 24.8%. Every RG-SI seed exceeds every baseline seed. The first step at which success reaches 20% at two consecutive checkpoints moves from 70k/80k/130k to 40k/60k/40k, and 50% from 220k/200k/210k to 160k/190k/190k. At 240k–250k steps, success is 64.0% vs 58.0% (per seed 64/65/63% vs 63/48/63%), so late training does not suffer.
- **DreamerV3-1M (≈0.7M parameters):** success pooled over 240k–250k steps rises from 1.7% (per seed 0/1/4%) to 28.7% (29/33/24%). The small model, which previously failed to learn the task, now learns it in every seed.
- **All 22 achievements (all 100 evaluation maps):** the Crafter score at 240k–250k rises from 3.67 to 6.22 for 12M (PPO 4.99); its mean over the 0–250k curve rises from 2.92 ± 0.20 to 4.11 ± 0.29 (PPO 3.60 ± 0.11), with every RG-SI seed above every baseline and PPO seed. The original 12M never makes a wood pickaxe or sword within 250k steps; with RG-SI both reach about 20%.
- **Fixed-weight SI vs RG-SI:** SI is as effective early (12M: 23.9% vs 24.0% at 20k–100k), so self-imitation itself removes the early avoidance. At 240k–250k, 12M SI reaches 49.3% vs 64.0% (per seed 47/38/63% vs 64/65/63%), mainly because fewer SI episodes collect wood. The gate likely makes late training more stable, but SI varies widely between seeds.
- **Learning with fewer steps:** DreamerV3 needs fewer environment steps than model-free methods only when its world model already predicts the target reward. With the target-only (Sparse) reward, DreamerV3-12M reaches 50% at 40k–60k steps vs 70k–90k for PPO. With the standard reward, the original starts later than PPO; with RG-SI it starts as early as PPO and reaches 50% earliest of all standard-reward methods. Fewer steps is not less compute: in the time DreamerV3-12M trains for 500k steps, PPO trains for about 11.2M.
- **Mechanism (one run per method):** with RG-SI, the actor keeps choosing to place a table (probability ~0.03 vs 0.0008). The replay buffer then holds 4–6× more real placements at 40k–60k steps, and the reward predictor learns the table reward ~20k steps earlier.

**Limitations.**
- One environment (Crafter) and one target task (placing a table); training stops at 250k steps.
- 3 seeds per method. Wilson intervals pool episodes and ignore between-seed variance; SI varies widely between seeds, so the gate's benefit is moderately supported.
- 12M RG-SI seeds 1–2 were trained to 150k and then resumed to 250k from the automatically saved training state; their 0–150k evaluations are identical before and after the resume.
- The mechanism measurements use one run per method, and the actor probe imagines only one step ahead.
- g averages over all achievement rewards, so it is dominated by frequent ones (waking up, collecting saplings) and reacts little to rare ones.
- The loss weight (1) and the reward threshold (0.5) were fixed in advance, not tuned.

**Assets** (relative to `report/rgsi/`):
- Recap of the main project's Standard-reward experiment (all algorithms): [`../../figures/extension/brief/figB0_standard_recap.png`](../../figures/extension/brief/figB0_standard_recap.png).
- Method figure: [`../../figures/extension/final/fig2b_dreamerv3_rgsi.png`](../../figures/extension/final/fig2b_dreamerv3_rgsi.png). The original DreamerV3 counterpart is `fig2a_dreamerv3_original.png` in the same folder.
- Main results: [`../../figures/extension/brief/figB1_main_results.png`](../../figures/extension/brief/figB1_main_results.png) (per-seed values). A fuller version with the "placed a table after collecting wood" and Crafter-score panels is [`../../figures/extension/final/fig4_main_results.png`](../../figures/extension/final/fig4_main_results.png).
- Mechanism: [`../../figures/extension/brief/figB2_mechanism_loop.png`](../../figures/extension/brief/figB2_mechanism_loop.png).
- Fixed-weight SI vs RG-SI (gate ablation): [`../../figures/extension/final/fig5_gate_ablation.png`](../../figures/extension/final/fig5_gate_ablation.png).
- All-achievement evaluation: [`../../figures/extension/final/fig7_all_achievements.png`](../../figures/extension/final/fig7_all_achievements.png) and [`../../figures/extension/final/fig8_achievement_breakdown.png`](../../figures/extension/final/fig8_achievement_breakdown.png); table [`../../results/analysis/extension/composite_table.md`](../../results/analysis/extension/composite_table.md).
- Steps to learn (Standard vs Sparse): [`../../figures/extension/final/fig9_steps_to_learn.png`](../../figures/extension/final/fig9_steps_to_learn.png); table [`../../results/analysis/extension/steps_to_threshold.md`](../../results/analysis/extension/steps_to_threshold.md).
- Line style in all figures: one colour per model; the original DreamerV3 is dashed, + RG-SI is solid, + SI (fixed weight) is dash-dot, and the model-free baselines are solid (PPO grey). In bar charts the original is hatched and hollow, SI dotted and light, RG-SI filled. The recap figure draws every line solid.
- Results table for all methods: [`../../results/analysis/extension/summary_table.md`](../../results/analysis/extension/summary_table.md).
  - Every method has 3 seeds.
- Pseudocode (Algorithm 1): [extension_research_doc_en.md](extension_research_doc_en.md) §2.4 (Chinese: [extension_research_doc.md](extension_research_doc.md)).
- Per-seed table and diagnostic data: see the list of supplementary results above.
