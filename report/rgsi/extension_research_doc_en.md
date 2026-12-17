# Reliability-Gated Self-Imitation (RG-SI): letting DreamerV3 use real successes before its world model is reliable

> **Extension study, detailed document (updated 2026-12-17: SI and RG-SI now have 3 seeds at 250k steps for both model sizes; new sections on the all-achievement evaluation and on learning with fewer steps).** English counterpart of [extension_research_doc.md](extension_research_doc.md). It is organised as problem → design → experiments → conclusions and is meant as source material for the final report.
> - Two-minute summary: [extension_research_doc_brief_en.md](extension_research_doc_brief_en.md).
> - Figures are produced by `plots/ext_final_figures.py`, `plots/ext_architecture.py` and `plots/ext_brief_figures.py`.
> - All numbers come from [summary_table.md](../../results/analysis/extension/summary_table.md) and the result data.
>
> **Figure conventions.**
> - Each algorithm keeps one colour across its versions: DreamerV3-12M dark blue, DreamerV3-1M light blue.
> - Line style marks the version: the original DreamerV3 is dashed, + RG-SI is solid, and + SI (self-imitation with the weight fixed at 1) is dash-dot.
> - Model-free methods are solid lines: PPO dark grey, PPO-LSTM green, DQN (3-step) amber.
> - In bar charts the original is a hatched hollow bar, SI a dotted light bar and RG-SI a filled bar. In the dot plot (figure 9) the original is a hollow circle, SI a diamond, RG-SI a filled circle, and sparse-reward runs are squares.
> - Exception: figure 0, the recap of the base study, compares algorithms only and draws every line solid.

**Abstract.**

- **Problem.** The main project found that, under Crafter's standard reward, DreamerV3 ends training on par with PPO but is clearly slower early in training.
- **Cause.** Early in training, DreamerV3 rarely places a crafting table even after it has collected wood. At 20k–60k steps, only 1% of the episodes in which it collected wood also contain a placed table; an untrained random policy does this in about 16% of such episodes.
  - The DreamerV3 actor learns only from trajectories simulated by its world model.
  - The world model's reward predictor (reward head) learns the +1 for placing a table only after about 100k steps.
  - Until then, placing a table looks costly in the simulation (it consumes wood) but unrewarded.
- **Method: Reliability-Gated Self-Imitation (RG-SI).** RG-SI has two parts:
  - **Self-imitation.** A second training signal for the actor, which imitates the agent's own real actions that turned out better than expected.
  - **Reliability gate.** The weight of that signal is set by the reward head's prediction error on real rewards. The less accurate the reward head, the larger the weight.
- **Results (3 seeds per method, 250k steps).**
  - **DreamerV3-12M.** The place-table success rate over 20k–100k steps rises from 9.3% to 24.0%, matching PPO's 24.8%. At 240k–250k steps it is 64.0% vs 58.0% for the original, so late training does not suffer. The first step at which success reaches 50% at two consecutive checkpoints moves from 200k–220k to 160k–190k.
  - **DreamerV3-1M.** The model previously failed to learn the task. With RG-SI it learns the task in all 3 seeds, and success at 240k–250k steps rises from 1.7% to 28.7%.
  - **All 22 achievements.** The overall Crafter score of 12M at the end of training rises from 3.67 to 6.22, above PPO's 4.99; making a wood pickaxe and a wood sword rises from 0% to about 20%.
- **What the gate does.** Fixed-weight SI is as effective as RG-SI early in training, but for 12M its end-of-training success is lower (49.3% vs 64.0%; per seed 47% / 38% / 63% vs 64% / 65% / 63%), mainly because fewer episodes collect wood. The gate therefore mainly matters late, and since SI varies widely between seeds, 3 seeds give moderate evidence.
- **Learning with fewer steps.** Whether DreamerV3 needs fewer environment steps than model-free methods depends on whether its world model can already predict the target reward. With the sparse reward it is the fastest learner; with the standard reward the original starts later than PPO, while with RG-SI it starts as early as PPO and reaches 50% in the fewest steps of all standard-reward methods (section 4.7). Fewer steps does not mean less compute.

---

## 1. Problem and motivation

### 1.1 Recap of the base study

The main project compared five methods on Crafter, a 2D Minecraft-like survival game in which the agent picks one of 17 actions per step.

- **Task.** Place a crafting table (place_table). The agent must first collect wood from trees, then use two pieces of wood to place a table on open ground.
- **Evaluation.** We evaluate on 50 maps not seen in training (held-out), one episode per map. The success rate is the fraction of these 50 episodes in which a table is placed at least once.
- **Methods.**
  - **PPO**, **PPO-LSTM** (PPO with memory) and **DQN (3-step)**: model-free methods that learn directly from real interaction.
  - **DreamerV3**: a model-based method. It first learns a world model from real experience, i.e. a neural network that predicts the next observation and the reward. The policy network (actor) is then trained on trajectories simulated by the world model, which the DreamerV3 paper calls imagination.
  - We use two DreamerV3 sizes: **DreamerV3-12M** (about 10.5M parameters) and **DreamerV3-1M** (about 0.7M parameters).
- **Reward settings.**
  - **Standard** is Crafter's original reward: +1 the first time each of 22 achievements is unlocked in an episode, and ±0.1 for health changes. Placing a table does not end the episode.
  - **Sparse** rewards only table placement and ends the episode on success.

![Figure 0](../../figures/extension/final/fig0_recap_base_study.png)

*Figure 0: Recap of the base study (500k steps, held-out maps, 3 seeds per method, pooled).*
- *(a) Place-table success under the standard reward.*
- *(b) Place-table success under the sparse reward.*
- *(c) Success at the end of training (490k–500k steps); solid bars are standard, hatched bars are sparse.*

*This figure compares algorithms only, so every line is solid.*

Three findings from the base study motivate this work:

1. **Under the sparse reward, DreamerV3-12M learns fastest.** It reaches 51% at 40k steps, when PPO is at 26% (figure 0b).
2. **Under the standard reward, the picture reverses.**
   - DreamerV3-12M ends on par with PPO (77% vs 75%), but it is clearly behind early in training (figure 0a).
   - DreamerV3-1M never learns the task within 500k steps (3%).
3. **Every method does better under the sparse reward** (figure 0c). The other rewards in the standard setting distract learning.

The same algorithm goes from fastest to behind early in training when only the reward setting changes. This suggests that DreamerV3's early disadvantage is tied to how the reward is set up, not to model-based learning being slow in general.

### 1.2 The problem: under the standard reward, DreamerV3 rarely places a table early in training, even after collecting wood

![Figure 1](../../figures/extension/final/fig1_problem.png)

*Figure 1: The first 250k steps. The yellow band marks the early phase (20k–60k steps); the horizontal dotted line is the level of an untrained (randomly initialised) policy. All DreamerV3 lines are the original algorithm and are dashed by convention.*
- *(a) Place-table success under the standard reward.*
- *(b) Under the standard reward, the share of episodes that collected wood and also placed a table.*
- *(c) Place-table success under the sparse reward.*

Figure 1b is the key panel. A table needs wood, so it only counts episodes in which wood was collected.

- **Untrained random policy.** In about 16% of such episodes, a randomly initialised policy places a table. This pools the step-0 episodes of PPO, DreamerV3-12M and DreamerV3-1M.
- **PPO and PPO-LSTM** rise steadily from the start of training.
- **DreamerV3-12M drops to almost 0% at 20k–60k steps.** Pooling 3 seeds, only 4 of the 319 episodes that collected wood also placed a table (1.3%). That is lower than the random policy. The share recovers abruptly only at 70k–80k steps.
- **DreamerV3-1M** shows the same early drop. After 40k steps it stays between 2% and 16% and does not recover within 250k steps.

We call this behaviour **avoidance**. The term refers to two measurements:
1. the behavioural share above: wood is collected but no table is placed;
2. the actor's own choice probability. At real states just before a table was placed, the actor picks this action with only 1/70 of the uniform probability (section 1.3). This second measurement comes from a single run of the original model (R24).

The agent has not simply failed to learn anything. During the same period, DreamerV3-12M keeps collecting saplings (88%–98% at 20k–80k steps), and its share of episodes with drinking keeps rising. However, placing a sapling, which also consumes a resource, briefly drops to 17% at 20k steps (section 4.4).

DQN (3-step) is also low early on, but for a different reason (end of section 1.3).

### 1.3 Diagnosis: why DreamerV3 avoids a rewarded action

**How DreamerV3 learns.**
- The world model learns the environment dynamics, including a **reward head** that predicts the reward r̂_t, from real records in the replay buffer.
- The actor π_θ learns only from imagined trajectories, by policy gradient (REINFORCE). An action's value is judged by the advantage (R^λ_t − v_ψ(s_t)) / max(1, S):
  - the imagined return R^λ_t is computed from r̂_t, the continue prediction ĉ_t and the critic v_ψ;
  - S is the return scale used by the original algorithm.
- The critic v_ψ learns from both imagination and real records. The part that uses real records is the original replay value loss, **repval**: returns computed from real rewards serve as regression targets for the critic (section 2.2).
- **The actor never sees real rewards directly.**

**Diagnostic method.** We wrote two read-only diagnostic tools and applied them to DreamerV3-12M checkpoints (dashed lines in figure 3):

1. How much reward the reward head predicts at real place-table events in the replay buffer (figure 3a).
2. At the real state just before the agent placed a table:
   - the actor's probability of choosing "place table" (figure 3c);
   - whether the imagined advantage of placing a table is below the actor's average advantage (figure 3d).

Both measurements use the same fixed states, taken from the replay buffer of an independent run of the original model (R24): 48 real place-table events and 64 states just before a placement.

![Figure 3](../../figures/extension/final/fig3_mechanism.png)

*Figure 3: Mechanism diagnostics, one run per method. Dashed: original DreamerV3-12M (R24). Solid: with RG-SI (seed 0, discussed in section 4.2).*
- *(a) Reward-head prediction at real place-table events (true value 1).*
- *(b) Cumulative number of place-table events in the replay buffer.*
- *(c) The actor's probability of choosing place_table at real states just before a placement (log scale; the dotted line is the uniform probability 1/17).*
- *(d) Share of states in which the imagined advantage of placing a table is below the actor's average advantage.*

For the original DreamerV3-12M (dashed lines):

- **The reward head learns this reward late.** Before 100k steps, it predicts only 0.05–0.16; it reaches 0.40 at 100k steps (figure 3a).
- **The actor actively suppresses the action.** At 40k–60k steps, the actor chooses "place table" with probability 0.0008 at states where a table is about to be placed. That is about 1/70 of uniform choice (1/17 ≈ 0.059) (figure 3c).
- **Imagination gives a negative signal.**
  - At 20k–40k steps, imagination rates placing a table below the actor's average choice in 80%–84% of states.
  - At 100k steps, when the reward head has learned the reward, this share falls to 34% and the actor's probability recovers (figure 3d).

**Explanation: imagination counts the cost but not the reward.**
- Placing a table consumes two pieces of wood. The world model learns this cost quickly: after placing, the wood is gone from the inventory and the value of later states drops.
- The +1 for a table is rare, however, and the reward head learns it only at about 100k steps.
- In imagination, placing a table therefore looks like an action that uses up resources for nothing, and the actor learns not to do it, even though the replay buffer already contains real episodes in which a table was placed and +1 was received.
- PPO computes advantages from real rewards and does not have this asymmetry.

**Why the sparse reward does not show this problem.**
- Under the sparse reward, table placement is the only reward. The reward head does not need to pick out a rare table reward among many frequent rewards (waking up, collecting saplings and so on), so it learns quickly.
- Nor is there any other reward in imagination to weigh against the cost of placing a table.

**DQN (3-step)'s slow start is a different matter.**
- In the 500k-step runs, its share of random actions decays linearly from 100% to 5% over the first 100k steps (20% of training), so its early behaviour is close to random, and Q-learning is slow to start in any case.
- It does not learn to avoid tables: at 20k–60k steps it places a table in about 3% of the episodes that collected wood, but its overall success is also almost 0.
- We therefore do not use DQN as a main comparison.

### 1.4 Research question

> Is DreamerV3's early lag caused by the actor learning only from imagination, while imagined rewards lag behind real experience?
> If the actor gets an additional training signal from real successful experience, and the weight of that signal is reduced as the world model becomes reliable, does the early lag disappear without hurting late-training performance?

The question matters for three reasons:
1. It traces "why model-based methods are slow early" to a specific step in DreamerV3's training procedure.
2. Early training is when real interaction is most expensive and sample efficiency matters most. Learning with fewer real environment steps is the main selling point of model-based methods and an expectation stated in this project's proposal and presentation; the early lag under the standard reward contradicts it and needs explaining (section 4.7).
3. Actions whose cost is easy to predict but whose reward is rare are common in practice (section 7).

---

## 2. Hypotheses and algorithm design

### 2.1 Hypotheses

| ID | Hypothesis | What we should see if it holds |
|---|---|---|
| **H1** | The early lag comes from avoidance caused by missing rewards in imagination | With a real-experience training signal for the actor, avoidance disappears and table placement comes earlier |
| **H2** | Once the world model is reliable, imitating past experience at a fixed weight pulls the policy towards past behaviour; weighting by the reward head's reliability avoids this | SI (fixed weight) may get worse late in training, while RG-SI does not |
| **H3** | DreamerV3-1M fails partly because its reward head stays inaccurate, so the imagined signal stays unusable | RG-SI's weight g stays high for 1M, and 1M learns a task it previously could not |

### 2.2 The original DreamerV3 training procedure

![Figure 2a](../../figures/extension/final/fig2a_dreamerv3_original.png)

*Figure 2a: The original DreamerV3 training procedure. ① Interact with the environment and store data in the replay buffer. ② Train the world model on real replay sequences. ③ Train the actor and critic in imagination. Notation follows the DreamerV3 paper.*

Each DreamerV3 training step has three parts:

- **① Interaction.** The actor π_θ acts in the real environment. Records (x_t, a_t, r_t, c_t) go into the replay buffer, where x_t is the observation and c_t indicates whether the episode continues.
- **② World-model learning.**
  - Real sequences are sampled from the replay buffer.
  - The encoder q_φ(z_t | h_t, x_t) encodes observations, and the RSSM produces the model state s_t = (h_t, z_t).
  - The decoder x̂_t, reward head r̂_t and continue head ĉ_t predict the observation, the reward and whether the episode continues.
  - The loss is L_pred(x̂_t, r̂_t, ĉ_t) + L_dyn + L_rep, where the last two are KL terms.
- **③ Behaviour learning in imagination.**
  - From every s_t, the RSSM prior and the actor's actions imagine H = 15 steps, with rewards from r̂_t and continuation from ĉ_t.
  - λ-returns R^λ_t are computed on the imagined trajectories.
  - The critic v_ψ regresses R^λ_t, and the actor is updated with REINFORCE using the advantage (R^λ_t − v_ψ(s_t)) / max(1, S).

**repval, the original replay value loss.**
- Besides training in imagination, the critic also regresses, at the real replay states s_t, the λ-return of real rewards, which we write R^rep_t.
- The official code calls this loss `repval` and weights it by 0.3.
- When R^rep_t is computed, each step bootstraps with the imagined return R^λ_t from that state (`boot` in the official `repl_loss`).

**Key point.**
- Real rewards reach only the critic, through repval; **the actor's gradient comes entirely from imagination**.
- As long as the reward head has not learned a reward, the actor cannot "see" it. This is exactly the problem diagnosed in section 1.3.

### 2.3 Method: Reliability-Gated Self-Imitation (RG-SI)

**Name and components.** The method's name has two parts, one for each new module:

- **Self-Imitation (SI).**
  - The agent imitates actions that **it took itself** in the real environment and that turned out **better than expected**.
  - It needs no expert demonstrations: the examples come from its own replay buffer.
  - The idea comes from Self-Imitation Learning (Oh et al., ICML 2018), originally for model-free methods. We add it as a second training signal for the DreamerV3 actor.
- **Reliability-Gated.**
  - The weight g of the self-imitation loss is not fixed. It is set by how reliable the reward head is, measured by its prediction error on real reward events.
  - The less accurate the reward head, the larger g, and the more the actor relies on real experience.
  - The more accurate it becomes, the smaller g, and the actor returns mainly to learning in imagination.

Together they form **RG-SI**. As a control we also run **SI**, with self-imitation only and the weight fixed at g = 1, to test what the gate adds. In experiment logs and config files, SI is called V1 and RG-SI V2.

![Figure 2b](../../figures/extension/final/fig2b_dreamerv3_rgsi.png)

*Figure 2b: DreamerV3 with RG-SI. The slate-blue parts ①②③ are identical to figure 2a; the orange part ④ is new.*
- *The inputs to ④ branch off the replay sequences used by the original repval loss (thin orange lines, no gradient).*
- *The dashed orange line is a read-only signal: the reward head's prediction r̂_t at replay states.*
- *The thick orange line is the only new gradient, and it updates only the actor π_θ.*

**Computation of the new part (see figure 2b):**

1. **Inputs.**
   - Take the replay state s_t, the action actually taken a_t and the real reward r_t from the replay sequences used by repval.
   - Reuse the replay return R^rep_t that repval has already computed.
   - The same critic gives v_ψ(s_t) at the replay state.
   - None of these pass gradients.
2. **Self-imitation advantage.** A⁺_t = max(R^rep_t − v_ψ(s_t), 0) / max(1, S).
   - Only actions whose real outcome was better than the critic expected are kept.
   - Dividing by max(1, S) puts the term on the same scale as the original actor loss.
3. **Reliability gate.**
   - Read the reward head's prediction r̂_t at the replay states (no gradient).
   - Take the steps of the batch with an achievement reward, E = {t : |r_t| > 0.5}; the ±0.1 health changes are excluded.
   - Compute g = mean_{t∈E} min(|r̂_t − r_t|, 1). If E is empty, g = 1.
4. **Self-imitation loss.** L_SI = −g · mean_t[A⁺_t · log π_θ(a_t | s_t)], where a_t is the action actually taken in the replay sequence. Its gradient reaches only the actor π_θ and is added to the original imagination gradient.

**What is original and what is new:**

| Part | Original DreamerV3 (unchanged) | New in this work |
|---|---|---|
| World model (②) | Encoder, RSSM, decoder, reward head, continue head and their losses | Unchanged; we only **read** the reward head's prediction at replay states |
| Critic v_ψ | Regresses R^λ_t on imagined trajectories and R^rep_t on replay sequences (repval) | Unchanged; we only **read** v_ψ(s_t) and the already computed R^rep_t |
| Actor π_θ | Only the REINFORCE gradient on imagined trajectories | **A second gradient source**: the self-imitation loss on replay sequences |
| Relative weight of the two actor gradient sources | – | **New weight g**, set by the reward head's error |
| Data sampling, network architecture, training loop | – | Unchanged |

**Design choices and reasons:**

- **Why imitate real actions instead of correcting imagination?** The diagnosis shows that the reward head lags behind real experience, while the real successes are already in the replay buffer. Learning from them directly does not need to wait for the world model and does not change how the world model is trained.
- **Why imitate only actions with R^rep_t > v_ψ(s_t)?**
  - Only experience that turned out better than currently expected is worth imitating; otherwise past bad behaviour would be learned back.
  - Keeping only positive advantages also removes the need for importance-sampling corrections on data from past policies, following the original SIL paper.
- **Why weight by the reward head's error?**
  - It measures directly how trustworthy the imagined reward is, which is the root of the problem.
  - It can be computed during training without extra networks, model ensembles or hand-set schedules.
- **Why vary the weight at all?** Once the world model is reliable, imagination can provide a better training signal than limited past experience, and imitating the past at full weight may pull the policy towards past behaviour. Section 4.3 is consistent with this: for 12M, fixed-weight SI ends lower in 2 of 3 seeds.
- **Why stop all gradients into the inputs?** The world model and critic then train exactly as in the original, the change acts only on the actor, and its effect can be attributed to it.
- **Scale and hyperparameters.**
  - The self-imitation advantage is divided by the actor's return scale max(1, S), so the two gradient sources have comparable magnitudes.
  - The weight λ_SI = 1 and the reward-event threshold 0.5 were fixed before seeing any results and not tuned.

**How this should fix the problem.**
1. Before the reward head learns a rare reward, self-imitation offsets the negative imagined signal, and the actor stops avoiding the rewarded action.
2. The actor therefore keeps collecting real successes, which helps the reward head learn the reward sooner.
3. As the reward head improves, g falls and self-imitation fades, which avoids imitating past behaviour for too long.

### 2.4 Algorithm (Algorithm 1, for the report)

```
Algorithm 1  DreamerV3 with Reliability-Gated Self-Imitation (RG-SI)

Input:  replay buffer D; world model with encoder q_φ, RSSM, reward head r̂_φ, continue head ĉ_φ;
        actor π_θ; critic v_ψ; imagination horizon H; return scale S;
        SI weight λ_SI; reward-event threshold κ; gate ∈ {reliability (RG-SI), fixed (SI)}

 1: loop
 2:    Act in the environment with π_θ; append (x_t, a_t, r_t, c_t) to D       ▷ ① interaction
 3:    Sample B real sequences {(x_t, a_t, r_t, c_t)}_{t=1..T} from D
 4:    s_{1:T} ← replay states s_t = (h_t, z_t), z_t ~ q_φ(z_t | h_t, x_t)
 5:    Update φ with L_pred + L_dyn + L_rep                                    ▷ ② world model
 6:    Imagine H steps from every s_t with a ~ π_θ, rewards r̂_φ, continues ĉ_φ;
       compute imagined λ-returns R^λ                                          ▷ ③ imagination
 7:    L_actor  ← −Σ sg((R^λ − v_ψ(s)) / max(1, S)) · log π_θ(a | s) − η·H[π_θ(·|s)]   (imagined s, a)
 8:    R^rep_t  ← λ-return of the real rewards r_t on s_{1:T}, bootstrapped with R^λ   ▷ repval target
 9:    L_critic ← value loss to sg(R^λ) on imagined s  +  β · value loss to sg(R^rep_t) on s_t
10:    A⁺_t ← sg( max(R^rep_t − v_ψ(s_t), 0) / max(1, S) )                      ▷ ④ NEW: self-imitation advantage
11:    if gate = reliability then                                              ▷ NEW: reliability gate
12:        E ← { t : |r_t| > κ }
13:        g ← sg( mean_{t∈E} min(|r̂_φ(s_t) − r_t|, 1) )   (g ← 1 if E = ∅)
14:    else
15:        g ← 1                                                               ▷ SI ablation
16:    L_SI ← −λ_SI · g · (1/T) Σ_t A⁺_t · log π_θ(a_t | sg(s_t))                ▷ NEW: imitate real actions
17:    θ ← θ − α ∇_θ (L_actor + L_SI)                                         ▷ actor: imagination + real experience
18:    ψ ← ψ − α ∇_ψ L_critic
19: end loop
```

**Notation** (follows the DreamerV3 paper):

| Symbol | Meaning |
|---|---|
| x_t, c_t | Observation; whether the episode continues |
| s_t = (h_t, z_t) | Model state |
| r̂, ĉ | Reward head and continue head |
| π_θ, v_ψ | Actor and critic |
| R^λ | λ-return on imagined trajectories; s and a in lines 7 and 9 are imagined states and actions |
| R^rep_t | λ-return on the replay sequence |
| sg(·) | Stop-gradient |
| S | Spread between the 5th and 95th percentiles of returns; the code floors it at 1, i.e. max(1, S) |
| η | Entropy coefficient (3e-4) |
| β | Weight of repval (0.3) |
| κ | Reward-event threshold (0.5) |
| λ_SI | Weight of the self-imitation loss (1) |

Lines 1–9 and 18 are the original DreamerV3; **lines 10–17 are new or modified in this work**.

**Role of the key lines:**

| Line | Role | Note |
|---|---|---|
| 7 | Original actor loss | Depends only on the imagined return R^λ. When r̂ lags behind real rewards, R^λ underestimates rewarded actions, which is the source of avoidance |
| 8–9 | Original repval branch of the critic | The only place where real rewards enter learning, and only the critic; R^rep_t bootstraps with R^λ (`boot` in the official `repl_loss`) |
| 10 | Self-imitation advantage | Reuses R^rep_t from line 8 and the critic's v_ψ(s_t), so no new estimator is needed; max(·, 0) keeps only better-than-expected actions |
| 12–13 | Reliability gate | Measures the reward head's error on the batch's achievement-reward events (\|r_t\| > κ, health changes of ±0.1 excluded); g ≈ 1 early and falls once the reward head learns |
| 16 | Self-imitation loss | Weighted maximum likelihood of the **action actually taken** in the replay, a_t; s_t is stop-gradient, so only the actor π_θ is trained |
| 17 | Actor update | Adds the two gradients: imagination (line 7) evaluates actions never tried, and real experience (line 16) supplies the reward missing from imagination |

**Extra computation.**
- Each step runs one more forward pass of the actor and the critic on the replay sequence, plus one of the reward head.
- On the same GPU, training time rose by about 15%. From 50k to 150k steps: 3164 s for the original, 3641 s for SI, 3650 s for RG-SI.

### 2.5 Implementation details (internal reference, not for the report)

The change sits in `Agent.loss` of `third_party/dreamerv3/dreamerv3/agent.py`, after the `repval` branch.
- Patches: `third_party/patches/dreamerv3-sil-actor-branch-*.patch`.
- Description: entry 2 of `third_party/PATCHES.md`.

The actual code:

```python
# rlproj patch: real-experience actor branch (SI / RG-SI). Off by default (loss_scales.sil = 0).
if self.config.loss_scales.sil > 0:
  assert self.config.repval_loss, 'sil needs the replay value branch'
  rinp = self.feat2tensor(jax.tree.map(lambda x: x[:, -K:], sg(repfeat)))   # real posterior states s_t (no grad)
  ract = {k: prevact[k][:, -K:][:, 1:] for k in self.act_space}            # action actually taken at s_t
  rpol = self.pol(rinp[:, :-1], 2)
  logpi = sum([rpol[k].logp(sg(ract[k])) for k in self.act_space])          # log π_θ(a_t | s_t)
  voffset, vscale = self.valnorm.stats()
  rval = f32(self.val(rinp[:, :-1], 2).pred()) * vscale + voffset           # v_ψ(s_t), current critic
  roffset, rscale = self.retnorm.stats()                                    # max(1, S), same scale as the actor loss
  silret = f32(reploss_out['ret'])                                          # replay λ-return R^rep_t from repval
  siladv = sg(jnp.maximum(silret - rval, 0.0) / rscale)                     # A⁺_t
  silmask = f32(~obs['is_last'][:, -K:])[:, :-1]                            # drop steps at episode ends
  if self.config.sil_gate == 'reward_error':                                # RG-SI
    rhat = f32(self.rew(rinp, 2).pred())
    rrew = f32(obs['reward'][:, -K:])
    ev = f32(jnp.abs(rrew) > self.config.sil_event)                         # real reward events, κ = 0.5
    err = jnp.clip(jnp.abs(rhat - rrew), 0.0, 1.0)
    nev = ev.sum()
    gate = sg(jnp.where(nev > 0, (err * ev).sum() / jnp.maximum(nev, 1.0), 1.0))
  elif self.config.sil_gate == 'none':                                      # SI ablation
    gate = jnp.ones((), f32)
  else:
    raise NotImplementedError(self.config.sil_gate)
  losses['sil'] = -gate * silmask * logpi * siladv                          # L_SI (scaled by loss_scales.sil)
  metrics['sil/gate'] = gate
  metrics['sil/pos_frac'] = (f32(siladv > 0) * silmask).sum() / jnp.maximum(silmask.sum(), 1.0)
  metrics['sil/adv_mean'] = (siladv * silmask).sum() / jnp.maximum(silmask.sum(), 1.0)
else:
  losses['sil'] = jnp.zeros((B, K - 1), f32)                                # keeps the loss-key set unchanged
```

- **New config keys.**
  - `agent.loss_scales.sil` is λ_SI; the default 0 gives the original behaviour.
  - `agent.sil_gate` selects the variant: `none` = SI, `reward_error` = RG-SI.
  - `agent.sil_event` is κ = 0.5.
  - The experiment configs also add `train/sil/` to `logger.filter` to log g and the share of steps with R^rep_t > v_ψ(s_t).
- **Action alignment.** `prevact[:, t]` is the action that led to s_t, so the action taken at s_t is `prevact[:, t+1]` (checked against `_apply_replay_context`).
- **Why `losses['sil']` is a zero tensor when disabled.** DreamerV3 asserts that the set of loss terms matches the keys of `loss_scales`.
- **What the code does not change.** The world-model and critic losses, the network parameters and replay sampling are all untouched.

### 2.6 Related work

| Work | Similarity | Difference |
|---|---|---|
| Self-Imitation Learning (Oh et al. 2018) | Form of the self-imitation loss | The original targets model-free A2C/PPO; we apply it to the DreamerV3 actor, which otherwise trains only in imagination, and add a weight set by the reward head's error |
| CVRL (Ma et al. 2020) | Adds a model-free loss on real data to Dreamer | CVRL adds a SAC loss; we add only a self-imitation term for the actor, need no Q-function, and vary its weight with the reward head's reliability |
| STEVE (Buckman et al. 2018), MBPO (Janner et al. 2019) | Adjust reliance on the model according to how trustworthy it is | They adjust the imagination horizon or the share of simulated data; we adjust the relative weight of the actor's two gradient sources, based on the reward head's error |
| TDMPBC (2025) | Self-imitation on a model-based method (TD-MPC2) | Not DreamerV3, no weighting by model reliability, and no diagnosis of avoided rewarded actions |

**Contributions:**
1. We identify that DreamerV3, when many rewards are present, avoids a rewarded action, and we measure the cause directly: the reward head learns late and the actor's choice probability is suppressed.
2. We design Reliability-Gated Self-Imitation (RG-SI), which adds a real-experience training signal for the DreamerV3 actor whose weight is set by the reward head's error.
3. We test it at two model sizes with 3 seeds each and use a fixed-weight SI control to separate the effect of self-imitation itself (mainly early in training) from that of the weighting (mainly late in training at 12M).
4. Using an all-achievement evaluation and the steps needed to reach 20% and 50% success, we show under which condition DreamerV3 learns with fewer steps.

---

## 3. Experimental setup and choice of comparisons

**Environment and evaluation.**
- Identical to the main project: Crafter 1.8.3, target place_table, **standard reward**.
- Training uses 50 maps; evaluation uses another fixed set of 50 maps (held-out), one episode per map.
- An evaluation runs every 10k steps, with the same 50 evaluation maps for every method and seed.
- All metrics are computed on the held-out maps.

**How numbers are computed.**
- **Seed.** A seed is one independent training run from scratch with a different random seed and the same configuration.
- **Pooling.** A pooled number counts, over all seeds and checkpoints in the stated range, the share of episodes in which a table was placed. For example, the 12M number for 20k–100k uses 3 seeds × 9 checkpoints × 50 maps = 1,350 episodes.
- **Brackets.** Brackets give 95% Wilson intervals over the pooled episodes.

**Why only the standard reward.** Avoidance appears only under the standard reward (figure 1c). Under the sparse reward, DreamerV3 is already the fastest learner and has no early lag to fix.

**Methods and roles:**

| Method | Role | Figures | Seeds / steps | Source |
|---|---|---|---|---|
| DreamerV3-12M | **Main comparison** (original) | All | 3 / 250k | Main project R13; diagnostics use another independent run, R24 |
| **DreamerV3-12M + RG-SI** | **Our method** | 3–9 | 3 / 250k (seeds 1 and 2 resumed from 150k, see below) | New (R41) |
| DreamerV3-12M + SI | Tests the gate: self-imitation only, weight fixed at 1 | 5, 7, 8, 9 | 3 / 250k | New (R42) |
| DreamerV3-1M | Small-model main comparison (tests H3) | 4–8 | 3 / 250k | Main project R15 |
| **DreamerV3-1M + RG-SI** | Our method on the small model | 4–8 | 3 / 250k | New (R39) |
| DreamerV3-1M + SI | Tests the gate on the small model | 5, 7, 8 | 3 / 250k | New (R40) |
| PPO | Background reference for learning speed and overall performance | 0, 1, 4, 6–9 | 3 / 250k (500k in figure 0) | Main project R16 |
| PPO-LSTM, DQN (3-step) | Base-study recap, showing that early avoidance is specific to DreamerV3; steps to learn in figure 9 | 0, 1, 9 | 3 / 500k (first 250k in figure 9) | Main project R17, R18 |
| PPO, PPO-LSTM, DQN (3-step), DreamerV3-12M under the sparse reward | Figure 9 only: steps to learn when the world model can predict the target reward directly | 9 | 3 / first 250k | Main project (E5) |

**Why these comparisons.**
- The question is why DreamerV3 lags early and whether this can be fixed, so the main comparison is the original DreamerV3 on the same machine with the same configuration.
- PPO is the fastest model-free learner early in training. It serves as a background reference for how fast early learning can be, not as a competitor to beat.
- PPO-LSTM and DQN (3-step) are not faster than PPO early on and were run on a different machine. They appear only in the recap and the problem figures (0 and 1), to show that avoidance is specific to DreamerV3.
- DreamerV3-1M is required as the comparison for H3.

**Controlled variables.**
- The new runs change only `agent.loss_scales.sil = 1.0` and `agent.sil_gate`.
- Everything else matches the main comparison: size config, batch 16 × 64, train ratio 128, replay 100k, fp32, JAX 0.6.2, the same machine (setup C) and the same evaluation maps.
- λ_SI = 1 and the event threshold 0.5 were fixed before any results were seen.

**Training length and resumed runs.**
- The early effect appears at 20k–100k steps, while SI and RG-SI can differ only after g has fallen (after about 100k steps). All new runs therefore train to 250k steps, the end point of R13.
- 12M + RG-SI seeds 1 and 2 were first trained to 150k steps (limited GPU time) and later resumed to 250k with the same configuration:
  - The resume starts from the last complete state saved automatically during training (seed 1 at 146,352 steps, seed 2 at 148,044 steps). The official DreamerV3 training loop saves the network weights, optimizer state and replay buffer in this checkpoint. Compared with one uninterrupted run, the only differences are that the episode in progress restarts, the random-number state differs, and about 2k–4k steps are trained again.
  - The checkpoints used for the 0–150k evaluations were not overwritten. Re-evaluating them after the resume gives the same results episode by episode (1,600 episodes per seed).
  - For these two seeds, the training log `train_episodes.csv` covers only 0–150k steps. All results in this study come from the checkpoint evaluations every 10k steps and do not use that file.
- All other new runs trained to 250k in one go.

**Main metrics.**
- **Early.**
  - Place-table success pooled over 20k–100k steps.
  - The first step at which success reaches **20% at two consecutive checkpoints**, per seed.
  - At 20k–60k steps, the share of episodes that collected wood and also placed a table, a direct measure of avoidance.
- **Late.** Success pooled over the 240k and 250k checkpoints, the main project's definition of final; and the first step at which success reaches 50% at two consecutive checkpoints.
- **Overall.** Crafter score, as defined in the Crafter paper: S = exp(mean_i ln(1 + 100·s_i)) − 1, where s_i is the success rate of achievement i over the 22 achievements. It rewards unlocking more kinds of achievements.
  - In section 4.1 and section 5 the Crafter score uses the held-out maps, like the success rates.
  - The all-achievement evaluation in section 4.6 uses all 100 evaluation maps (50 training + 50 held-out), because overall performance concerns the agent's overall ability rather than generalisation to new maps, and it doubles the number of episodes. It also reports each seed's Crafter score averaged over the 0–250k curve (an area under the curve), which reflects both how fast and how well the agent learns.
- **Mechanism.** The weight g, the reward head's prediction at table events, and the actor's probability of choosing to place a table.

---

## 4. Results and analysis

### 4.1 Main result: the early lag disappears, 12M does not drop late in training, and 1M learns the task (figure 4)

![Figure 4](../../figures/extension/final/fig4_main_results.png)

*Figure 4: Before and after RG-SI (held-out maps, 3 seeds pooled per method). Top row DreamerV3-12M, bottom row DreamerV3-1M. Columns, left to right: place-table success; share of episodes that collected wood and placed a table; Crafter score.*
- *Dashed lines are the original model, solid lines of the same colour add RG-SI, and the solid grey line is PPO (background reference).*
- *Per-seed values: [figB1_main_results.png](../../figures/extension/brief/figB1_main_results.png) and [per_seed_table.md](../../results/analysis/extension/per_seed_table.md).*

**DreamerV3-12M (top row): RG-SI removes the original model's early period of almost no table placement.**

- **Every seed reaches 20% earlier.** The first step at which success reaches 20% at two consecutive checkpoints moves from 70k / 80k / 130k to 40k / 60k / 40k steps (seeds 0 / 1 / 2), i.e. 20k–90k steps earlier. The original seed 2 is still at 0–8% at 120k steps; the RG-SI seed 2 reaches 32% at 40k steps.
- **Early success matches PPO.**
  - Pooled over 20k–100k steps, RG-SI reaches **24.0%** [22–26] and PPO 24.8% [23–27]; the intervals overlap.
  - The original reaches only 9.3% [8–11], whose interval overlaps neither.
  - Per seed, RG-SI gives 24.7% / 20.9% / 26.4% and the original 12.9% / 14.9% / 0.2%, so every RG-SI seed is above every original seed.
- **Avoidance disappears.** At 20k–60k steps, the share of episodes that collected wood and placed a table is **37%** with RG-SI, 1% for the original and 42% for PPO.
- **No late drop.** At 240k–250k steps, RG-SI reaches **64.0%** [58–69] and the original 58.0% [52–63]; the intervals overlap.
  - Per seed, RG-SI gives 64% / 65% / 63% and the original 63% / 48% / 63%, so the pooled difference comes mainly from original seed 1.
  - What we can say is that late success is not below the original and is very consistent across the 3 seeds, not that it is significantly higher.
- **50% is also reached earlier.** The first step at which success reaches 50% at two consecutive checkpoints is 160k / 190k / 190k for RG-SI, 220k / 200k / 210k for the original, and 180k / not reached by 250k / 240k for PPO.
- **Crafter score.** Apart from step 0, RG-SI is never below the original at any checkpoint; at 240k–250k steps it is 5.7 vs 3.6 (held-out maps). Section 4.6 analyses all 22 achievements.
- **The place-table gain is concentrated early.** Once the original "suddenly learns" at about 80k steps, the gap in place-table success narrows markedly. RG-SI mainly fixes the early period in which the original almost never places a table.

**DreamerV3-1M (bottom row): RG-SI lets the small model learn a task it could not learn.**

- **All 3 seeds learn.** No original seed reaches 20% at two consecutive checkpoints within 250k steps; the RG-SI seeds do so at 140k / 110k / 180k steps.
- **Final success.** At 240k–250k steps, success rises from **1.7% to 28.7%** (95% intervals [1–4] and [24–34], not overlapping). Per seed: 0% / 1% / 4% vs 29% / 33% / 24%.
- **Less avoidance.** At 20k–60k steps, the share of episodes that collected wood and placed a table rises from 15% to 33%.
- **Crafter score.** Higher at every checkpoint after step 0; 3.6 vs 2.4 at 250k steps.
- **Still clearly below 12M.** 1M + RG-SI stays below 12M (28.7% vs 58.0% for the original 12M). One reason is the prerequisite: at 240k–250k steps,
  - 1M + RG-SI collects wood in 53% of episodes, against 88% for 12M + RG-SI;
  - among episodes with wood, the two place a table in 54% and 73% respectively.

### 4.2 Mechanism: RG-SI bypasses the wrong imagined signal and indirectly makes the reward head learn earlier (solid lines in figure 3)

In figure 3, the original is one run (R24) and RG-SI is one run (seed 0). Everything below is a single-run result.

- **The actor no longer suppresses the action** (figure 3c). At 20k–60k steps, the RG-SI actor chooses to place a table with probability 0.031–0.038, about 40 times the original's 0.0008 and close to uniform (1/17).
- **Imagination itself is not corrected** (figure 3d).
  - RG-SI does not change the world model. At 20k–60k steps, imagination still rates placing a table below the actor's average choice in 59%–72% of states.
  - In other words, RG-SI does not correct the wrong imagined signal; the real-experience training signal **offsets** it. This matches the design and supports H1.
- **Indirect effect: the reward head learns the table reward earlier** (figure 3a, 3b).
  - RG-SI passes no gradient into the world model, yet its reward head learns the table reward about 20k steps earlier than the original. At 80k steps, the prediction is 0.44 vs 0.11, and the share of events predicted above 0.5 is 42% vs 6%.
  - The reason is the data. Once avoidance stops, the replay buffer holds 4–6 times as many real place-table events at 40k–60k steps (34 vs 8 and 76 vs 13).
  - This forms a loop: the actor stops avoiding → it places tables more often in the real game → the replay buffer holds more successes → the reward head learns the reward sooner → the imagined signal becomes correct sooner.

### 4.3 What the weight g does: SI vs RG-SI (figure 5)

![Figure 5](../../figures/extension/final/fig5_gate_ablation.png)

*Figure 5: Gate ablation (held-out maps, 3 seeds pooled per method).*
- *(a) 12M place-table success; (b) 1M place-table success. Dashed lines are the original, dash-dot lines SI (weight fixed at 1), solid lines RG-SI.*
- *(c) The weight g of RG-SI during training: thin lines are single seeds, the thick line their mean; for SI it is constant at 1.*

- **Both are equally effective early.** Self-imitation itself removes avoidance; the gate does almost nothing early.
  - 12M: success at 20k–100k steps is 23.9% [22–26] for SI and 24.0% [22–26] for RG-SI. The first step at 20% is 60k / 60k / 30k for SI and 40k / 60k / 40k for RG-SI. At 20k–60k steps, the share of episodes with wood that placed a table is 41% for SI, 37% for RG-SI and 1% for the original.
  - This is as designed: early on the reward head is still inaccurate, g is close to 1, and RG-SI is nearly the same as SI.
- **For 12M, SI is lower late in training, and less stable.**
  - At 240k–250k steps, SI reaches **49.3%** [44–55], RG-SI **64.0%** [58–69] and the original 58.0% [52–63]. The pooled SI and RG-SI intervals do not overlap.
  - Per seed, SI gives 47% / 38% / 63% and RG-SI 64% / 65% / 63%: two SI seeds are clearly lower and one matches RG-SI. SI seed 1 has not reached 50% at two consecutive checkpoints by 250k steps.
  - Wilson intervals treat all episodes as independent and ignore differences between seeds. SI varies widely between seeds, so this is moderate evidence: **the gate very likely helps 12M late in training, mainly by making the outcome more stable**.
- **The direct reason SI is lower late is that fewer episodes collect wood, not a return of avoidance.**
  - At 240k–250k steps, the share of episodes that collect wood is 72% for SI (per seed 71% / 65% / 80%), 88% for RG-SI and 82% for the original.
  - Among episodes with wood, the share that places a table is similar: SI 68%, RG-SI 73%, original 70%.
  - The SI seed that collects wood most often (seed 2, 80%) is also the one that places tables most often (63%).
  - We did not measure directly why a fixed weight leads to less wood collection. One possible explanation: a fixed weight keeps imitating, at full strength, every action in the replay buffer that was once better than expected, spreading behaviour over more achievements (in section 4.6, SI also makes wood pickaxes and swords often).
- **The weight g behaves as designed** (figure 5c; mean over 3 seeds, the seeds nearly coincide).
  - 12M: g falls from 0.97 at the start of training to 0.61 at 20k steps, 0.41 at 40k steps and 0.21 at 240k steps.
  - 1M: its reward head stays weak, so g falls much more slowly: 0.85 at 40k steps, 0.53 at 100k steps and still 0.43 at 240k steps. This matches H3: the less reliable the model, the more the agent relies on real experience.
- **On 1M, RG-SI is slightly better than SI early on.**
  - Success at 20k–100k steps: RG-SI 12.7% [11–15] (per seed 12.9% / 12.9% / 12.4%), SI 9.5% [8–11] (7.6% / 9.1% / 11.8%). Every RG-SI seed is above every SI seed, but the gap is small.
  - At 20k–60k steps, the share of episodes with wood that placed a table: 33% vs 24%.
  - The first step at 20% shows no consistent difference (RG-SI 140k / 110k / 180k, SI 200k / 110k / 100k), and at the end of training the intervals overlap (28.7% [24–34] vs 24.7% [20–30]).
  - Because g stays high for 1M, RG-SI and SI should differ less than for 12M; we did not analyse further where the small early difference comes from.
- **Overall performance is similar.** On the Crafter score over all 22 achievements, SI and RG-SI differ little (section 4.6). The gate acts mainly on the chain "collect wood → place a table".

### 4.4 Other achievements: placing saplings and making wood swords improve too (figure 6)

![Figure 6](../../figures/extension/final/fig6_other_achievements.png)

*Figure 6: Other achievements. The left two columns consume a resource: placing a sapling uses one sapling, and making a wood sword uses wood next to a table. The right column, drinking water, costs nothing and serves as a control. Dashed lines are the original, solid lines add RG-SI, grey is PPO. Held-out maps, 3 seeds pooled per method.*

The new loss is not specific to tables: any action whose real outcome was better than expected is imitated, and g uses all achievement rewards. We therefore checked the three achievements in figure 6:

- **Placing a sapling** shows the same kind of early drop as placing a table.
  - The original 12M falls to 17% at 20k steps.
  - The original 1M falls to 10% at 40k steps and recovers only at about 120k steps.
  - With RG-SI neither drop occurs (12M 88% at 20k steps, 1M 73% at 40k steps).
- **Making a wood sword** is one step further down the tool chain.
  - The original 12M stays near 0 within 250k steps.
  - RG-SI 12M reaches 11% at 150k steps and 20% at 240k–250k steps (per seed 32% / 8% / 19%).
  - PPO reaches 6% at 240k–250k steps.
- **Drinking water** is the control, since it consumes nothing.
  - 12M shows no consistent direction. RG-SI is slightly higher at 20k–40k steps and slightly lower at 60k–150k steps; at 240k–250k steps the two are the same (77% vs 78%).
  - 1M with RG-SI is slightly higher from about 80k steps (61% vs 55% at 240k–250k steps).
  - The claim that only resource-consuming actions are affected therefore holds for 12M but not fully for 1M.
- **Crafter score** is higher for both 12M and 1M, early and late (right column of figure 4).

These results show that the improvement is not limited to tables. Section 4.6 evaluates all 22 achievements together.

### 4.5 Other findings, including negative results

- **The weight g is not sensitive to rare rewards.**
  - g is the mean error over all achievement rewards in the batch, so it is dominated by frequent rewards such as waking up and collecting saplings.
  - For 12M, g has already fallen to 0.59 at 20k steps, when the reward head still predicts only about 0.05 for a table; that prediction improves only after 80k steps.
  - In other words, g starts to reduce self-imitation before the rare reward has been learned. Computing g separately per reward type may work better; we did not test this.
- **A few achievements decline early.**
  - For 1M at 20k–100k steps, defeating a zombie falls from 6.3% to 1.5% (at 240k–250k steps it is 2.3% vs 5.0%).
  - For 12M at 240k–250k steps, it is 28% for the original vs 26% for RG-SI, no clear difference.
  - Self-imitation changes how the agent divides its behaviour across achievements, which affected zombie fighting for 1M early on.
- **A single-seed conclusion was overturned.**
  - With seed 0 only, SI had a higher Crafter score than RG-SI (5.3 vs 4.6), which looked like "SI explores more broadly".
  - With 3 seeds, the two are close and RG-SI is slightly higher (240k–250k steps, held-out maps: 5.2 vs 5.7), so that reading does not hold.
  - It also shows how much the Crafter score varies between single seeds (RG-SI seeds: 4.6, 6.6, 4.7).
- **Training overhead is about 15%** (section 2.4).

### 4.6 All-achievement evaluation: RG-SI raises overall ability, not only table placement (figures 7 and 8)

**Why an overall evaluation.**
- Under the standard reward, each of the 22 achievements gives +1 the first time it is unlocked in an episode. The achievements form a tech tree: collect wood → place a table → make a wood pickaxe or sword → collect stone → …
- Placing a table is therefore not an end point where a higher rate is always better, but an intermediate milestone on the way to later achievements: the sooner it is learned, the sooner later achievements can appear. Its success rate alone does not fully measure a method.
- We use three overall measures, computed on all 100 evaluation maps (50 training + 50 held-out):
  1. **Crafter score** (the official summary score of the Crafter paper): a geometric mean of the 22 achievement success rates. Any achievement at 0 pulls it down, so it rewards unlocking more kinds of achievements.
  2. **Achievements per episode**: a plain sum, dominated by frequent achievements.
  3. **Mean of the Crafter score curve**: each seed's average over all checkpoints from 0 to 250k, reported as the mean ± SD over 3 seeds. It reflects both how fast and how well the agent learns.
- Among the milestones, as agreed, we single out **collect wood** and **place table** as typical examples and also list the next steps, making a wood pickaxe and a wood sword.

![Figure 7](../../figures/extension/final/fig7_all_achievements.png)

*Figure 7: All-achievement evaluation (all 100 evaluation maps, 3 seeds pooled per method). Top row DreamerV3-12M, bottom row DreamerV3-1M. Columns, left to right: Crafter score, share of episodes that collect wood, share that place a table. Dashed lines are the original, dash-dot SI, solid RG-SI, grey PPO.*

| Method | Crafter score, mean of curve 0–250k (mean ± SD over 3 seeds) | Crafter score 20k–100k | Crafter score 240k–250k | Achievements per episode 20k–100k | Achievements per episode 240k–250k |
|---|---|---|---|---|---|
| PPO | 3.60 ± 0.11 | 3.42 | 4.99 | 4.14 | 5.16 |
| PPO-LSTM | 3.25 ± 0.12 | 2.95 | 4.08 | 3.86 | 4.60 |
| DQN (3-step) | 2.37 ± 0.08 | 1.96 | 3.87 | 2.58 | 4.84 |
| DreamerV3-12M (original) | 2.92 ± 0.20 | 2.67 | 3.67 | 3.87 | 5.33 |
| DreamerV3-12M + SI | 4.01 ± 0.41 | 3.51 | 5.79 | 4.29 | 5.73 |
| **DreamerV3-12M + RG-SI** | **4.11 ± 0.29** | **3.56** | **6.22** | **4.36** | **6.17** |
| DreamerV3-1M (original) | 1.92 ± 0.11 | 2.01 | 2.38 | 2.58 | 3.81 |
| DreamerV3-1M + SI | 2.72 ± 0.07 | 2.33 | 3.67 | 3.39 | 4.45 |
| **DreamerV3-1M + RG-SI** | **2.98 ± 0.20** | **2.44** | **4.33** | **3.48** | **4.67** |

*Data: [composite_table.md](../../results/analysis/extension/composite_table.md); per-achievement rates in [achievement_rates.csv](../../results/analysis/extension/achievement_rates.csv).*

**Milestones on the wood branch of the tech tree (all 100 maps, share of episodes that unlock the achievement):**

| Method | Collect wood, early → end | Place table, early → end | Wood pickaxe, end | Wood sword, end |
|---|---|---|---|---|
| PPO | 57% → 80% | 25% → 56% | 15% | 6% |
| DreamerV3-12M (original) | 55% → 84% | 9% → 58% | 0% | 0% |
| DreamerV3-12M + SI | 57% → 82% | 26% → 60% | 16% | 14% |
| **DreamerV3-12M + RG-SI** | 58% → **91%** | 27% → **72%** | **22%** | **20%** |
| DreamerV3-1M (original) | 30% → 42% | 3% → 1% | 0% | 0% |
| DreamerV3-1M + RG-SI | 39% → 62% | 12% → 33% | 7% | 6% |

*Early is 20k–100k steps, end is 240k–250k steps. These place-table rates include the training maps, so they are higher than the held-out-only numbers elsewhere.*

**Main findings:**

1. **The original DreamerV3-12M's tech tree stops at the table.** At the end of training it places a table about as often as PPO (58% vs 56%) and even unlocks slightly more achievements per episode (5.33 vs 5.16, mainly drinking water, 76% vs 56%, and defeating zombies, 30% vs 4%). But within 250k steps it never makes a wood pickaxe or sword (0%), so its Crafter score is only 3.67, below PPO's 4.99.
2. **With RG-SI, 12M overtakes PPO on overall performance.**
   - Mean of the Crafter score curve: 4.11 ± 0.29 vs 3.60 ± 0.11 for PPO and 2.92 ± 0.20 for the original. Per seed, 4.04 / 4.43 / 3.86, so every RG-SI seed is above every original seed (2.83 / 3.15 / 2.79) and every PPO seed (3.72 / 3.51 / 3.57).
   - At the end of training the Crafter score is 6.22 vs 4.99 for PPO; making a wood pickaxe and a wood sword reach about 20%, against 15% and 6% for PPO.
   - In figure 7a, after 40k steps RG-SI's Crafter score is above PPO at every checkpoint except 80k, 90k, 110k and 160k, where it is slightly lower.
   - Explanation: the table is learned about 40k steps earlier, which leaves more training time for the tools that follow. This is the sense in which, in a milestone-based task, learning sooner is better.
3. **The gate matters little for overall performance.** SI and RG-SI have Crafter score curve means of 4.01 ± 0.41 and 4.11 ± 0.29 and end-of-training scores of 5.79 and 6.22, within the spread between seeds. The gate's effect shows mainly in collecting wood and placing tables (91% vs 82%, 72% vs 60%).
4. **1M's overall ability improves but stays below PPO.** Its end-of-training Crafter score rises from 2.38 to 4.33 and wood collection from 42% to 62%, still below PPO (4.99, 80%).

![Figure 8](../../figures/extension/final/fig8_achievement_breakdown.png)

*Figure 8: Share of episodes that unlock each achievement (all 100 evaluation maps, 3 seeds pooled). Left column early (20k–100k steps), right column end of training (240k–250k steps); top row 12M, bottom row 1M. Grey PPO, hatched hollow bars the original, dotted light bars SI, filled bars RG-SI. Only achievements that some method reaches in at least 2% of episodes are shown.*

**Early learning across achievements (left column of figure 8).** The original DreamerV3 is not slow early on every achievement:
- **Where the original 12M is not slower than PPO early:** collecting saplings (92% vs 92%), waking up (92% vs 92%), drinking water (47% vs 41%), defeating zombies (6% vs 2%).
- **Where it lags early:** placing a table (9% vs 25%), placing a sapling (78% vs 88%; only 19% at 20k steps), making a wood pickaxe or sword (0% vs 6% and 3%). **All of these consume resources**, matching the diagnosis in section 1.3.
- **A brief dip in wood collection:** at 20k steps the original 12M collects wood in only 11% of episodes (PPO 48%) and recovers by 40k (figure 7b). Collecting wood itself consumes nothing; this dip coincides with the avoidance of tables and may mean the actor suppresses wood-related behaviour more broadly. We did not diagnose it separately. RG-SI is at 37% at 20k steps.
- **RG-SI brings the lagging achievements to PPO's level:** placing a table 27%, placing a sapling 92%, making a wood pickaxe or sword 3% and 4%.
- **The original 1M lags early on more achievements:** collecting saplings 67%, placing saplings 36%, drinking water 23%, all clearly below PPO. RG-SI brings collecting and placing saplings to 87% and 83%; drinking water changes little (23% → 26%).

**Reading notes.**
- The Crafter score varies a lot between single seeds (held-out Crafter scores of the three 12M RG-SI seeds at the end of training: 4.6, 6.6, 4.7). With 3 seeds, look at the curve mean and the per-seed values rather than only the pooled points.
- Within 250k steps, collecting stone and later achievements hardly appear (below 7% for every method), so the overall evaluation in practice measures the early tech tree and survival achievements.
- PPO-LSTM and DQN (3-step) ran on another machine and serve only as references.

### 4.7 Does DreamerV3 learn with fewer steps? It depends on whether the world model can predict the target reward (figure 9)

**Question.** This project's proposal and presentation both stated that model-based DreamerV3 should learn a task with fewer real environment steps. The main project's results sometimes support this and sometimes do not. Here we settle it with one consistent measure.

**Measure.** For each seed, the first step at which held-out place-table success reaches **20% at two consecutive checkpoints** (starts to learn) and **50%** (has largely learned). Only real environment steps are compared, not compute time. Sparse-reward results come from the main project's E5, first 250k steps only.

![Figure 9](../../figures/extension/final/fig9_steps_to_learn.png)

*Figure 9: Steps each seed needs to learn to place a table (held-out maps). (a) reaching 20%, (b) reaching 50%, both at two consecutive checkpoints. Above the horizontal line the standard reward, below it the sparse reward (target-only reward, episode ends at the first table). Each marker is one seed, the vertical bar the median of 3 seeds, a hollow triangle means not reached by 250k steps.*

| Reward | Method | Steps to 20% (per seed) | Steps to 50% (per seed) |
|---|---|---|---|
| Sparse | PPO | 60k / 30k / 40k | 90k / 70k / 90k |
| Sparse | PPO-LSTM | 40k / 30k / 50k | 120k / 110k / 180k |
| Sparse | DQN (3-step) | 70k / 50k / 70k | 100k / 90k / 90k |
| Sparse | **DreamerV3-12M** | **30k / 20k / 30k** | **60k / 50k / 40k** |
| Standard | PPO | 60k / 60k / 30k | 180k / not reached / 240k |
| Standard | PPO-LSTM | 30k / 40k / 60k | not reached in any seed |
| Standard | DQN (3-step) | 180k / not reached / 180k | not reached / not reached / 210k |
| Standard | DreamerV3-12M (original) | 70k / 80k / 130k | 220k / 200k / 210k |
| Standard | DreamerV3-12M + SI | 60k / 60k / 30k | 220k / not reached / 180k |
| Standard | **DreamerV3-12M + RG-SI** | **40k / 60k / 40k** | **160k / 190k / 190k** |

*Data: [steps_to_threshold.md](../../results/analysis/extension/steps_to_threshold.md). "Not reached" means not within 250k steps. For DreamerV3-1M see section 5: the original never reaches 20% within 250k steps; with RG-SI it does at 140k / 110k / 180k, all slower than PPO.*

**Four observations:**

1. **With the sparse reward, DreamerV3-12M needs the fewest steps.** Its median to 50% is 50k steps against 90k for the fastest model-free methods (PPO, DQN), about half. Here placing a table is the only reward, and the reward head learns it quickly.
2. **With the standard reward, the original DreamerV3-12M starts slowly and then catches up fast.** It needs 70k–130k steps to reach 20%, later than PPO (30k–60k) and PPO-LSTM (30k–60k), but only 80k–150k more steps to go from 20% to 50%. All 3 seeds reach 50% by 220k steps, while only 2 PPO seeds and no PPO-LSTM seed do so within 250k.
3. **With RG-SI, it starts as early as PPO and reaches 50% in the fewest steps of all standard-reward methods** (160k–190k).
4. **Other achievements follow the same pattern.** Under the standard reward, the original DreamerV3-12M already learns achievements that consume nothing faster than PPO: its drinking rate reaches 50% at 60k steps, PPO's at 160k (pooled curve over all 100 maps); at the end of training it drinks in 76% vs 56% of episodes and defeats zombies in 30% vs 4%. Only resource-consuming achievements are slow (section 4.6).

**Explanation (one consistent account).**
- DreamerV3's step efficiency comes from **reusing each real step many times**: each real step is replayed many times to train the world model (train ratio 128), and the actor then practises in imagination from those states.
- This reuse amplifies whatever signal the world model gives, right or wrong:
  - when the world model already predicts the reward of the target behaviour (the table under the sparse reward, drinking under the standard reward), it amplifies a correct signal, so DreamerV3 learns faster than model-free methods;
  - when the target reward is rare and its cost easy to predict (the table under the standard reward before about 100k steps), it amplifies a "cost without reward" signal, causing avoidance and making DreamerV3 slower than model-free methods.
- RG-SI gives the actor a training signal taken directly from real successes during this period, so the second case no longer slows learning and the step advantage returns.
- For the report, this can be stated as: **DreamerV3 learns with fewer steps provided its world model can already predict the reward of the target behaviour. Under the standard reward, the rare table reward breaks this condition for the first ~100k steps; RG-SI does not wait for the world model to learn it and so restores the advantage.**

**Limitations to state.**
- **Fewer steps is not less compute.** In the main project's T40 (P5, setup B), in the time DreamerV3-12M trained for 500k steps PPO trained for about 11.18M steps, and at the end its place-table success on unseen maps was 94.7% vs 75.3%. RG-SI adds about 15% training time. The conclusion of this section therefore applies only where real interaction is expensive and compute is comparatively cheap.
- **The sparse reward changes reward and termination together** (the episode ends at the first table), so it is not a reward-only comparison. Neither change touches the world model's structure, however, so neither affects the explanation based on whether the world model can predict the target reward.
- **It does not hold for 1M.** Even with RG-SI, DreamerV3-1M needs 110k–180k steps to reach 20%, slower than PPO. The small model's problem is not only the reward signal (section 4.1).
- **Limited evidence.** 3 seeds per method; checkpoints every 10k steps, so step counts are coarse; one environment and one target achievement.

---

## 5. Summary of key metrics

All numbers are on held-out maps; brackets are 95% Wilson intervals.
- "Early" pools the checkpoints at 20k–100k steps; "end of training" pools the 240k and 250k checkpoints.
- PPO-LSTM and DQN (3-step) ran on another machine (setup A) and serve only as references.

| Method | Seeds | First step with success ≥ 20% at two consecutive checkpoints (per seed) | First step at ≥ 50% (per seed) | Early success (20k–100k) | 20k–60k: share of episodes with wood that placed a table | Success at end of training (240k–250k) | Crafter score, early → end |
|---|---|---|---|---|---|---|---|
| PPO (background reference) | 3 | 60k / 60k / 30k | 180k / not reached / 240k | 24.8% [23–27] | 42% | 54.7% [49–60] | 3.2 → 4.9 |
| PPO-LSTM | 3 | 30k / 40k / 60k | Not reached in any seed | 21.0% [19–23] | 37% | 40.3% [35–46] | 2.9 → 4.1 |
| DQN (3-step) | 3 | 180k / not reached / 180k | Not reached / not reached / 210k | 0.7% [0–1] | 3% | 39.0% [34–45] | 1.9 → 3.8 |
| **DreamerV3-12M (original)** | 3 | 70k / 80k / 130k | 220k / 200k / 210k | 9.3% [8–11] | **1%** | 58.0% [52–63] | 2.7 → 3.6 |
| DreamerV3-12M + SI | 3 | 60k / 60k / 30k | 220k / not reached / 180k | 23.9% [22–26] | 41% | 49.3% [44–55] | 3.5 → 5.2 |
| **DreamerV3-12M + RG-SI** | 3 | **40k / 60k / 40k** | **160k / 190k / 190k** | **24.0% [22–26]** | **37%** | **64.0% [58–69]** | 3.4 → **5.7** |
| **DreamerV3-1M (original)** | 3 | Not reached in any seed | Not reached in any seed | 2.6% [2–4] | 15% | 1.7% [1–4] | 2.0 → 2.4 |
| DreamerV3-1M + SI | 3 | 200k / 110k / 100k | Not reached in any seed | 9.5% [8–11] | 24% | 24.7% [20–30] | 2.4 → 3.4 |
| **DreamerV3-1M + RG-SI** | 3 | **140k / 110k / 180k** | Not reached in any seed | **12.7% [11–15]** | **33%** | **28.7% [24–34]** | 2.5 → **3.7** |

*Table notes.*
- *"Not reached" means not at two consecutive checkpoints within 250k steps.*
- *The Crafter score here uses the held-out maps and differs slightly from the all-map numbers in section 4.6.*
- *Per-seed values: [per_seed_table.md](../../results/analysis/extension/per_seed_table.md); all-achievement measures: [composite_table.md](../../results/analysis/extension/composite_table.md).*

How to read the table:
- **Original DreamerV3-12M → + RG-SI.**
  - Early success: 9.3% → 24.0%.
  - Share of episodes with wood that placed a table: 1% → 37%.
  - End of training: 58.0% → 64.0% (intervals overlap; no drop); 50% is reached 20k–60k steps earlier; Crafter score 3.6 → 5.7.
- **+ RG-SI vs PPO.** Early success is 24.0% vs 24.8%, and the share of episodes with wood that placed a table is 37% vs 42%. On this task, DreamerV3's early disadvantage against PPO disappears; at the end of training both its success and its Crafter score are above PPO's.
- **Original DreamerV3-1M → + RG-SI.** End-of-training success rises from 1.7% to 28.7%, and all 3 seeds learn the task, though it stays below PPO.
- **SI vs RG-SI.** Equally effective early. At the end of training, 12M reaches 49.3% vs 64.0% (per seed 47 / 38 / 63% vs 64 / 65 / 63%), so the gate makes late training more stable; for 1M, RG-SI is slightly better early.

---

## 6. Findings and conclusions

1. **We identified a specific cause of DreamerV3's early lag.**
   - When many rewards are present and the target reward is rare, the reward head learns that reward (at about 100k steps) later than it appears in real experience.
   - Because the DreamerV3 actor learns only in imagination, an action that looks costly and unrewarded in imagination is avoided.
   - The measured symptoms are twofold. Only 1% of episodes with wood contain a placed table (3 seeds). At real states just before a placement, the actor picks this action with 1/70 of the uniform probability (one run, R24).
   - Model-free PPO does not show this behaviour.
2. **RG-SI fixes the problem.**
   - DreamerV3-12M's early success rises from 9.3% to 24.0%, matching PPO.
   - In every seed, the first step at which success reaches 20% at two consecutive checkpoints comes 20k–90k steps earlier.
   - Late training does not suffer: 64.0% vs 58.0% at 240k–250k steps (intervals overlap), with all 3 seeds at 63%–65%; 50% is also reached 20k–60k steps earlier.
   - DreamerV3-1M goes from failing in all 3 seeds to learning the task in all 3 seeds.
3. **RG-SI bypasses rather than corrects imagination, and this sets off a loop.**
   - RG-SI leaves the world model unchanged, so the wrong imagined signal remains, but it no longer dominates the actor.
   - Once avoidance stops, more real successes are collected, and the reward head learns the reward about 20k steps earlier (single-run result).
   - This returns to the original motivation of making the world model reliable sooner, but it does so by changing the data the actor collects rather than the world model's training.
4. **Self-imitation itself drives the early effect; the gate mainly matters late in training at 12M.**
   - Fixed-weight SI is as effective as RG-SI early (12M early success 23.9% vs 24.0%).
   - At the end of training, 12M with SI reaches 49.3% [44–55] and with RG-SI 64.0% [58–69]; per seed 47% / 38% / 63% vs 64% / 65% / 63%. Two SI seeds are clearly lower, directly because fewer episodes collect wood. Since SI varies widely between seeds, this is moderate evidence.
   - For 1M, RG-SI is slightly better than SI early, and the end-of-training intervals overlap.
   - The weight g does fall as the reward head becomes accurate, more slowly for 1M; the 3 seeds' g curves nearly coincide.
5. **The improvement is not limited to tables.** Placing saplings and making wood swords, which also consume resources, improve as well; drinking water, which costs nothing, does not change for 12M and is slightly higher for 1M.
6. **Overall performance rises, and 12M overtakes PPO.** The Crafter score over all 22 achievements at the end of training rises from 3.67 to 6.22 for 12M (PPO 4.99), and the mean over the 0–250k curve from 2.92 to 4.11 (PPO 3.60), with every RG-SI seed above every original and PPO seed. The original's tech tree stops at the table (wood pickaxe and sword at 0%); RG-SI brings them to about 20%. The gate matters little for the overall score.
7. **"Learning with fewer steps" has a clear precondition.** Whether DreamerV3 needs fewer steps than model-free methods depends on whether its world model can predict the reward of the target behaviour. With the sparse reward it needs about half PPO's steps to reach 50%; with the standard reward the original starts later than PPO, while with RG-SI it starts as early and reaches 50% first. This concerns real environment steps, not compute, and does not apply to 1M.

**Status of the hypotheses:**
- **H1: supported.** Behavioural results with 3 seeds each for 12M and 1M, plus single-run mechanism measurements.
- **H2: partly supported for 12M.** SI is lower late in training (2 of 3 seeds) while RG-SI does not drop and is consistent across its 3 seeds. However, one SI seed matches RG-SI, the seeds vary widely, and the link between SI's direct shortfall (fewer episodes with wood) and "being pulled towards past behaviour" was not measured directly. For 1M the gate matters less.
- **H3: partly supported.**
  - For 1M, g stays high for a long time, and RG-SI lets 1M learn the task. An inaccurate reward head that leaves the imagined signal unusable is therefore one reason 1M fails.
  - But 1M still collects wood less often than 12M and does not reach 12M's success. This points to remaining limits in representation or perception that RG-SI cannot make up for.

---

## 7. Possible applications and limitations

### 7.1 Tasks where RG-SI may help (speculative, not tested)

RG-SI is most likely to help when all of the following hold:
1. Real interaction is expensive, so the sample efficiency of model-based methods matters.
2. The key reward is rare, while small frequent rewards are common.
3. The cost of an action (resources, time, risk) is easy for the world model to predict, but its reward is hard to predict.
4. Real successes occasionally occur early in training.

Examples:
- **Robotic manipulation and assembly.** Successes are rare and real-robot interaction is expensive, so an occasional success should be used immediately rather than after the world model has learned the success signal.
- **Reusing a trained world model for a task with a different reward.** The dynamics and costs are already learned, but the new task's reward must be learned from scratch: costs are known, rewards are not.
- **Multi-step decisions that require investing resources before any return.** Examples include crafting games, inventory and production scheduling, and budget allocation. The cost of investing is visible immediately, while the return is delayed and rare.
- **Settings where only a small world model can be deployed.** The reward head may stay inaccurate for a long time, and g then stays high, as in the DreamerV3-1M results.

Cases where it may not help:
- **Frequent, easy-to-predict rewards.** g falls quickly and has almost no effect.
- **Successes that never occur.** There is nothing to imitate, and a dedicated exploration method is needed.
- **Highly stochastic environments.** A lucky outcome may be imitated as if it were a good action.

### 7.2 Limitations and open work

- **One environment and one target** (Crafter, place_table). The evidence that other actions benefit comes only from placing saplings and making wood swords in the same environment; generality across environments was not tested.
- **Few seeds.** 3 seeds per method. For 12M, SI varies widely between seeds (38%–63% at the end of training), so more seeds are needed to settle the gate's role; Wilson intervals ignore between-seed variance.
- **Training stops at 250k steps.** The main project trained the original to 500k steps; whether RG-SI keeps its advantage after 250k, or the original catches up, was not tested. Collecting stone and later achievements hardly appear within 250k steps.
- **12M + RG-SI seeds 1 and 2 were resumed** (section 3). Their 0–150k evaluations are identical before and after the resume, and the resumed run differs from an uninterrupted one only around the restart point.
- **Simplified mechanism measurements.**
  - Each method has one run (R24 for the original, seed 0 for RG-SI), with 64 states per checkpoint.
  - The actor probe imagines only one step ahead and samples each action once. A stricter version would use the full 15-step imagination and λ-returns, repeated over several seeds.
- **g is insensitive to rare rewards** (section 4.5). A version computed per reward type has not been tried.
- **No tuning.**
  - λ_SI = 1 and the event threshold 0.5 are fixed.
  - The threshold depends on Crafter's reward scale (+1 for achievements, ±0.1 for health) and would need to become a relative threshold in other environments.
- **"Learning with fewer steps" compares environment steps only.** DreamerV3 is much slower in compute time (section 4.7), and RG-SI was not compared with PPO at equal training time.
- **No comparison with other fixes.**
  - Examples include up-weighting rare rewards in the reward head's loss, or prioritised replay such as Curious Replay so that the reward head learns rare rewards sooner.
  - Those methods change the world model while RG-SI changes the actor, so they may be complementary; this was not tested.
- **Baselines come from the main project.**
  - The original DreamerV3 ran on the same machine with the same configuration as the new runs, but in a different batch.
  - PPO-LSTM and DQN (3-step) ran on a different machine and serve only as references.

---

## 8. Figure index for the final report

All image links are relative paths. "Main" figures are suggested for the main text; "supplementary" figures for the appendix or as alternatives.

| Figure | What it shows | Suggested report section | Main / supplementary | Reading notes |
|---|---|---|---|---|
| [figB0_standard_recap.png](../../figures/extension/brief/figB0_standard_recap.png) | All five algorithms in the main project's standard-reward experiment: success curves, early vs end-of-training success, share of episodes with wood that placed a table | Motivation | Main | 500k steps, 3 seeds pooled; all lines solid; PPO-LSTM and DQN ran on another machine |
| [fig0_recap_base_study.png](../../figures/extension/final/fig0_recap_base_study.png) | Standard vs sparse reward in the main project | Motivation or Appendix | Supplementary | All lines solid; 12M after 250k steps comes from the resumed run R14; 1M has no sparse run |
| [fig1_problem.png](../../figures/extension/final/fig1_problem.png) | First 250k steps: success, share of episodes with wood that placed a table, sparse comparison | Motivation | Supplementary (overlaps with figB0) | All DreamerV3 lines are the original, dashed; dotted line is the untrained policy |
| [fig2a_dreamerv3_original.png](../../figures/extension/final/fig2a_dreamerv3_original.png) | Original DreamerV3 training procedure | Method | Supplementary | Same layout as fig2b, for side-by-side comparison |
| [fig2b_dreamerv3_rgsi.png](../../figures/extension/final/fig2b_dreamerv3_rgsi.png) | Structure and data paths with RG-SI added | Method | Main | Orange parts are new; the thick orange line is the only new gradient and reaches only the actor |
| [figB1_main_results.png](../../figures/extension/brief/figB1_main_results.png) | 12M early success and 1M end-of-training success, with every seed's value | Results | Main | 3 seeds per method; bars in (b)(d) pool 3 seeds, dots are single seeds |
| [fig4_main_results.png](../../figures/extension/final/fig4_main_results.png) | 12M and 1M success, share of episodes with wood that placed a table, Crafter score | Results or Appendix | Supplementary | 3 seeds pooled per method |
| [figB2_mechanism_loop.png](../../figures/extension/brief/figB2_mechanism_loop.png) | Behaviour → actor choice probability → successes in the replay buffer → reward-head prediction | Results (mechanism) | Main | (a) 3 seeds; (b)–(d) one run per method (original R24, RG-SI seed 0) |
| [fig3_mechanism.png](../../figures/extension/final/fig3_mechanism.png) | Mechanism diagnostics, including the imagined advantage of placing a table in panel (d) | Results or Appendix | Supplementary | One run per method; the probe imagines one step; (c)(d) include points at 150k and 250k |
| [fig5_gate_ablation.png](../../figures/extension/final/fig5_gate_ablation.png) | SI (fixed weight) vs RG-SI, and the weight g over training | Ablation | Main | 3 seeds per method; SI varies widely between seeds, see per_seed_table for per-seed values |
| [fig6_other_achievements.png](../../figures/extension/final/fig6_other_achievements.png) | Placing saplings, making wood swords, drinking water (control) | Results (supplementary) or Limitations | Supplementary | The drinking control is not clean for 1M |
| [fig7_all_achievements.png](../../figures/extension/final/fig7_all_achievements.png) | All-achievement evaluation: Crafter score, collecting wood, placing a table | Results (overall performance) | Main | All 100 evaluation maps; dashed original, dash-dot SI, solid RG-SI |
| [fig8_achievement_breakdown.png](../../figures/extension/final/fig8_achievement_breakdown.png) | Share of episodes unlocking each achievement, early and at the end of training | Results or Appendix | Supplementary | All 100 evaluation maps; only achievements some method reaches in at least 2% of episodes |
| [fig9_steps_to_learn.png](../../figures/extension/final/fig9_steps_to_learn.png) | Steps each seed needs to reach 20% and 50%, standard vs sparse reward | Discussion ("learning with fewer steps") | Main | Environment steps only, not compute; the sparse reward changes reward and termination together |

## 9. Supplementary results

| File | Contents |
|---|---|
| [summary_table.md](../../results/analysis/extension/summary_table.md) | Summary table for all methods, 3 seeds each |
| [composite_table.md](../../results/analysis/extension/composite_table.md) / [composite_table.csv](../../results/analysis/extension/composite_table.csv) | All-achievement measures: Crafter score curve mean, early and end-of-training Crafter score, achievements per episode, and the wood-branch milestones (section 4.6) |
| [achievement_rates.csv](../../results/analysis/extension/achievement_rates.csv) | Share of episodes unlocking each of the 22 achievements, early and at the end of training, per method (figure 8) |
| [steps_to_threshold.md](../../results/analysis/extension/steps_to_threshold.md) / [steps_to_threshold.csv](../../results/analysis/extension/steps_to_threshold.csv) | Steps each seed needs to reach 20% and 50%, including the sparse reward (section 4.7, figure 9) |
| [per_seed_table.md](../../results/analysis/extension/per_seed_table.md) / [per_seed_table.csv](../../results/analysis/extension/per_seed_table.csv) | Per-seed success, share of episodes with wood that placed a table, first step at 20% on two consecutive checkpoints, and Crafter score, with episode counts in brackets |
| [ext_curves_table.md](../../results/analysis/extension/ext_curves_table.md) | Curve values at the main steps (20k, 40k, …, 250k): success, wood collection and more. It uses the old names from the experiment logs: V1 = SI, V2 = RG-SI |
| [diag_actor_probe.csv](../../results/analysis/extension/diag_actor_probe.csv) | Actor probe (figure 3c–d, figB2b): probability of choosing to place a table, share of states with below-average imagined advantage, per checkpoint |
| [diag_reward_head_place_table.csv](../../results/analysis/extension/diag_reward_head_place_table.csv) | Reward-head error and prediction at the 48 real place-table events, share predicted above 0.5, and event counts in each run's own replay buffer (figure 3a–b, figB2c–d) |
| [diag_gate_internals.csv](../../results/analysis/extension/diag_gate_internals.csv) | The weight g, share of steps with positive advantage, self-imitation loss and actor loss for every SI and RG-SI run (figure 5c) |

---

## Appendix: reproduction and files

| Item | Location |
|---|---|
| DreamerV3 patch (self-imitation and weight g) | `third_party/patches/dreamerv3-sil-actor-branch-agent.patch`, `...-configs.patch`; description: entry 2 of `third_party/PATCHES.md` |
| Experiment configs | `configs/ext_sil_v{1,2}_size{12m,1m}_250k.yaml`, `configs/ext_sil_v2_size12m_150k.yaml` (v1 = SI, v2 = RG-SI) |
| Run queue (GPU and memory guard, automatic resume after interruption, extending a finished 150k run to 250k) | `scripts/run_ext_queue.py` |
| New results | `results/ext_sil_standard_250k/` |
| Diagnostic tools and data | `scripts/ext_reward_head_check.py` (reward-head check; data in `results/analysis/step0_reward_head/`), `scripts/ext_imagined_advantage_probe.py` (actor and imagined-advantage probe) |
| Figures and tables | `plots/ext_final_figures.py` (result figures, summary table, per-seed table, diagnostic CSVs), `plots/ext_architecture.py` (architecture diagrams), `plots/ext_brief_figures.py` (brief figures) → `figures/extension/final/`, `figures/extension/brief/`, `results/analysis/extension/` |

- To run one configuration: `venv_dreamer/bin/python scripts/run_dreamer_experiment.py --config configs/ext_sil_v2_size12m_250k.yaml --seed 0`.
- To extend a 150k run to 250k: put `["configs/ext_sil_v2_size12m_250k.yaml", 1, {"extend_from": "configs/ext_sil_v2_size12m_150k.yaml"}]` in the queue plan and run `venv_dreamer/bin/python scripts/run_ext_queue.py --plan <plan.json>`. Metadata from before and after the resume is kept in the result folder as `meta_part1.json`, `execution_part1.json` and the `extension` field of `execution.json`.
- To regenerate the figures, run each of:
  - `venv_baseline/bin/python plots/ext_final_figures.py`
  - `venv_baseline/bin/python plots/ext_architecture.py`
  - `venv_baseline/bin/python plots/ext_brief_figures.py`

## References

- Hafner et al. *Mastering Diverse Domains through World Models* (DreamerV3). https://arxiv.org/abs/2301.04104
- Hafner. *Benchmarking the Spectrum of Agent Capabilities* (Crafter), ICLR 2022. https://arxiv.org/abs/2109.06780
- Oh, Guo, Singh, Lee. *Self-Imitation Learning.* ICML 2018. https://arxiv.org/abs/1806.05635
- Buckman, Hafner, Tucker, Brevdo, Lee. *Sample-Efficient Reinforcement Learning with Stochastic Ensemble Value Expansion.* NeurIPS 2018. https://arxiv.org/abs/1807.01675
- Janner, Fu, Zhang, Levine. *When to Trust Your Model: Model-Based Policy Optimization.* NeurIPS 2019. https://arxiv.org/abs/1906.08253
- Ma et al. *Contrastive Variational Reinforcement Learning for Complex Observations* (CVRL). CoRL 2020. https://arxiv.org/abs/2008.02430
