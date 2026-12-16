# Reliability-Gated Self-Imitation (RG-SI): letting DreamerV3 use real successes before its world model is reliable

> **Extension study, detailed document (2026-12-16).** English counterpart of [extension_research_doc.md](extension_research_doc.md). It is organised as problem → design → experiments → conclusions and is meant as source material for the final report.
> - Two-minute summary: [extension_research_doc_brief_en.md](extension_research_doc_brief_en.md).
> - Figures are produced by `plots/ext_final_figures.py`, `plots/ext_architecture.py` and `plots/ext_brief_figures.py`.
> - All numbers come from [summary_table.md](../../results/analysis/extension/summary_table.md) and the result data.
>
> **Figure conventions.**
> - Each algorithm keeps one colour across its versions: DreamerV3-12M dark blue, DreamerV3-1M light blue.
> - Line style marks the version: the original DreamerV3 is dashed, + RG-SI is solid, and + SI (self-imitation with the weight fixed at 1) is dash-dot.
> - Model-free methods are solid lines: PPO dark grey, PPO-LSTM green, DQN (3-step) amber.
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
- **Results.**
  - **DreamerV3-12M.** The place-table success rate over 20k–100k steps rises from 9.3% to 24.0% (3 seeds), matching PPO's 24.8%. Only seed 0 was trained to 250k steps; on that seed, late-training success does not drop (63% vs 64%).
  - **DreamerV3-1M.** The model previously failed to learn the task. With RG-SI it learns the task in all 3 seeds, and success at 240k–250k steps rises from 1.7% to 28.7%.
  - **Other achievements.** Two other achievements that also consume a resource, placing a sapling and making a wood sword, improve as well.
- **Evidence limits.** Whether the gate itself helps rests on a single seed with overlapping confidence intervals, so we can only say that it may help.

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
2. Early training is when real interaction is most expensive and sample efficiency matters most, and sample efficiency is the main selling point of model-based methods.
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
- **Why vary the weight at all?** Once the world model is reliable, imagination can provide a better training signal than limited past experience, and imitating the past at full weight may pull the policy towards past behaviour. The results in section 4.3 are consistent with this, but rest on a single seed.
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
3. We test it at two model sizes and use a fixed-weight SI control to separate, tentatively, the effect of self-imitation itself from that of the weighting. The latter rests on a single seed.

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
| **DreamerV3-12M + RG-SI** | **Our method** | 3–6 | Seed 0 to 250k, seeds 1 and 2 to 150k | New |
| DreamerV3-12M + SI | Tests the gate: self-imitation only, weight fixed at 1 | 5 | 1 (seed 0) / 250k | New |
| DreamerV3-1M | Small-model main comparison (tests H3) | 4–6 | 3 / 250k | Main project R15 |
| **DreamerV3-1M + RG-SI** | Our method on the small model | 4–6 | 3 / 250k | New |
| DreamerV3-1M + SI | Tests the gate on the small model | 5 | 1 (seed 0) / 250k | New |
| PPO | Background reference for early learning speed only | 0, 1, 4, 6 | 3 / 250k (500k in figure 0) | Main project R16 |
| PPO-LSTM, DQN (3-step) | Base-study recap, showing that early avoidance is specific to DreamerV3 | 0 and 1 only | 3 / 500k | Main project R17, R18 |

**Why these comparisons.**
- The question is why DreamerV3 lags early and whether this can be fixed, so the main comparison is the original DreamerV3 on the same machine with the same configuration.
- PPO is the fastest model-free learner early in training. It serves as a background reference for how fast early learning can be, not as a competitor to beat.
- PPO-LSTM and DQN (3-step) are not faster than PPO early on and were run on a different machine. They appear only in the recap and the problem figures (0 and 1), to show that avoidance is specific to DreamerV3.
- DreamerV3-1M is required as the comparison for H3.

**Controlled variables.**
- The new runs change only `agent.loss_scales.sil = 1.0` and `agent.sil_gate`.
- Everything else matches the main comparison: size config, batch 16 × 64, train ratio 128, replay 100k, fp32, JAX 0.6.2, the same machine (setup C) and the same evaluation maps.
- λ_SI = 1 and the event threshold 0.5 were fixed before any results were seen.
- All runs train from scratch; none continue from an existing checkpoint.

**Training length.**
- The early effect appears at 20k–100k steps, while SI and RG-SI can differ only after g has fallen (after about 100k steps).
- 12M seed 0 and all 1M runs therefore train to 250k steps, the end point of R13.
- With a single GPU, 12M + RG-SI seeds 1 and 2 train to 150k steps. This covers the early window and tests whether the early effect replicates, but after 150k the 12M + RG-SI curves contain seed 0 only.

**Main metrics.**
- **Early.**
  - Place-table success pooled over 20k–100k steps.
  - The first step at which success reaches **20% at two consecutive checkpoints**, per seed.
  - At 20k–60k steps, the share of episodes that collected wood and also placed a table, a direct measure of avoidance.
- **Late.** Success pooled over the 240k and 250k checkpoints, the main project's definition of final.
- **Overall.** Crafter score, as defined in the Crafter paper: a geometric mean of the success rates of the 22 achievements, more sensitive to rare achievements.
- **Mechanism.** The weight g, the reward head's prediction at table events, and the actor's probability of choosing to place a table.

---

## 4. Results and analysis

### 4.1 Main result: the early lag disappears, and 12M does not drop late in training on seed 0 (figure 4)

![Figure 4](../../figures/extension/final/fig4_main_results.png)

*Figure 4: Before and after RG-SI. Top row DreamerV3-12M, bottom row DreamerV3-1M. Columns, left to right: place-table success; share of episodes that collected wood and placed a table; Crafter score.*
- *Dashed lines are the original model, solid lines of the same colour add RG-SI, and the solid grey line is PPO (background reference).*
- *Each line pools the seeds available at that step. The vertical dotted line in the top row marks 150k steps, after which 12M + RG-SI has seed 0 only.*
- *Per-seed values: [figB1_main_results.png](../../figures/extension/brief/figB1_main_results.png) and [per_seed_table.md](../../results/analysis/extension/per_seed_table.md).*

**DreamerV3-12M (top row): RG-SI removes the original model's early period of almost no table placement.**

- **Every seed reaches 20% earlier.** The first step at which success reaches 20% at two consecutive checkpoints moves from 70k / 80k / 130k to 40k / 60k / 40k steps (seeds 0 / 1 / 2), i.e. 20k–90k steps earlier. The original seed 2 is still at 0–8% at 120k steps; the RG-SI seed 2 reaches 32% at 40k steps.
- **Early success matches PPO.**
  - Pooled over 20k–100k steps, RG-SI reaches **24.0%** [22–26] and PPO 24.8% [23–27]; the intervals overlap.
  - The original reaches only 9.3% [8–11], whose interval overlaps neither.
  - Per seed, RG-SI gives 24.7% / 20.9% / 26.4% and the original 12.9% / 14.9% / 0.2%, so every RG-SI seed is above every original seed.
- **Avoidance disappears.** At 20k–60k steps, the share of episodes that collected wood and placed a table is **37%** with RG-SI, 1% for the original and 42% for PPO.
- **No late drop on seed 0.**
  - Only seed 0 was trained to 250k steps, so late training is compared on the same seed: at 240k–250k steps, original seed 0 reaches 63% [53–72] and RG-SI seed 0 reaches 64% [54–73].
  - The original's 3-seed pooled value, 58.0% [52–63], should not be compared directly with a single seed.
- **Crafter score.** Apart from step 0, RG-SI is never below the original at any checkpoint; after 150k steps RG-SI has seed 0 only.
- **The gain is concentrated early.** Once the original "suddenly learns" at about 80k steps, the two have broadly similar success. RG-SI fixes the early period in which the original almost never places a table.

**DreamerV3-1M (bottom row): RG-SI lets the small model learn a task it could not learn.**

- **All 3 seeds learn.** No original seed reaches 20% at two consecutive checkpoints within 250k steps; the RG-SI seeds do so at 140k / 110k / 180k steps.
- **Final success.** At 240k–250k steps, success rises from **1.7% to 28.7%** (95% intervals [1–4] and [24–34], not overlapping). Per seed: 0% / 1% / 4% vs 29% / 33% / 24%.
- **Less avoidance.** At 20k–60k steps, the share of episodes that collected wood and placed a table rises from 15% to 33%.
- **Crafter score.** Higher at every checkpoint after step 0; 3.6 vs 2.4 at 250k steps.
- **Still clearly below 12M.** 1M + RG-SI stays below 12M (28.7% vs 58%–63% for the original 12M). One reason is the prerequisite: at 240k–250k steps,
  - 1M + RG-SI collects wood in 53% of episodes, against 86% for 12M + RG-SI (seed 0);
  - among episodes with wood, the two place a table in 54% and 74% respectively.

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

*Figure 5: Gate ablation. Every curve is seed 0 only: SI was trained with one seed per model size, and the original and RG-SI curves also use seed 0 for a same-seed comparison.*
- *(a) 12M place-table success; (b) 1M place-table success. Dashed lines are the original, dash-dot lines SI (weight fixed at 1), solid lines RG-SI.*
- *(c) The weight g during training; for SI it is constant at 1.*

- **Both remove early avoidance.** For 12M seed 0 at 20k–60k steps, the share of episodes that collected wood and placed a table is 32% for SI, 43% for RG-SI and 3% for the original seed 0. Most of the effect therefore comes from self-imitation itself.
- **SI is lower on the target task late in training, but the evidence is limited.**
  - For 12M at 240k–250k steps, SI reaches **47%** [38–57], RG-SI **64%** [54–73] and original seed 0 63% [53–72].
  - The SI and RG-SI intervals **overlap** and there is only one seed, so we can only say that the gate **may help**.
  - A possible explanation: compared with original seed 0, the SI agent collects wood in fewer episodes (85% → 71%) and makes wood pickaxes more often (16% vs 0%). Fixed-weight self-imitation keeps reinforcing every action that was once better than expected, so wood is diverted into tools.
- **The weight g behaves as designed** (figure 5c).
  - 12M: g falls from 0.96 at the start of training to 0.43 at 40k steps and 0.21 at 240k steps.
  - 1M: its reward head stays weak, so g falls much more slowly and is still 0.43 at 240k steps. This matches H3: the less reliable the model, the more the agent relies on real experience.
- **On 1M, RG-SI is better than SI early on** (both seed 0).
  - First step at which success reaches 20% at two consecutive checkpoints: 140k vs 200k.
  - Success at 20k–100k steps: 12.9% vs 7.6%.
  - At the end of training the two are close: 29% [21–39] vs 27% [19–36].

### 4.4 Other achievements: placing saplings and making wood swords improve too (figure 6)

![Figure 6](../../figures/extension/final/fig6_other_achievements.png)

*Figure 6: Other achievements. The left two columns consume a resource: placing a sapling uses one sapling, and making a wood sword uses wood next to a table. The right column, drinking water, costs nothing and serves as a control. Dashed lines are the original, solid lines add RG-SI, grey is PPO. The vertical dotted line in the top row marks 150k steps, after which 12M + RG-SI has seed 0 only.*

The new loss is not specific to tables: any action whose real outcome was better than expected is imitated, and g uses all achievement rewards. We therefore checked the three achievements in figure 6:

- **Placing a sapling** shows the same kind of early drop as placing a table.
  - The original 12M falls to 17% at 20k steps.
  - The original 1M falls to 10% at 40k steps and recovers only at about 120k steps.
  - With RG-SI neither drop occurs (12M 88% at 20k steps, 1M 73% at 40k steps).
- **Making a wood sword** is one step further down the tool chain.
  - The original 12M stays near 0.
  - RG-SI 12M reaches 11% at 150k steps (3 seeds), and seed 0 reaches 32% at 240k–250k steps.
  - PPO's pooled curve peaks at about 9%.
- **Drinking water** is the control, since it consumes nothing.
  - 12M shows no consistent direction. Before 150k steps (3 seeds), RG-SI is slightly higher at 20k–40k steps and slightly lower at 60k–150k steps. The same-seed comparison at 240k–250k steps (seed 0) gives 64% for the original and 74% for RG-SI.
  - 1M with RG-SI is slightly higher from about 80k steps (63% vs 54% at 250k steps).
  - The claim that only resource-consuming actions are affected therefore does not fully hold for 1M.
- **Crafter score** is higher for both 12M and 1M, early and late (right column of figure 4).

These results show that the improvement is not limited to tables. However, they rest on two examples, placing saplings and making wood swords, in a single environment.

### 4.5 Other findings, including negative results

- **The weight g is not sensitive to rare rewards.**
  - g is the mean error over all achievement rewards in the batch, so it is dominated by frequent rewards such as waking up and collecting saplings.
  - For 12M, g has already fallen to 0.59 at 20k steps, when the reward head still predicts only about 0.05 for a table; that prediction improves only after 80k steps.
  - In other words, g starts to reduce self-imitation before the rare reward has been learned. Computing g separately per reward type may work better; we did not test this.
- **Some achievements decline.**
  - For 1M at 20k–100k steps, defeating a zombie falls from 6.3% to 1.5% (at 240k–250k steps it is 2.3% vs 5.0%).
  - For 12M at 240k–250k steps, it is 28% for the original (3 seeds) vs 21% for RG-SI (seed 0).
  - Self-imitation changes how the agent divides its behaviour across achievements.
- **SI has the highest Crafter score but lower success on the target task.**
  - At 240k–250k steps, seed 0 Crafter scores are 5.3 for SI, 4.6 for RG-SI and 3.3 for the original.
  - SI has non-zero success on more rare achievements. There is a trade-off between exploring more broadly and doing better on the target task, and the fixed weight leans towards the former.
- **Training overhead is about 15%** (section 2.4).

---

## 5. Summary of key metrics

All numbers are on held-out maps; brackets are 95% Wilson intervals.
- "Early" pools the checkpoints at 20k–100k steps; "end of training" pools the 240k and 250k checkpoints.
- PPO-LSTM and DQN (3-step) ran on another machine (setup A) and serve only as references.

| Method | Seeds | First step with success ≥ 20% at two consecutive checkpoints (per seed) | Early success (20k–100k) | 20k–60k: share of episodes with wood that placed a table | Success at end of training (240k–250k) | Crafter score, early → end |
|---|---|---|---|---|---|---|
| PPO (background reference) | 3 | 60k / 60k / 30k | 24.8% [23–27] | 42% | 54.7% [49–60] | 3.2 → 4.9 |
| PPO-LSTM | 3 | 30k / 40k / 60k | 21.0% [19–23] | 37% | 40.3% [35–46] | 2.9 → 4.1 |
| DQN (3-step) | 3 | 180k / not reached by 250k / 180k | 0.7% [0–1] | 3% | 39.0% [34–45] | 1.9 → 3.8 |
| **DreamerV3-12M (original)** | 3 | 70k / 80k / 130k | 9.3% [8–11] | **1%** | Seed 0 only: 63.0% [53–72] | 2.7 → 3.3 (seed 0) |
| DreamerV3-12M + SI | 1 | 60k | 21.8% [18–26] | 32% | Seed 0 only: 47.0% [38–57] | 3.4 → 5.3 |
| **DreamerV3-12M + RG-SI** | 3 | **40k / 60k / 40k** | **24.0% [22–26]** | **37%** | Seed 0 only: 64.0% [54–73] | 3.4 → 4.6 (seed 0) |
| **DreamerV3-1M (original)** | 3 | Not reached by 250k in any seed | 2.6% [2–4] | 15% | 1.7% [1–4] | 2.0 → 2.4 |
| DreamerV3-1M + SI | 1 | 200k | 7.6% [5–10] | 23% | 27.0% [19–36] | 2.3 → 3.8 |
| **DreamerV3-1M + RG-SI** | 3 | **140k / 110k / 180k** | **12.7% [11–15]** | **33%** | **28.7% [24–34]** | 2.5 → 3.7 |

*Table notes.*
- *The end-of-training columns of the three 12M rows use seed 0 only, because only seed 0 of 12M + RG-SI was trained to 250k steps.*
- *The original 12M's 3-seed values are 58.0% [52–63] for success and 3.6 for the Crafter score; the original 12M row in [summary_table.md](../../results/analysis/extension/summary_table.md) uses these 3-seed numbers.*
- *Per-seed values: [per_seed_table.md](../../results/analysis/extension/per_seed_table.md).*

How to read the table:
- **Original DreamerV3-12M → + RG-SI.**
  - Early success: 9.3% → 24.0%.
  - Share of episodes with wood that placed a table: 1% → 37%.
  - End of training on seed 0: 63% → 64%, no drop.
- **+ RG-SI vs PPO.** Early success is 24.0% vs 24.8%, and the share of episodes with wood that placed a table is 37% vs 42%. On this task, DreamerV3's early disadvantage against PPO disappears.
- **Original DreamerV3-1M → + RG-SI.** End-of-training success rises from 1.7% to 28.7%, and all 3 seeds learn the task.
- **SI vs RG-SI.** Both work early. At the end of training, 12M reaches 47% vs 64%, but with one seed and overlapping intervals the gate can only be said to possibly help.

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
   - Late in training, only seed 0 can be compared, and it does not drop (63% vs 64%).
   - DreamerV3-1M goes from failing in all 3 seeds to learning the task in all 3 seeds.
3. **RG-SI bypasses rather than corrects imagination, and this sets off a loop.**
   - RG-SI leaves the world model unchanged, so the wrong imagined signal remains, but it no longer dominates the actor.
   - Once avoidance stops, more real successes are collected, and the reward head learns the reward about 20k steps earlier (single-run result).
   - This returns to the original motivation of making the world model reliable sooner, but it does so by changing the data the actor collects rather than the world model's training.
4. **The gate may help, but the evidence is insufficient.**
   - Fixed-weight SI also removes early avoidance.
   - At the end of training, 12M with SI reaches 47% [38–57] and with RG-SI 64% [54–73]. The intervals overlap, and each model size has one seed.
   - The weight g does fall as the reward head becomes accurate, and more slowly for 1M.
5. **The improvement is not limited to tables.**
   - Placing saplings and making wood swords, which also consume resources, improve as well.
   - Drinking water, which costs nothing, shows no consistent change for 12M and is slightly higher for 1M.
   - These examples come from a single environment.

**Status of the hypotheses:**
- **H1: supported.** Behavioural results with 3 seeds each for 12M and 1M, plus single-run mechanism measurements.
- **H2: not confirmed.** The direction matches H2 (SI is lower late in training while RG-SI is not), but there is one seed per model size and the intervals overlap.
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
- **Few seeds.**
  - Only seed 0 of 12M + RG-SI was trained to 250k steps; seeds 1 and 2 stop at 150k. The claim of no late drop therefore rests on one seed, and the 12M curves in figures 4 and 6 have different seed counts before and after 150k steps.
  - The SI control has one seed per model size.
- **Simplified mechanism measurements.**
  - Each method has one run (R24 for the original, seed 0 for RG-SI), with 64 states per checkpoint.
  - The actor probe imagines only one step ahead and samples each action once. A stricter version would use the full 15-step imagination and λ-returns, repeated over several seeds.
- **g is insensitive to rare rewards** (section 4.5). A version computed per reward type has not been tried.
- **No tuning.**
  - λ_SI = 1 and the event threshold 0.5 are fixed.
  - The threshold depends on Crafter's reward scale (+1 for achievements, ±0.1 for health) and would need to become a relative threshold in other environments.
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
| [figB1_main_results.png](../../figures/extension/brief/figB1_main_results.png) | 12M early success and 1M end-of-training success, with every seed's value | Results | Main | 12M + RG-SI has seed 0 only after 150k steps; bars in (b)(d) pool 3 seeds |
| [fig4_main_results.png](../../figures/extension/final/fig4_main_results.png) | 12M and 1M success, share of episodes with wood that placed a table, Crafter score | Results or Appendix | Supplementary | Lines pool the available seeds; 12M + RG-SI has seed 0 only after 150k steps |
| [figB2_mechanism_loop.png](../../figures/extension/brief/figB2_mechanism_loop.png) | Behaviour → actor choice probability → successes in the replay buffer → reward-head prediction | Results (mechanism) | Main | (a) 3 seeds; (b)–(d) one run per method (original R24, RG-SI seed 0) |
| [fig3_mechanism.png](../../figures/extension/final/fig3_mechanism.png) | Mechanism diagnostics, including the imagined advantage of placing a table in panel (d) | Results or Appendix | Supplementary | One run per method; the probe imagines one step; (c)(d) include points at 150k and 250k |
| [fig5_gate_ablation.png](../../figures/extension/final/fig5_gate_ablation.png) | SI (fixed weight) vs RG-SI, and the weight g over training | Ablation | Main | Seed 0 only for every curve; for 12M at the end of training the intervals overlap, so the gate may help but this is not established |
| [fig6_other_achievements.png](../../figures/extension/final/fig6_other_achievements.png) | Placing saplings, making wood swords, drinking water (control) | Results (supplementary) or Limitations | Supplementary | The drinking control is not clean for 1M; 12M + RG-SI has seed 0 only after 150k steps |

## 9. Supplementary results

| File | Contents |
|---|---|
| [summary_table.md](../../results/analysis/extension/summary_table.md) | Summary table for all methods. Its 12M + RG-SI end-of-training value is seed 0 only, while the original 12M uses the 3-seed 58.0% |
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
| Run queue (GPU and memory guard, automatic resume after interruption) | `scripts/run_ext_queue.py` |
| New results | `results/ext_sil_standard_250k/` |
| Diagnostic tools and data | `scripts/ext_reward_head_check.py` (reward-head check; data in `results/analysis/step0_reward_head/`), `scripts/ext_imagined_advantage_probe.py` (actor and imagined-advantage probe) |
| Figures and tables | `plots/ext_final_figures.py` (result figures, summary table, per-seed table, diagnostic CSVs), `plots/ext_architecture.py` (architecture diagrams), `plots/ext_brief_figures.py` (brief figures) → `figures/extension/final/`, `figures/extension/brief/`, `results/analysis/extension/` |

- To run one configuration: `venv_dreamer/bin/python scripts/run_dreamer_experiment.py --config configs/ext_sil_v2_size12m_250k.yaml --seed 0`.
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
