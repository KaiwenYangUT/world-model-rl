# 扩展研究速览：可靠度门控自模仿（Reliability-Gated Self-Imitation，RG-SI）

> 精简版（2026-12-17 更新：SI 和 RG-SI 都补齐到 3 个 seed、250k 步，新增全成就综合评估和"用更少步数学会"的分析）。完整版（设计理由、Algorithm 1、真实代码、全部图表）见 [extension_research_doc.md](extension_research_doc.md)；英文对照版见 [extension_research_doc_brief_en.md](extension_research_doc_brief_en.md)。
> 所有数字来自 [summary_table.md](../../results/analysis/extension/summary_table.md) 和原始评估文件。

## 0. 先读这里：任务和指标是什么

- **环境**：Crafter（Crafter 1.8.3）是一个 2D 的类 Minecraft 生存游戏。agent 每步从 17 个动作中选一个，例如移动、采集、放置、制作。
- **任务**：放置工作台（place_table）。agent 要先砍树得到木头，然后用 2 块木头在空地上放一个工作台。
- **奖励设置（Standard）**：Crafter 原版奖励。游戏里有 22 个成就（采木头、放工作台、喝水、做木剑……），每局第一次完成某个成就时得 +1，生命值变化时得 ±0.1。放了工作台游戏也不结束。
- **成功率**：在 50 张训练时没见过的地图上，每张地图玩 1 局，统计"这一局里至少放过一次工作台"的局数比例。
- **checkpoint**：训练中每 10k 步保存一次模型并做上述评估，每一次称为一个 checkpoint。
- **步数**：agent 与环境的真实交互步数。"20k–100k 步"指第 20k、30k、……、100k 步这 9 个 checkpoint 合在一起算；"训练结束"指第 240k 和 250k 步两个 checkpoint 合在一起算。
- **方法**：
  - DreamerV3 是一种 model-based 方法：先从真实经验学一个 world model（能预测下一步画面和奖励的神经网络），再让策略网络（actor）在 world model 生成的模拟轨迹上练习（DreamerV3 原文称为 imagination，完整版称为"想象"）。
  - 我们用两个规模：DreamerV3-12M（约 1050 万参数）和 DreamerV3-1M（约 70 万参数）。
  - PPO 是直接从真实交互学习的 model-free 方法，作为学习速度和综合表现的背景参照。
- **seed（随机种子）**：同一个方法、同一套配置，只换随机种子，从头独立训练一次，算一个 seed。"3 个 seed"就是独立训练了 3 次，用来看结果是不是碰巧。
- **评估用的地图**：训练用 50 张地图，评估用另外 50 张固定地图。所有方法、所有 seed、每一次评估都用同样的这 50 张，每张玩 1 局。
- **"合并"怎么算**：把相关的所有局放在一起，数其中放了工作台的局数，再除以总局数，得到一个比例。例如 DreamerV3-12M 在 20k–100k 步的 9.3%，就是 3 个 seed × 9 次评估 × 50 张地图 = 1350 局中放了工作台的比例。每个 seed 的局数相同，所以这也等于 3 个 seed 各自比例的平均。
- **方括号**：按合并后的总局数算出的 95% 置信区间（Wilson 区间）。两个方法的区间不重叠，说明差异不太可能是评估局数有限造成的偶然。
- 每个数字具体用了多少局，见文末附表。
- **图的约定**：
  - 同一个模型始终用同一种颜色：DreamerV3-12M 深蓝，DreamerV3-1M 浅蓝；
  - 原版画虚线，加 RG-SI 画实线，只有自模仿、权重固定为 1 的 SI 画点划线；柱状图中原版为斜线空心柱，SI 为带点的浅色柱，RG-SI 为实心柱；
  - model-free 方法画实线：PPO 深灰，PPO-LSTM 绿，DQN (3-step) 琥珀色。
  - 例外：图 1 只回顾主项目的各算法、不涉及改进前后的对比，所以全部用实线，每个算法一种颜色。
- **符号**：沿用 DreamerV3 原文。x_t 观测，a_t 动作，r_t 奖励，s_t = (h_t, z_t) 模型状态，r̂_t 为 reward head 的预测，π_θ 为 actor，v_ψ 为 critic，S 为原版的回报尺度。

## 1. 一句话结论

我们给 DreamerV3 的 actor 加了一个新的训练信号：除了在模拟轨迹上练习，它还直接模仿自己在**真实游戏里**做过、而且结果比预期好的动作。加上之后：

- **DreamerV3-12M**：训练早期（20k–100k 步）在没见过的地图上放出工作台的局数比例，从 **9.3% 提高到 24.0%**，与 PPO 同期的 24.8% 持平。
- **DreamerV3-12M 训练结束时**（240k–250k 步）：**58.0% → 64.0%**，没有变差；全部 22 个成就的综合分（Crafter score）从 3.67 提高到 6.22，高于 PPO 的 4.99。
- **DreamerV3-1M**：训练到 240k–250k 步时放出工作台的局数比例，从 **1.7% 提高到 28.7%**。也就是说，原本这个小模型基本学不会放工作台，现在学会了。

所有结果都来自每种方法 3 次独立训练（3 个 seed）。

这也回答了 proposal 中"DreamerV3 能用更少的步数学会"的设想：**前提是 world model 已经能预测目标行为的奖励**。Standard 奖励下这个前提在前约 100k 步不成立，RG-SI 补上了这一段（4.6 节）。

## 2. 我们观察到的问题

主项目在 Standard 奖励下比较了 5 种方法，每种 3 个 seed，训练 500k 步（图 1）：
- **model-free**：PPO、PPO-LSTM（带记忆的 PPO）、DQN (3-step)；
- **model-based**：原版 DreamerV3-12M 和 DreamerV3-1M。

![图 1](../../figures/extension/brief/figB0_standard_recap.png)

*图 1：主项目的 Standard 奖励实验（全部算法，3 个 seed 合并）。每个算法一种颜色，全部实线；DreamerV3 都是原版。(a) 放工作台成功率随训练步数的变化；(b) 早期 20k–100k 步（空心柱）与训练结束时 490k–500k 步（实心柱）的成功率；(c) 在已采到木头的局中，放了工作台的比例，横向点线是未训练的随机策略。PPO-LSTM 和 DQN (3-step) 是在另一台机器上跑的。*

从图 1 可以读出三点：

- **最终放工作台的能力，DreamerV3-12M 与 PPO 相当。** 490k–500k 步时，DreamerV3-12M 为 77%，PPO 为 75%，PPO-LSTM 为 58%，DQN (3-step) 为 53%（图 1b 实心柱）。
- **但早期 DreamerV3-12M 明显落后。** 20k–100k 步时，DreamerV3-12M 只有 9.3%；PPO 为 24.8%，PPO-LSTM 为 21.0%（图 1b 空心柱）。DQN (3-step) 早期也低（0.7%），原因不同：它选随机动作的比例在前 100k 步才从 100% 线性降到 5%（500k 训练的 20%），所以早期动作接近随机。
- **DreamerV3-1M 在 500k 步内始终没学会**（490k–500k 步为 3%）。

再细看早期：原版 DreamerV3-12M 几乎不放工作台，**即使这一局已经砍到了木头**（图 1c）。

- 20k–60k 步时，只看"本局已经采到木头"的那些局，其中放了工作台的只有 **1%**。
- 作为对比，从未训练过的随机策略也有约 16%，PPO 有 42%。

**原因分析。** DreamerV3 的 actor 只在 world model 生成的模拟轨迹上学习，模拟轨迹里的奖励由 world model 中预测奖励的部分（reward head）给出。

- 放工作台会消耗木头，world model 很快就学会了这一点：放完之后木头没了。
- 但 reward head 要到约 100k 步才学会"放工作台得 +1"。

所以在模拟中，放工作台看起来只有损失没有收益，actor 就学会了不去放。可实际上，真实游戏记录里已经存着 agent 偶然放过工作台并拿到 +1 的经历。

**研究问题：** 当 world model 预测的奖励低于真实拿到的奖励时，能否让 actor 直接从这些真实的成功经历中学习，从而更早学会该做的动作？

## 3. 方法：可靠度门控自模仿（Reliability-Gated Self-Imitation，RG-SI）

方法由两部分组成，图 2 中橙色的 ④ 是新增部分。

**第一部分：自模仿（Self-Imitation，SI）。** 让 actor 模仿自己在真实游戏中做过、而且结果比预期好的动作。

1. DreamerV3 会把真实游戏记录存进回放缓冲区（replay buffer）。原版已经有一项损失叫 **repval**：它在这些真实记录上，用真实拿到的奖励算出每一步之后的 λ 折扣回报，记为 R^rep_t，用来训练评估状态好坏的 critic v_ψ。官方代码在这一步的自举项用的是从该状态出发的模拟回报 R^λ_t。RG-SI 直接复用这个 R^rep_t，不额外计算。
2. critic 同时给出这个状态的预期价值 v_ψ(s_t)。如果 R^rep_t > v_ψ(s_t)，说明那一步真实执行的动作 a_t 带来的结果比预期好。
3. 自模仿优势为 A⁺_t = max(R^rep_t − v_ψ(s_t), 0) / max(1, S)。除以 max(1, S) 是为了和原版 actor 损失用同一个尺度。新增的损失是 −A⁺_t · log π_θ(a_t | s_t)，它提高 actor 在同样状态下再次选择 a_t 的概率，提高幅度与"好于预期的程度"成正比；结果不如预期的动作则不模仿。这个形式来自 Oh et al. 2018 的 Self-Imitation Learning。

**第二部分：按 reward head 的准确程度调节权重（可靠度门控）。**

1. 每个训练步，取本批真实记录中所有拿到成就奖励的时刻，即 E = {t : |r_t| > 0.5}；生命值变化的 ±0.1 不算。
2. 在每个这样的时刻计算 |r̂_t − r_t|，截断到不超过 1，再取平均，记为权重 g。本批没有这样的时刻时 g = 1。
3. 上面那项自模仿损失乘以 g，即 L_SI = −g · mean_t [A⁺_t · log π_θ(a_t | s_t)]。reward head 预测得越不准，g 越大，actor 就越依赖真实经历；预测准了，g 变小，actor 主要回到在模拟轨迹上学习。

**改动范围。**
- 只改 actor 的训练目标。world model、critic 和数据采样都不改。
- 训练时间约增加 15%。
- 伪代码和真实代码见完整版 §2.4–2.5。

![图 2](../../figures/extension/final/fig2b_dreamerv3_rgsi.png)

*图 2：加入 RG-SI 的 DreamerV3。蓝灰色的 ①②③ 是原版的训练流程（与环境交互、训练 world model、在模拟轨迹上训练 actor 和 critic），橙色的 ④ 是新增部分。④ 的输入都从原版 repval 用的回放序列上分出来，不回传梯度；橙色虚线表示只读取 reward head 的预测；粗橙线是唯一新增的梯度，只更新 actor π_θ。原版的对照图见 `fig2a_dreamerv3_original.png`。*

**对比的方法：**
- **原版 DreamerV3**：主对照，与新实验在同一台机器上用同一配置运行。
- **SI**：只有自模仿、权重恒为 1，不随 reward head 的准确程度变化。用来检验"按准确程度调节权重"有没有用。
- **PPO**：作为学习速度和综合表现的背景参照。
- 所有新实验都训练到 250k 步、3 个 seed。其中 12M + RG-SI 的 seed 1、2 先训练到 150k 步，再用同一配置从自动保存的训练状态续跑到 250k 步；0–150k 步的评估结果续跑前后逐局相同（完整版第 3 节）。

## 4. 结果

### 4.1 放工作台的成功率（图 3、表 1）

![图 3](../../figures/extension/brief/figB1_main_results.png)

*图 3：同一个模型用同一种颜色，原版为虚线，加 RG-SI 为实线；灰色实线是 PPO。(a)(c) 是 3 个 seed 合并后的放工作台成功率随训练步数的变化。(b)(d) 是结论所用时间段内的成功率：每个点是一个 seed；柱子是 3 个 seed 合在一起的值，原版画斜线、加 RG-SI 为实心；竖线是 95% 置信区间。*

- **DreamerV3-12M，20k–100k 步**（图 3b）：
  - 原版 3 个 seed 分别为 12.9%、14.9%、0.2%；加 RG-SI 后为 24.7%、20.9%、26.4%。加 RG-SI 的每个 seed 都高于原版的每个 seed。
  - 成功率连续两个 checkpoint 达到 20% 的最早步数：原版为 70k、80k、130k，加 RG-SI 后为 40k、60k、40k。
- **DreamerV3-1M，240k–250k 步**（图 3d）：
  - 原版 3 个 seed 分别为 0%、1%、4%，加 RG-SI 后为 29%、33%、24%。
  - 原版在 250k 步内没有一个 seed 连续两个 checkpoint 达到 20%；加 RG-SI 后 3 个 seed 分别在 140k、110k、180k 步达到。
- **DreamerV3-12M 训练后期**：240k–250k 步，原版 3 个 seed 为 63%、48%、63%，加 RG-SI 为 64%、65%、63%。合并后为 58.0% 对 64.0%，区间重叠，所以能说的是"没有变差，而且 3 个 seed 很一致"。连续两个 checkpoint 达到 50% 的步数从 220k、200k、210k 提前到 160k、190k、190k。

**表 1：核心指标**

| 方法 | 独立训练次数（seed 数） | 连续两个 checkpoint 达到 20% 的最早步数（各 seed） | 20k–100k 步成功率 | 20k–60k 步、已采到木头的局中放了工作台的比例 | 240k–250k 步成功率 |
|---|---|---|---|---|---|
| PPO（背景参照） | 3 | 60k / 60k / 30k | 24.8% [23–27] | 42% | 54.7% [49–60] |
| DreamerV3-12M（原版） | 3 | 70k / 80k / 130k | 9.3% [8–11] | 1% | 58.0% [52–63] |
| 12M + SI | 3 | 60k / 60k / 30k | 23.9% [22–26] | 41% | 49.3% [44–55] |
| **12M + RG-SI** | 3 | **40k / 60k / 40k** | **24.0% [22–26]** | **37%** | **64.0% [58–69]** |
| DreamerV3-1M（原版） | 3 | 250k 内都未达到 | 2.6% [2–4] | 15% | 1.7% [1–4] |
| 1M + SI | 3 | 200k / 110k / 100k | 9.5% [8–11] | 24% | 24.7% [20–30] |
| **1M + RG-SI** | 3 | **140k / 110k / 180k** | **12.7% [11–15]** | **33%** | **28.7% [24–34]** |

*表中百分比都是把 3 个 seed、多次评估的局合在一起算的，每格实际用了多少局见文末附表；逐 seed 数值见 [per_seed_table.md](../../results/analysis/extension/per_seed_table.md)。*

### 4.2 为什么有效（图 4）

![图 4](../../figures/extension/brief/figB2_mechanism_loop.png)

*图 4：从左到右依次为 agent 的实际行为、actor 的选择概率、真实记录中的成功次数、reward head 的预测。(a) 为 3 个 seed；(b)–(d) 每种方法只有 1 次训练，原版用的是另一次独立训练 R24，加 RG-SI 用的是 seed 0。*

- **(a) 采到木头后会不会放工作台**：20k–60k 步，在已采到木头的局中，放了工作台的比例从 1% 提高到 37%（PPO 为 42%）。
- **(b) actor 选"放工作台"的概率**：我们从游戏记录中挑出 64 个 agent 真的马上就放了工作台的时刻，读出 actor 在这些时刻选择"放工作台"的概率。
  - 原版在 40k–60k 步只有 0.0008，约为 17 个动作随机选（1/17 ≈ 0.059）的 1/70，说明 actor 在主动压低这个动作。这一项只测了原版的一次训练（R24）。
  - 加 RG-SI 后约为 0.03。
- **(c) 真实记录里攒下了更多次成功**：40k–60k 步时，回放缓冲区里真实放工作台的次数是原版的 4–6 倍。
- **(d) reward head 更早学会"放工作台得 +1"**：在同一批真实放工作台的时刻上，80k 步时 reward head 的预测值为 0.44（原版 0.11）。预测值超过 0.5 的比例为 42%（原版 6%）。整体比原版约早 20k 步学会。

这四步连起来是：actor 不再压低放工作台 → 真实游戏里放得更多 → 回放缓冲区里成功经历更多 → reward head 更早学会这个奖励。

需要注意，RG-SI 并没有让模拟轨迹变得正确：20k–60k 步时，在 59–72% 的状态下，模拟轨迹仍然认为放工作台不如 actor 的平均选择（完整版图 3d）。actor 不再回避放工作台，是因为新增的真实经验信号抵消了模拟中的错误信号，而不是模拟被修正了。

### 4.3 权重 g 的变化，以及是否需要它（[完整版图 5](../../figures/extension/final/fig5_gate_ablation.png)）

- **DreamerV3-12M**：g 在训练开始时为 0.97，40k 步降到 0.41，240k 步降到 0.21（3 个 seed 的平均，各 seed 几乎重合）。
- **DreamerV3-1M**：1M 的 reward head 一直不太准，240k 步时 g 仍为 0.43，也就是 1M 始终较多地依赖真实经历。
- **一个缺陷**：12M 的 g 在 20k 步就降到约 0.6，而这时 reward head 对放工作台的预测只有 0.05。原因是 g 是所有成就奖励的平均误差，主要由醒来、采树苗这类常见奖励决定，对放工作台这种少见奖励不敏感。
- **与权重固定为 1 的 SI 对比（每种方法 3 个 seed）**：
  - **早期两者一样有效**：12M 在 20k–100k 步 SI 为 23.9%，RG-SI 为 24.0%。消除回避的主要是自模仿本身。
  - **12M 训练结束时 SI 较低**：240k–250k 步 SI 为 49.3% [44–55]，RG-SI 为 64.0% [58–69]；逐 seed 为 47%、38%、63% 对 64%、65%、63%。SI 有 2 个 seed 明显较低，1 个与 RG-SI 相同，seed 之间差别很大，所以这是中等强度的证据：门控在 12M 后期很可能有益，主要让结果更稳定。
  - **SI 较低的直接原因是采到木头的局变少**（72% 对 RG-SI 88%），采到木头之后放工作台的比例三者接近（约 70%）。
  - **1M**：RG-SI 早期略好（20k–100k 步 12.7% 对 9.5%，每个 RG-SI seed 都高于每个 SI seed），训练结束时两者接近（28.7% 对 24.7%，区间重叠）。

### 4.4 其他成就（完整版图 6）

新损失并不专门针对工作台：只要是真实结果好于预期的动作，都会被模仿。完整版图 6 展示了三个成就：

- **放树苗**（place_plant，消耗一棵树苗）：原版 12M 在 20k 步跌到 17%，原版 1M 在 40k 步跌到 10%，与放工作台的下降是同一类现象；加 RG-SI 后没有这个下跌。
- **做木剑**（make_wood_sword，需要在工作台旁边消耗木头）：加 RG-SI 的 12M 在 240k–250k 步达到 20%，原版在 250k 步内接近 0%，PPO 为 6%。
- **喝水**（collect_drink，不消耗任何东西，作为对照）：12M 上没有一致的方向，训练结束时两者相同（77% 对 78%）；1M 上加 RG-SI 从约 80k 步起略高。所以"只影响需要消耗资源的动作"这个说法在 12M 上成立，在 1M 上不完全成立。

### 4.5 全成就综合评估（[完整版图 7](../../figures/extension/final/fig7_all_achievements.png)、[图 8](../../figures/extension/final/fig8_achievement_breakdown.png)）

Standard 奖励下，22 个成就构成一棵技术树（采木头 → 放工作台 → 做木镐、木剑 → ……），每个成就第一次完成都 +1。放工作台是其中的一个里程碑，越早学会，后面的成就越早有机会出现。所以我们也看全部成就的综合表现（全部 100 张评估地图，每种方法 3 个 seed）：

| 方法 | Crafter score 曲线平均 0–250k | Crafter score 训练结束 | 采木头 训练结束 | 放工作台 训练结束 | 做木镐 / 做木剑 训练结束 |
|---|---|---|---|---|---|
| PPO | 3.60 ± 0.11 | 4.99 | 80% | 56% | 15% / 6% |
| DreamerV3-12M（原版） | 2.92 ± 0.20 | 3.67 | 84% | 58% | 0% / 0% |
| 12M + SI | 4.01 ± 0.41 | 5.79 | 82% | 60% | 16% / 14% |
| **12M + RG-SI** | **4.11 ± 0.29** | **6.22** | **91%** | **72%** | **22% / 20%** |
| DreamerV3-1M（原版） | 1.92 ± 0.11 | 2.38 | 42% | 1% | 0% / 0% |
| **1M + RG-SI** | 2.98 ± 0.20 | 4.33 | 62% | 33% | 7% / 6% |

*Crafter score 是 Crafter 原论文的官方综合分（22 个成就成功率的几何平均），有成就为 0 时分数会被明显拉低；"曲线平均"是每个 seed 在 0–250k 步所有 checkpoint 上的平均，再取 3 个 seed 的均值 ± 标准差，同时反映学得多快和最终多好。训练结束为 240k–250k 步。这里包含训练地图，所以放工作台的比例高于前文只用 held-out 地图的数字。数据见 [composite_table.md](../../results/analysis/extension/composite_table.md)。*

- **原版 12M 的技术树停在工作台**：放工作台与 PPO 相当，但 250k 步内从没做出木镐和木剑，综合分低于 PPO。
- **RG-SI 让 12M 的综合表现超过 PPO**：曲线平均每个 seed（4.04、4.43、3.86）都高于原版和 PPO 的每个 seed；做木镐、做木剑约 20%。放工作台提前学会，后面的成就就有更多时间学。
- **门控对综合分影响不大**：SI 与 RG-SI 接近，门控主要影响采木头和放工作台。
- **早期学习**：原版 12M 早期落后的成就是放工作台、放树苗、做木镐和木剑，都需要消耗资源；采树苗、醒来、喝水、打僵尸早期并不慢于 PPO。RG-SI 让落后的成就回到 PPO 的水平。

### 4.6 DreamerV3 能否"用更少的步数学会"（[完整版图 9](../../figures/extension/final/fig9_steps_to_learn.png)）

proposal 和 presentation 都提出，DreamerV3 应该能用更少的真实交互步数学会。我们按每个 seed 放工作台成功率连续两个 checkpoint 达到 20% 和 50% 的步数来比较（数据见 [steps_to_threshold.md](../../results/analysis/extension/steps_to_threshold.md)）：

| 奖励 | 方法 | 达到 20%（各 seed） | 达到 50%（各 seed） |
|---|---|---|---|
| Sparse（只奖励放工作台） | PPO | 60k / 30k / 40k | 90k / 70k / 90k |
| Sparse | **DreamerV3-12M** | **30k / 20k / 30k** | **60k / 50k / 40k** |
| Standard | PPO | 60k / 60k / 30k | 180k / 未达到 / 240k |
| Standard | DreamerV3-12M（原版） | 70k / 80k / 130k | 220k / 200k / 210k |
| Standard | **12M + RG-SI** | **40k / 60k / 40k** | **160k / 190k / 190k** |

- **Sparse 下 DreamerV3-12M 最快**，达到 50% 的步数约为 PPO 的一半。
- **Standard 下原版起步慢于 PPO，但后程快**，3 个 seed 都在 220k 步前达到 50%。
- **加 RG-SI 后起步与 PPO 相当，达到 50% 最早。**
- **解释**：DreamerV3 少用步数的来源是反复利用每一步真实经验，在想象中练习；这会放大 world model 给出的信号。world model 能预测目标奖励时（Sparse，或 Standard 下的喝水，DreamerV3 喝水在 60k 步达到 50%，PPO 要 160k 步），放大的是正确信号；目标奖励少见、代价容易预测时（Standard 下早期的工作台），放大的是错误信号。RG-SI 让 actor 在这段时间直接从真实成功经验学习，恢复了这个优势。
- **限制**：步数少不等于计算时间少。主项目 T40 中，DreamerV3-12M 训练 500k 步的时间里 PPO 能训练约 1118 万步，最终成功率更高。1M 加 RG-SI 后仍慢于 PPO。

## 5. 证据能支持到哪一步

**已经验证的（3 个 seed）**
1. **原版 DreamerV3-12M 早期确实在回避放工作台。**
   - 行为上：20k–60k 步、已采到木头的局中，只有 1% 放了工作台，低于随机策略的约 16%。
   - actor 内部：在真实"马上要放工作台"的时刻，actor 选这个动作的概率只有随机水平的 1/70。这一项只测了原版的一次训练（R24）。
2. **RG-SI 让 12M 在 20k–100k 步的成功率从 9.3% 提高到 24.0%。** 两个区间不重叠，3 个 seed 都更早达到 20%（表 1、图 3b）。
3. **12M 训练后期不变差**：64.0% 对 58.0%，3 个 seed 都在 63%–65%。
4. **RG-SI 让 1M 在 240k–250k 步的成功率从 1.7% 提高到 28.7%。** 两个区间不重叠，3 个 seed 都学会了（图 3d）。
5. **综合表现提高**：12M 的 Crafter score 曲线平均每个 seed 都高于原版和 PPO 的每个 seed。
6. **自模仿本身负责早期效果**：权重固定的 SI 早期与 RG-SI 一样有效。
7. **权重 g 会随 reward head 变准而下降，且 1M 下降得比 12M 慢**（完整版图 5c）。

**证据中等或较弱的**
1. **门控有益。** 12M 后期 SI 的 3 个 seed 中有 2 个较低，但 seed 之间差别大；1M 上两者差别较小。
2. **4.2 节那四步因果链。** 图 4b–d 每种方法只有一次训练；测 actor 时模拟只往前推了一步。
3. **对其他"消耗资源、奖励少见"的动作也有效。** 在放树苗、做木剑、做木镐上看到，但只在 Crafter 一个环境里测过。
4. **250k 步之后的情况。** 没有训练到 500k 步。

**后续工作与可能的应用（推测，没有实验支持）**
- **改进 g 的计算**：按奖励种类分别计算误差，让 g 对少见奖励更敏感。
- **补实验**：SI 与 RG-SI 多跑几个 seed，以确定门控的作用；训练到 500k 步；重复机制测量。
- **对比其他修法**：例如加大 reward head 对少见奖励的训练权重，或优先回放少见奖励的记录。这些方法改的是 world model，与 RG-SI 改 actor 可能互补。
- **可能适用的场景**：真实交互代价高、成功很少见、"做这个动作要付出什么"容易预测但"能得到什么"难预测的任务。例如：
  - 机器人装配：偶然的一次成功应立即被利用；
  - 把已训练好的 world model 用到奖励不同的新任务上；
  - 需要先投入资源才有回报的多步决策，如生产调度；
  - 只能部署小 world model 的场景。

## 附表：每个数字实际用了多少局

所有评估都在同样的 50 张评估地图上进行，每次评估每张地图玩 1 局，也就是每个 seed 每次评估 50 局。

| 指标 | 每个 seed 用到的局数 | 合并后的总局数 |
|---|---|---|
| 20k–100k 步成功率 | 9 次评估（20k、30k、……、100k）× 50 = 450 局 | 3 个 seed：1350 局 |
| 20k–60k 步、已采到木头的局中放了工作台的比例 | 5 次评估 × 50 = 250 局，其中只算采到了木头的局 | 3 个 seed 共 750 局，其中采到木头的：PPO 367 局，DreamerV3-12M 319 局，12M + SI 358 局，12M + RG-SI 371 局，DreamerV3-1M 169 局，1M + SI 235 局，1M + RG-SI 251 局 |
| 240k–250k 步成功率 | 2 次评估（240k、250k）× 50 = 100 局 | 3 个 seed：300 局 |
| 4.5 节的综合指标 | 全部 100 张评估地图，每次评估 100 局 | 早期 3 个 seed × 9 次 × 100 = 2700 局；训练结束 3 × 2 × 100 = 600 局 |
| 连续两个 checkpoint 达到 20% 的最早步数 | 每个 seed 单独看，每次评估 50 局 | 不合并，表中逐个列出 |
| 图 4b：actor 选"放工作台"的概率 | 不按局算：从 R24 的游戏记录中固定挑出 64 个"马上就放了工作台"的时刻，每个训练步数都在这同一组时刻上测 | 原版、RG-SI 各 1 次训练 |
| 图 4d：reward head 的预测 | 不按局算：从 R24 的游戏记录中固定挑出 48 次真实放工作台，每个训练步数都在这同一组上测 | 原版、RG-SI 各 1 次训练 |

## 最终报告配图索引

| 图 | 展示的内容 | 适合放在报告的部分 | 主图 / 补充 | 读图注意 |
|---|---|---|---|---|
| [figB0_standard_recap.png](../../figures/extension/brief/figB0_standard_recap.png)（本文图 1） | 主项目 Standard 实验的全部 5 种算法 | Motivation | 主图 | 500k 步，3 个 seed 合并；全实线；PPO-LSTM 和 DQN 在另一台机器上运行 |
| [fig2b_dreamerv3_rgsi.png](../../figures/extension/final/fig2b_dreamerv3_rgsi.png)（本文图 2） | 加入 RG-SI 后的结构与数据路径 | Method | 主图 | 原版对照图为 [fig2a](../../figures/extension/final/fig2a_dreamerv3_original.png)，布局相同 |
| [figB1_main_results.png](../../figures/extension/brief/figB1_main_results.png)（本文图 3） | 12M 早期、1M 训练结束时的成功率，含每个 seed | Results | 主图 | 每种方法 3 个 seed |
| [figB2_mechanism_loop.png](../../figures/extension/brief/figB2_mechanism_loop.png)（本文图 4） | 行为 → actor 选择概率 → 回放中的成功次数 → reward head 预测 | Results（机制分析） | 主图 | (b)–(d) 每种方法只有 1 次训练；探针只想象一步 |
| [fig5_gate_ablation.png](../../figures/extension/final/fig5_gate_ablation.png) | SI 与 RG-SI 的对比，以及权重 g | Ablation | 主图 | 每种方法 3 个 seed；SI 的 seed 之间差别大 |
| [fig7_all_achievements.png](../../figures/extension/final/fig7_all_achievements.png) | 全成就综合评估：Crafter score、采木头、放工作台 | Results（综合表现） | 主图 | 全部 100 张评估地图 |
| [fig9_steps_to_learn.png](../../figures/extension/final/fig9_steps_to_learn.png) | 每个 seed 达到 20% 和 50% 所需的步数，Standard 与 Sparse | Discussion（"用更少的步数学会"） | 主图 | 只比较交互步数，不比较计算时间 |
| [fig4_main_results.png](../../figures/extension/final/fig4_main_results.png) | 成功率、已采到木头后放工作台的比例、Crafter score | Results 或 Appendix | 补充 | 每种方法 3 个 seed |
| [fig3_mechanism.png](../../figures/extension/final/fig3_mechanism.png) | 机制诊断，含想象中放工作台优势的面板 | Appendix | 补充 | 每种方法 1 次训练 |
| [fig6_other_achievements.png](../../figures/extension/final/fig6_other_achievements.png) | 放树苗、做木剑、喝水（对照） | Results（补充）或 Limitations | 补充 | 喝水对照在 1M 上不干净 |
| [fig8_achievement_breakdown.png](../../figures/extension/final/fig8_achievement_breakdown.png) | 各成就在早期和训练结束时的比例 | Results 或 Appendix | 补充 | 全部 100 张评估地图 |
| [fig0_recap_base_study.png](../../figures/extension/final/fig0_recap_base_study.png) | Standard 与 Sparse 两种奖励的对比 | Motivation 或 Appendix | 补充 | 全实线；1M 没有 Sparse 实验 |
| [fig1_problem.png](../../figures/extension/final/fig1_problem.png) | 前 250k 步的问题展示，含 Sparse 对照 | Motivation 或 Appendix | 补充 | 与图 1 部分重叠 |

## 补充结果

| 文件 | 内容 |
|---|---|
| [summary_table.md](../../results/analysis/extension/summary_table.md) | 全部方法的汇总表（英文），每种方法 3 个 seed |
| [composite_table.md](../../results/analysis/extension/composite_table.md) / [achievement_rates.csv](../../results/analysis/extension/achievement_rates.csv) | 全成就综合指标和各成就的比例（4.5 节） |
| [steps_to_threshold.md](../../results/analysis/extension/steps_to_threshold.md) | 每个 seed 达到 20% 和 50% 所需的步数，含 Sparse 奖励（4.6 节） |
| [per_seed_table.md](../../results/analysis/extension/per_seed_table.md) / [per_seed_table.csv](../../results/analysis/extension/per_seed_table.csv) | 逐 seed 数值，括号中给出局数 |
| [ext_curves_table.md](../../results/analysis/extension/ext_curves_table.md) | 主要步数上的曲线数值（旧名称：V1 = SI，V2 = RG-SI） |
| [diag_actor_probe.csv](../../results/analysis/extension/diag_actor_probe.csv) | actor 探针数据（图 4b） |
| [diag_reward_head_place_table.csv](../../results/analysis/extension/diag_reward_head_place_table.csv) | reward head 在真实放工作台事件上的预测，以及回放中的事件数（图 4c–d） |
| [diag_gate_internals.csv](../../results/analysis/extension/diag_gate_internals.csv) | 训练中的权重 g 和损失值（完整版图 5c） |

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
- Pseudocode (Algorithm 1): [extension_research_doc.md](extension_research_doc.md) §2.4; English version: [extension_research_doc_en.md](extension_research_doc_en.md).
- Per-seed table and diagnostic data: see the list of supplementary results above.
