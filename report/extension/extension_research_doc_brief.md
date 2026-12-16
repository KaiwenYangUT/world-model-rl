# 扩展研究速览：可靠度门控自模仿（Reliability-Gated Self-Imitation，RG-SI）

> 精简版（2026-12-16）。完整版（设计理由、Algorithm 1、真实代码、全部图表）见 [extension_research_doc.md](extension_research_doc.md)；英文对照版见 [extension_research_doc_brief_en.md](extension_research_doc_brief_en.md)。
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
  - PPO 是直接从真实交互学习的 model-free 方法，只作为早期学习速度的背景参照。
- **seed（随机种子）**：同一个方法、同一套配置，只换随机种子，从头独立训练一次，算一个 seed。"3 个 seed"就是独立训练了 3 次，用来看结果是不是碰巧。
- **评估用的地图**：训练用 50 张地图，评估用另外 50 张固定地图。所有方法、所有 seed、每一次评估都用同样的这 50 张，每张玩 1 局。
- **"合并"怎么算**：把相关的所有局放在一起，数其中放了工作台的局数，再除以总局数，得到一个比例。例如 DreamerV3-12M 在 20k–100k 步的 9.3%，就是 3 个 seed × 9 次评估 × 50 张地图 = 1350 局中放了工作台的比例。每个 seed 的局数相同，所以这也等于 3 个 seed 各自比例的平均。
- **方括号**：按合并后的总局数算出的 95% 置信区间（Wilson 区间）。两个方法的区间不重叠，说明差异不太可能是评估局数有限造成的偶然。
- 每个数字具体用了多少局，见文末附表。
- **图的约定**：
  - 同一个模型始终用同一种颜色：DreamerV3-12M 深蓝，DreamerV3-1M 浅蓝；
  - 原版画虚线，加 RG-SI 画实线，只有自模仿、权重固定为 1 的 SI 画点划线；
  - model-free 方法画实线：PPO 深灰，PPO-LSTM 绿，DQN (3-step) 琥珀色。
  - 例外：图 1 只回顾主项目的各算法、不涉及改进前后的对比，所以全部用实线，每个算法一种颜色。
- **符号**：沿用 DreamerV3 原文。x_t 观测，a_t 动作，r_t 奖励，s_t = (h_t, z_t) 模型状态，r̂_t 为 reward head 的预测，π_θ 为 actor，v_ψ 为 critic，S 为原版的回报尺度。

## 1. 一句话结论

我们给 DreamerV3 的 actor 加了一个新的训练信号：除了在模拟轨迹上练习，它还直接模仿自己在**真实游戏里**做过、而且结果比预期好的动作。加上之后：

- **DreamerV3-12M**：训练早期（20k–100k 步）在没见过的地图上放出工作台的局数比例，从 **9.3% 提高到 24.0%**，与 PPO 同期的 24.8% 持平。
- **DreamerV3-1M**：训练到 240k–250k 步时放出工作台的局数比例，从 **1.7% 提高到 28.7%**。也就是说，原本这个小模型基本学不会放工作台，现在学会了。

两项结果都来自 3 次独立训练（3 个 seed），每一次都有提升。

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
- **PPO**：只作为早期学习速度的背景参照，不是要和 RG-SI 比谁更好。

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
- **DreamerV3-12M 训练后期**：加 RG-SI 的 seed 1 和 seed 2 只训练到 150k 步，所以只能比较 seed 0。在 240k–250k 步，原版 seed 0 为 63%，加 RG-SI 为 64%，没有变差。

**表 1：核心指标**

| 方法 | 独立训练次数（seed 数） | 连续两个 checkpoint 达到 20% 的最早步数（各 seed） | 20k–100k 步成功率 | 20k–60k 步、已采到木头的局中放了工作台的比例 | 240k–250k 步成功率 |
|---|---|---|---|---|---|
| PPO（背景参照） | 3 | 60k / 60k / 30k | 24.8% [23–27] | 42% | 54.7% [49–60] |
| DreamerV3-12M（原版） | 3 | 70k / 80k / 130k | 9.3% [8–11] | 1% | 仅 seed 0：63.0% [53–72] |
| 12M + SI | 1 | 60k | 21.8% [18–26] | 32% | 仅 seed 0：47.0% [38–57] |
| **12M + RG-SI** | 3 | **40k / 60k / 40k** | **24.0% [22–26]** | **37%** | 仅 seed 0：64.0% [54–73] |
| DreamerV3-1M（原版） | 3 | 250k 内都未达到 | 2.6% [2–4] | 15% | 1.7% [1–4] |
| 1M + SI | 1 | 200k | 7.6% [5–10] | 23% | 27.0% [19–36] |
| **1M + RG-SI** | 3 | **140k / 110k / 180k** | **12.7% [11–15]** | **33%** | **28.7% [24–34]** |

*12M 的最后一列只比较 seed 0，因为加 RG-SI 只有 seed 0 训练到了 250k 步。原版 12M 三个 seed 合起来是 58.0% [52–63]。表中百分比都是把多个 seed、多次评估的局合在一起算的，每格实际用了多少局见文末附表。*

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

- **DreamerV3-12M**：g 在训练开始时为 0.96，40k 步降到 0.43，240k 步降到 0.21。
- **DreamerV3-1M**：1M 的 reward head 一直不太准，240k 步时 g 仍为 0.43，也就是 1M 始终较多地依赖真实经历。
- **一个缺陷**：12M 的 g 在 20k 步就降到 0.59，而这时 reward head 对放工作台的预测只有 0.05。原因是 g 是所有成就奖励的平均误差，主要由醒来、采树苗这类常见奖励决定，对放工作台这种少见奖励不敏感。
- **与权重固定为 1 的 SI 对比（每个模型规模只有 seed 0）**：
  - 12M 在 240k–250k 步，SI 为 47% [38–57]，RG-SI 为 64% [54–73]，两个区间有重叠。所以只能说门控可能有益。一个可能的解释是：SI 的 agent 采到木头的比例下降（与原版 seed 0 相比，85% → 71%），转而更多地做木镐（16%，原版 seed 0 为 0%），木头被分去做工具。
  - 1M 在 240k–250k 步，两者接近（SI 27%，RG-SI 29%），但 SI 连续两个 checkpoint 达到 20% 更晚（200k 对 140k）。

### 4.4 其他成就（完整版图 6）

新损失并不专门针对工作台：只要是真实结果好于预期的动作，都会被模仿。完整版图 6 展示了三个成就：

- **放树苗**（place_plant，消耗一棵树苗）：原版 12M 在 20k 步跌到 17%，原版 1M 在 40k 步跌到 10%，与放工作台的下降是同一类现象；加 RG-SI 后没有这个下跌。
- **做木剑**（make_wood_sword，需要在工作台旁边消耗木头）：加 RG-SI 的 12M 在 150k 步达到 11%（3 个 seed），原版接近 0%。
- **喝水**（collect_drink，不消耗任何东西，作为对照）：12M 上没有一致的方向（150k 步之前，20k–40k 步略高、60k–150k 步略低）；1M 上加 RG-SI 从约 80k 步起略高。所以"只影响需要消耗资源的动作"这个说法在 1M 上不完全成立。

## 5. 证据能支持到哪一步

**已经验证的**
1. **原版 DreamerV3-12M 早期确实在回避放工作台。**
   - 行为上：20k–60k 步、已采到木头的局中，只有 1% 放了工作台（3 个 seed），低于随机策略的约 16%。
   - actor 内部：在真实"马上要放工作台"的时刻，actor 选这个动作的概率只有随机水平的 1/70。这一项只测了原版的一次训练（R24）。
2. **RG-SI 让 12M 在 20k–100k 步的成功率从 9.3% 提高到 24.0%。** 两个区间不重叠，3 个 seed 都更早达到 20%（表 1、图 3b）。
3. **RG-SI 让 1M 在 240k–250k 步的成功率从 1.7% 提高到 28.7%。** 两个区间不重叠，3 个 seed 都学会了（图 3d）。
4. **权重 g 会随 reward head 变准而下降，且 1M 下降得比 12M 慢**（完整版图 5c，每个模型规模 seed 0）。

**还没验证或只有一个 seed 的**
1. **12M 训练后期不变差。** 只有 seed 0 的对比（63% 对 64%）。
2. **按 reward head 准确程度调节权重是有益的。** 只能说"可能有益"：12M 的 SI 和 RG-SI 区间重叠（47% [38–57] 对 64% [54–73]），每个模型规模只有 1 个 seed，1M 上两者结果接近。
3. **4.2 节那四步因果链。** 图 4b–d 每种方法只有一次训练；测 actor 时模拟只往前推了一步。
4. **对其他"消耗资源、奖励少见"的动作也有效。** 只在放树苗和做木剑上看到，也只在 Crafter 一个环境里测过。

**后续工作与可能的应用（推测，没有实验支持）**
- **改进 g 的计算**：按奖励种类分别计算误差，让 g 对少见奖励更敏感。
- **补实验**：把 12M 加 RG-SI 的 seed 1、2 训练到 250k 步；SI 对比多跑几个 seed。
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
| 20k–100k 步成功率 | 9 次评估（20k、30k、……、100k）× 50 = 450 局 | 3 个 seed：1350 局；只有 1 个 seed 的 SI：450 局 |
| 20k–60k 步、已采到木头的局中放了工作台的比例 | 5 次评估 × 50 = 250 局，其中只算采到了木头的局 | 3 个 seed 共 750 局，其中采到木头的：PPO 367 局，DreamerV3-12M 319 局，12M + RG-SI 371 局，DreamerV3-1M 169 局，1M + RG-SI 251 局；只有 1 个 seed 的 SI：12M 109 局，1M 64 局 |
| 240k–250k 步成功率 | 2 次评估（240k、250k）× 50 = 100 局 | 1M 和 PPO 的 3 个 seed：300 局；12M 只比较 seed 0，各 100 局 |
| 连续两个 checkpoint 达到 20% 的最早步数 | 每个 seed 单独看，每次评估 50 局 | 不合并，表中逐个列出 |
| 图 4b：actor 选"放工作台"的概率 | 不按局算：从 R24 的游戏记录中固定挑出 64 个"马上就放了工作台"的时刻，每个训练步数都在这同一组时刻上测 | 原版、RG-SI 各 1 次训练 |
| 图 4d：reward head 的预测 | 不按局算：从 R24 的游戏记录中固定挑出 48 次真实放工作台，每个训练步数都在这同一组上测 | 原版、RG-SI 各 1 次训练 |

## 最终报告配图索引

| 图 | 展示的内容 | 适合放在报告的部分 | 主图 / 补充 | 读图注意 |
|---|---|---|---|---|
| [figB0_standard_recap.png](../../figures/extension/brief/figB0_standard_recap.png)（本文图 1） | 主项目 Standard 实验的全部 5 种算法 | Motivation | 主图 | 500k 步，3 个 seed 合并；全实线；PPO-LSTM 和 DQN 在另一台机器上运行 |
| [fig2b_dreamerv3_rgsi.png](../../figures/extension/final/fig2b_dreamerv3_rgsi.png)（本文图 2） | 加入 RG-SI 后的结构与数据路径 | Method | 主图 | 原版对照图为 [fig2a](../../figures/extension/final/fig2a_dreamerv3_original.png)，布局相同 |
| [figB1_main_results.png](../../figures/extension/brief/figB1_main_results.png)（本文图 3） | 12M 早期、1M 训练结束时的成功率，含每个 seed | Results | 主图 | 12M + RG-SI 在 150k 步之后只有 seed 0 |
| [figB2_mechanism_loop.png](../../figures/extension/brief/figB2_mechanism_loop.png)（本文图 4） | 行为 → actor 选择概率 → 回放中的成功次数 → reward head 预测 | Results（机制分析） | 主图 | (b)–(d) 每种方法只有 1 次训练；探针只想象一步 |
| [fig5_gate_ablation.png](../../figures/extension/final/fig5_gate_ablation.png) | SI 与 RG-SI 的对比，以及权重 g | Ablation | 主图 | 只有 seed 0；12M 训练结束时区间重叠 |
| [fig4_main_results.png](../../figures/extension/final/fig4_main_results.png) | 成功率、已采到木头后放工作台的比例、Crafter score | Results 或 Appendix | 补充 | 12M + RG-SI 在 150k 步之后只有 seed 0 |
| [fig3_mechanism.png](../../figures/extension/final/fig3_mechanism.png) | 机制诊断，含想象中放工作台优势的面板 | Appendix | 补充 | 每种方法 1 次训练 |
| [fig6_other_achievements.png](../../figures/extension/final/fig6_other_achievements.png) | 放树苗、做木剑、喝水（对照） | Results（补充）或 Limitations | 补充 | 喝水对照在 1M 上不干净；150k 步之后 12M + RG-SI 只有 seed 0 |
| [fig0_recap_base_study.png](../../figures/extension/final/fig0_recap_base_study.png) | Standard 与 Sparse 两种奖励的对比 | Motivation 或 Appendix | 补充 | 全实线；1M 没有 Sparse 实验 |
| [fig1_problem.png](../../figures/extension/final/fig1_problem.png) | 前 250k 步的问题展示，含 Sparse 对照 | Motivation 或 Appendix | 补充 | 与图 1 部分重叠 |

## 补充结果

| 文件 | 内容 |
|---|---|
| [summary_table.md](../../results/analysis/extension/summary_table.md) | 全部方法的汇总表（英文）；12M + RG-SI 的训练结束值只有 seed 0，原版 12M 为 3 个 seed 合并的 58.0% |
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

**Main results.**
- **DreamerV3-12M (≈10.5M parameters, 3 seeds):** the table-placement success rate pooled over 20k–100k environment steps rises from 9.3% to 24.0%, matching PPO's 24.8%. Every RG-SI seed exceeds every baseline seed. The first step at which success reaches 20% at two consecutive checkpoints moves from 70k/80k/130k to 40k/60k/40k.
- **DreamerV3-1M (≈0.7M parameters, 3 seeds):** success pooled over 240k–250k steps rises from 1.7% (per seed 0/1/4%) to 28.7% (29/33/24%). The small model, which previously failed to learn the task, now learns it in every seed.
- **Mechanism (one run per method):** with RG-SI, the actor keeps choosing to place a table (probability ~0.03 vs 0.0008). The replay buffer then holds 4–6× more real placements at 40k–60k steps, and the reward predictor learns the table reward ~20k steps earlier.

**Limitations.**
- One environment (Crafter) and one target task (placing a table).
- Late-training comparison for 12M uses seed 0 only (63% vs 64% at 240k–250k steps), because RG-SI seeds 1–2 were trained to 150k steps.
- The comparison with the fixed-weight version (SI) uses one seed per model size, and the intervals overlap (47% [38–57] vs 64% [54–73]). The weighting may help but is not established.
- The mechanism measurements use one run per method, and the actor probe imagines only one step ahead.
- g averages over all achievement rewards, so it is dominated by frequent ones (waking up, collecting saplings) and reacts little to rare ones.
- The loss weight (1) and the reward threshold (0.5) were fixed in advance, not tuned.

**Assets** (relative to `report/extension/`):
- Recap of the main project's Standard-reward experiment (all algorithms): [`../../figures/extension/brief/figB0_standard_recap.png`](../../figures/extension/brief/figB0_standard_recap.png).
- Method figure: [`../../figures/extension/final/fig2b_dreamerv3_rgsi.png`](../../figures/extension/final/fig2b_dreamerv3_rgsi.png). The original DreamerV3 counterpart is `fig2a_dreamerv3_original.png` in the same folder.
- Main results: [`../../figures/extension/brief/figB1_main_results.png`](../../figures/extension/brief/figB1_main_results.png) (per-seed values). A fuller version with the "placed a table after collecting wood" and Crafter-score panels is [`../../figures/extension/final/fig4_main_results.png`](../../figures/extension/final/fig4_main_results.png).
- Mechanism: [`../../figures/extension/brief/figB2_mechanism_loop.png`](../../figures/extension/brief/figB2_mechanism_loop.png).
- Fixed-weight SI vs RG-SI (gate ablation): [`../../figures/extension/final/fig5_gate_ablation.png`](../../figures/extension/final/fig5_gate_ablation.png).
- Line style in all figures: one colour per model; the original DreamerV3 is dashed, + RG-SI is solid, + SI (fixed weight) is dash-dot, and the model-free baselines are solid (PPO grey). The recap figure draws every line solid.
- Results table for all methods: [`../../results/analysis/extension/summary_table.md`](../../results/analysis/extension/summary_table.md).
  - Its 12M + RG-SI 240k–250k value is seed 0 only.
  - Its DreamerV3-12M value at 240k–250k is the 3-seed 58.0%; for a same-seed comparison, use seed 0's 63.0% (Table 1 above).
- Pseudocode (Algorithm 1): [extension_research_doc.md](extension_research_doc.md) §2.4; English version: [extension_research_doc_en.md](extension_research_doc_en.md).
- Per-seed table and diagnostic data: see the list of supplementary results above.
