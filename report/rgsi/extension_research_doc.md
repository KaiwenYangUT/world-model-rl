# 可靠度门控自模仿（Reliability-Gated Self-Imitation，RG-SI）：让 DreamerV3 在 world model 尚不可靠时也能利用真实成功经验

> **扩展研究详细文稿（2026-12-17 更新：SI 和 RG-SI 在两个模型规模上都补齐到 3 个 seed、250k 步，新增全成就综合评估和"用更少步数学会"的分析）。** 本文按"问题 → 设计 → 实验 → 结论"组织，作为正式报告的资料基础。
> - 两分钟速览版：[extension_research_doc_brief.md](extension_research_doc_brief.md)。
> - 英文对照版：[extension_research_doc_en.md](extension_research_doc_en.md)。
> - 图由 `plots/ext_final_figures.py`、`plots/ext_architecture.py`、`plots/ext_brief_figures.py` 生成；所有数字以 [summary_table.md](../../results/analysis/extension/summary_table.md) 和结果数据为准。
>
> **图的约定。**
> - 同一个算法的不同版本用同一种颜色：DreamerV3-12M 深蓝，DreamerV3-1M 浅蓝。
> - DreamerV3 原版画虚线，加 RG-SI 画实线，只有自模仿、权重固定为 1 的 SI 画点划线。
> - model-free 方法都画实线：PPO 深灰，PPO-LSTM 绿，DQN (3-step) 琥珀色。
> - 柱状图中，原版为斜线空心柱，SI 为带点的浅色柱，RG-SI 为实心柱；点图（图 9）中，原版为空心圆，SI 为菱形，RG-SI 为实心圆，Sparse 奖励的结果为方块。
> - 例外：图 0（基础实验回顾）只比较各算法，所有线都画实线。

**摘要。**
- **问题。** 主项目发现，在 Crafter 的 Standard 奖励下，DreamerV3 训练结束时与 PPO 相当，但训练早期明显慢于 PPO。
- **原因。** 我们发现，训练早期的 DreamerV3 即使已经采到木头，也很少去放工作台。在已采到木头的局中，放了工作台的只有 1%，低于未训练随机策略的约 16%。原因在于 DreamerV3 的 actor 只在 world model 生成的模拟轨迹上学习：world model 预测奖励的部分（reward head）要到约 100k 步才学会"放工作台得 +1"，在此之前，模拟中的放工作台只有代价（消耗木头），没有回报。
- **方法。** 我们提出**可靠度门控自模仿（Reliability-Gated Self-Imitation，RG-SI）**，由两部分组成：
  - **自模仿（Self-Imitation）**：给 actor 增加一项训练信号，直接模仿自己在真实游戏中做过、而且结果好于预期的动作；
  - **可靠度门控（Reliability-Gated）**：这项信号的权重由 reward head 在真实奖励上的预测误差决定，预测越不准，权重越大。
- **结果（每种方法 3 个 seed，训练 250k 步）。**
  - DreamerV3-12M：20k–100k 步的放工作台成功率从 9.3% 提高到 24.0%，与 PPO 的 24.8% 持平；240k–250k 步为 64.0%，不低于原版的 58.0%。连续两个 checkpoint 达到 50% 的步数从 200k–220k 提前到 160k–190k。
  - DreamerV3-1M：原本学不会这个任务，加 RG-SI 后 3 个 seed 都学会了；240k–250k 步的成功率从 1.7% 提高到 28.7%。
  - 全部 22 个成就的综合表现（Crafter score）也提高了：12M 训练结束时从 3.67 提高到 6.22，高于 PPO 的 4.99；做木镐、做木剑从 0% 提高到约 20%。
- **门控的作用。** 权重固定的 SI 在早期与 RG-SI 一样有效，但 12M 训练结束时放工作台的成功率较低（49.3% 对 64.0%；逐 seed 为 47% / 38% / 63% 对 64% / 65% / 63%），主要因为采到木头的局变少。所以门控主要影响后期，而且 SI 的 seed 之间差别很大，3 个 seed 只能算中等强度的证据。
- **"用更少步数学会"。** DreamerV3 能否比 model-free 方法用更少的步数学会，取决于 world model 是否已经能预测目标奖励：Sparse 下它最快；Standard 下原版起步慢于 PPO，加 RG-SI 后起步与 PPO 相当，达到 50% 的步数在 Standard 的所有方法中最少（4.7 节）。步数少不等于计算时间少。

---

## 1. 问题发现与研究动机

### 1.1 基础实验回顾

主项目在 Crafter 上比较了 5 种方法。Crafter 是一个 2D 的类 Minecraft 生存游戏，agent 每步从 17 个动作中选一个。

- **任务**：放置工作台（place_table）。agent 要先砍树得到木头，再用 2 块木头在空地上放一个工作台。
- **评估**：在 50 张训练时没见过的地图上进行（held-out），每张地图玩 1 局。成功率指这 50 局中至少放过一次工作台的比例。
- **方法**：
  - **PPO**、**PPO-LSTM**（带记忆的 PPO）、**DQN (3-step)**：model-free 方法，直接从真实交互学习；
  - **DreamerV3**：model-based 方法。它先从真实经验学一个 world model（能预测下一步画面和奖励的神经网络），再让策略网络（actor）在 world model 生成的模拟轨迹上练习。DreamerV3 原文把这一步称为 imagination，下文称"想象"。
  - DreamerV3 有两个规模：**DreamerV3-12M**（约 1050 万参数）和 **DreamerV3-1M**（约 70 万参数）。
- **两种奖励设置**：
  - **Standard**：Crafter 原版奖励。22 个成就每局第一次完成时 +1，生命值变化时 ±0.1，放了工作台游戏也不结束；
  - **Sparse**：只在放工作台时给奖励，放成功即结束。

![图 0](../../figures/extension/final/fig0_recap_base_study.png)

*图 0：基础实验回顾（训练 500k 步，held-out 地图，每种方法 3 个 seed 合并）。(a) Standard 奖励下的放工作台成功率；(b) Sparse 奖励下的放工作台成功率；(c) 训练结束时（490k–500k 步）的成功率，实心柱为 Standard，斜线柱为 Sparse。本图只比较算法，所有线都画实线。*

从基础实验可以读出三点，构成本研究的出发点：

1. **Sparse 下，DreamerV3-12M 学得最快。** 它在 40k 步就达到 51%，同期 PPO 为 26%（图 0b）。
2. **Standard 下情况相反。** 训练结束时 DreamerV3-12M 与 PPO 相当（77% 对 75%），但训练早期明显落后（图 0a）；DreamerV3-1M 在 500k 步内始终没学会（3%）。
3. **所有方法在 Sparse 下都比 Standard 好**（图 0c），说明 Standard 中的其他奖励会分散学习。

同一个算法换一种奖励设置，早期速度就从"最快"变成"落后"。这说明 DreamerV3 的早期劣势与**奖励的设置方式**有关，而不是 model-based 方法本身学得慢。

### 1.2 问题：Standard 下，DreamerV3 训练早期在采到木头后也很少放工作台

![图 1](../../figures/extension/final/fig1_problem.png)

*图 1：前 250k 步。(a) Standard 下的放工作台成功率；(b) Standard 下，在"本局已经采到木头"的局中放了工作台的比例；(c) Sparse 下的放工作台成功率。黄色区域为训练早期 20k–60k 步；横向点线为未训练（随机初始化）策略的水平。DreamerV3 都是原版，按约定画成虚线。*

图 1b 是关键。放工作台需要先有木头，所以这里只看"本局已经采到木头"的局：

- **未训练的随机策略**在这些局中约有 16% 会放工作台（PPO、DreamerV3-12M、DreamerV3-1M 在第 0 步的局合并计算）；PPO 和 PPO-LSTM 从训练一开始就稳步上升。
- **DreamerV3-12M 在 20k–60k 步降到接近 0%**：3 个 seed 合并，在 319 局采到木头的局中只有 4 局放了工作台（1.3%），比随机策略还低。到 70k–80k 步，这个比例才突然回升。
- **DreamerV3-1M** 早期同样下降，40k 步之后一直停在 2%–16%，250k 步内没有恢复。

我们把这种现象称为"**回避**"，它对应两项实际测量：
1. 上面的行为比例：采到木头之后很少放工作台；
2. actor 内部的选择概率：在真实"马上就要放工作台"的状态上，actor 选择这个动作的概率只有随机水平的 1/70（见 1.3 节）。这项测量只来自原版的一次训练（R24）。

同一时期，DreamerV3-12M 照常采树苗（20k–80k 步为 88%–98%），喝水的比例也在上升，所以问题不是"什么都还没学会"。不过，同样需要消耗资源的放树苗在 20k 步也短暂下跌到 17%（4.4 节）。

DQN (3-step) 在早期也很低，但原因不同，见 1.3 节末尾。

### 1.3 诊断：为什么 DreamerV3 会回避一个有回报的动作

**DreamerV3 的学习方式。**
- world model 从回放缓冲区（replay buffer）中的真实记录学习环境动力学，以及一个 **reward head**（预测奖励 r̂_t）。
- actor π_θ 只在想象出的轨迹上学习，方法是 policy gradient（REINFORCE）。某个动作的好坏由优势 (R^λ_t − v_ψ(s_t)) / max(1, S) 决定：
  - 想象回报 R^λ_t 由 r̂_t、ĉ_t（是否继续）和 critic v_ψ 算出；
  - S 是原版用来统一回报尺度的系数。
- critic v_ψ 同时从想象和真实记录学习。其中从真实记录学习的部分是原版的一项损失 **repval**：用真实奖励算出回报，让 critic 去拟合（详见 2.2 节）。
- 但 **actor 从不直接接触真实奖励**。

**诊断方法。** 我们写了两个只读的诊断工具，在 DreamerV3-12M 的 checkpoint 上测量（图 3 的虚线）：

1. 在回放缓冲区中真实的"放工作台"事件上，reward head 预测了多少奖励（图 3a）；
2. 在 agent 真实放工作台之前的那个状态上：
   - actor 选择"放工作台"的概率（图 3c）；
   - 想象中放工作台的优势是否低于 actor 各动作的平均优势（图 3d）。

两项测量都在同一批固定的状态上进行：从原版的一次独立训练 R24 的回放缓冲区中挑出 48 次真实放工作台事件和 64 个"马上就要放工作台"的状态。

![图 3](../../figures/extension/final/fig3_mechanism.png)

*图 3：机制诊断，每种方法只有 1 次训练。虚线为原版 DreamerV3-12M（R24），实线为加入 RG-SI 后（seed 0，4.2 节讨论）。(a) reward head 在真实放工作台事件上的预测值（真实值为 1）；(b) 回放缓冲区中累计的放工作台事件数；(c) actor 在真实"马上就要放工作台"的状态上选择该动作的概率（对数坐标，点线为 17 个动作随机选的 1/17）；(d) 想象中放工作台的优势低于 actor 平均优势的状态比例。*

原版 DreamerV3-12M 的情况（虚线）：

- **reward head 很晚才学会这个奖励**：100k 步之前，预测值只有 0.05–0.16；到 100k 步才升到 0.40（图 3a）。
- **actor 主动压低这个动作**：40k–60k 步时，在恰好要放工作台的状态上，actor 选择它的概率只有 0.0008，约为随机选择（1/17 ≈ 0.059）的 1/70（图 3c）。
- **想象给出了负信号**：20k–40k 步时，80%–84% 的状态里，想象认为放工作台不如 actor 的平均选择；100k 步（reward head 学会时）这一比例降到 34%，同时 actor 选择它的概率回升（图 3d）。

**解释：想象中算进了代价，没有算进回报。**
- 放工作台会消耗 2 块木头。world model 很快就能学会这个代价：放完之后背包里的木头没了，之后状态的价值随之下降。
- 但工作台的 +1 很少出现，reward head 要到约 100k 步才学会。
- 于是在想象中，放工作台看起来是一个"消耗资源、没有回报"的动作，actor 就学会了不去做。可实际上，回放缓冲区里已经存着真实的"放了工作台、拿到 +1"的经历。
- PPO 直接用真实奖励计算优势，不存在这种不对称。

**为什么 Sparse 下没有这个问题。**
- Sparse 下只有放工作台一种奖励。reward head 不需要在大量常见奖励（醒来、采树苗等）中分辨出少见的工作台奖励，所以很快就能学会。
- 想象中也没有其他奖励可以和放工作台的代价相互比较。

**DQN (3-step) 的早期低迷是另一回事。**
- 在 500k 步的训练中，它选随机动作的比例在前 100k 步才从 100% 线性降到 5%（训练总步数的 20%），所以早期的动作接近随机；而且 Q-learning 本身起步较慢。
- 它没有"学会回避"：20k–60k 步时，采到木头后放工作台的比例约为 3%，但同期整体成功率也几乎为 0。
- 所以后文不把 DQN 作为主要对照。

### 1.4 研究问题

> DreamerV3 的早期落后，是不是因为 actor 只能从想象中学习，而想象中的奖励信号落后于真实经验？
> 如果给 actor 增加一项直接利用真实成功经验的训练信号，并在 world model 变可靠后逐步降低这项信号的权重，能否消除早期落后，同时不损害后期表现？

这个问题值得研究，原因有三：
1. 它把"model-based 方法早期为什么慢"定位到 DreamerV3 训练流程中的一个具体环节；
2. 训练早期正是真实交互最贵、最需要样本效率的阶段，而"用更少的真实交互步数学会"（learn with fewer steps）正是 model-based 方法的卖点，也是本项目 proposal 和 presentation 中提出的预期。Standard 下的早期落后与这一预期矛盾，需要解释（4.7 节）；
3. "代价容易预测、回报很少出现"的动作在实际任务中很常见（第 7 节）。

---

## 2. 研究猜想与算法设计

### 2.1 研究猜想

| 编号 | 猜想 | 如果成立，应该看到 |
|---|---|---|
| **H1** | 早期落后来自"想象中缺少回报"导致的回避 | 给 actor 增加真实经验的训练信号后，回避消失，放工作台提前 |
| **H2** | world model 可靠之后，继续以固定权重模仿过去的经验会把策略拉向过去的行为；按 reward head 的可靠度调节权重可以避免这一点 | 权重固定的 SI 在训练后期可能变差，RG-SI 后期不受损 |
| **H3** | DreamerV3-1M 学不会，部分原因是它的 reward head 长期不准，想象给出的信号长期不可用 | RG-SI 在 1M 上的权重 g 长期保持较高；1M 能学会原本学不会的任务 |

### 2.2 原版 DreamerV3 的训练流程

![图 2a](../../figures/extension/final/fig2a_dreamerv3_original.png)

*图 2a：原版 DreamerV3 的训练流程。① 与环境交互，数据存入回放缓冲区；② 在真实回放序列上训练 world model；③ 在想象中训练 actor 和 critic。符号沿用 DreamerV3 原文。*

DreamerV3 的每个训练步包括三部分：

- **① 交互**：actor π_θ 在真实环境中行动，记录 (x_t, a_t, r_t, c_t) 存入回放缓冲区。其中 x_t 是观测，c_t 表示这一局是否继续。
- **② world model 学习**：
  - 从回放缓冲区采样真实序列；
  - encoder q_φ(z_t | h_t, x_t) 编码观测，RSSM 得到模型状态 s_t = (h_t, z_t)；
  - decoder x̂_t、reward head r̂_t、continue head ĉ_t 分别预测观测、奖励和是否继续；
  - 损失为 L_pred(x̂_t, r̂_t, ĉ_t) + L_dyn + L_rep，后两项是 KL 项。
- **③ 在想象中学习行为**：
  - 从每个 s_t 出发，用 RSSM 的先验和 actor 的动作想象 H = 15 步，奖励由 r̂_t 给出，是否继续由 ĉ_t 给出；
  - 在想象轨迹上计算 λ-return R^λ_t；
  - critic v_ψ 拟合 R^λ_t，actor 用 REINFORCE 按优势 (R^λ_t − v_ψ(s_t)) / max(1, S) 更新。

**repval（原版的回放价值损失）。**
- 除了在想象中训练，critic 还在真实回放序列的状态 s_t 上，拟合由真实奖励算出的 λ-return，记为 R^rep_t。这项损失在官方代码中叫 `repval`，权重为 0.3。
- 计算 R^rep_t 时，每一步的自举项用的是从该状态出发的想象回报 R^λ_t（官方代码 `repl_loss` 中的 `boot`）。

**关键点**：
- 真实奖励只通过 repval 进入 critic，**actor 的梯度完全来自想象**。只要 reward head 还没学会某个奖励，actor 就"看不到"这个奖励。
- 这正是 1.3 节诊断出的问题所在。

### 2.3 方法：可靠度门控自模仿（Reliability-Gated Self-Imitation，RG-SI）

**命名与组成。** 方法名由两部分组成，分别对应两个新增模块：

- **Self-Imitation（自模仿，简称 SI）**：agent 模仿**自己过去**在真实环境中做过、而且结果**好于预期**的动作。
  - 它不需要专家示范，模仿的对象来自自己的回放缓冲区。
  - 这个思想来自 Self-Imitation Learning（Oh et al., ICML 2018），原本用于 model-free 方法。我们把它作为 DreamerV3 actor 的第二个训练信号。
- **Reliability-Gated（可靠度门控）**：自模仿这项损失的权重 g 不是固定的，而是由 reward head 的可靠程度决定。可靠程度用 reward head 在真实奖励事件上的预测误差衡量：
  - 预测越不准，g 越大，actor 越依赖真实经验；
  - 预测越准，g 越小，actor 主要回到在想象中学习。

两部分合起来就是 **RG-SI**。

实验中还有一个对照版本，只有自模仿、权重固定为 g = 1，称为 **SI**，用来检验门控的作用。实验记录和配置文件中，SI 记为 V1，RG-SI 记为 V2。

![图 2b](../../figures/extension/final/fig2b_dreamerv3_rgsi.png)

*图 2b：加入 RG-SI 后的 DreamerV3。蓝灰色的 ①②③ 与图 2a 完全相同；橙色的 ④ 是新增部分。④ 的输入从原版 repval 使用的回放序列上分出（细橙线，不回传梯度）；橙色虚线为只读信号（reward head 在回放状态上的预测 r̂_t）；粗橙线是唯一新增的梯度，只更新 actor π_θ。*

**新增部分的计算步骤（对照图 2b）：**

1. **取输入。** 从 repval 使用的回放序列中取回放状态 s_t、实际动作 a_t、真实奖励 r_t，并复用 repval 已经算好的回放回报 R^rep_t。同一个 critic 在回放状态上给出 v_ψ(s_t)。以上都不回传梯度。
2. **自模仿优势。** A⁺_t = max(R^rep_t − v_ψ(s_t), 0) / max(1, S)。
   - 只保留"真实结果好于 critic 预期"的动作；
   - 除以 max(1, S) 是为了与原版 actor 损失使用同一个尺度。
3. **可靠度门控。** 从 reward head 读取它在回放状态上的预测 r̂_t（不回传梯度）。
   - 取本批中拿到成就奖励的时刻 E = {t : |r_t| > 0.5}，生命值变化的 ±0.1 不计入；
   - 计算 g = mean_{t∈E} min(|r̂_t − r_t|, 1)；E 为空时 g = 1。
4. **自模仿损失。** L_SI = −g · mean_t[A⁺_t · log π_θ(a_t | s_t)]，其中 a_t 是回放序列中实际执行的动作。它的梯度只进入 actor π_θ，与原有的想象梯度相加。

**原有部分与本研究新增部分的区分：**

| 部分 | DreamerV3 原有（不改动） | 本研究新增 |
|---|---|---|
| world model（②） | encoder、RSSM、decoder、reward head、continue head，及其损失 | 无改动；只**读取** reward head 在回放状态上的预测 |
| critic v_ψ | 在想象轨迹上拟合 R^λ_t，在回放序列上拟合 R^rep_t（repval） | 无改动；只**读取** v_ψ(s_t) 和已算好的 R^rep_t |
| actor π_θ | 只用想象轨迹上的 REINFORCE 梯度 | **新增第二个梯度来源**：回放序列上的自模仿损失 |
| 两个 actor 梯度来源的相对权重 | – | **新增权重 g**（由 reward head 的误差决定） |
| 数据采样、网络结构、训练循环 | – | 无改动 |

**设计选择及理由：**

- **为什么模仿真实动作，而不是修正想象？** 诊断显示，问题在于 reward head 落后于真实经验，而真实的成功经验已经在回放缓冲区里。直接让 actor 从这些经验学习，不需要等 world model 学会，也不改变 world model 的训练。
- **为什么只模仿 R^rep_t > v_ψ(s_t) 的动作？**
  - 只有"比当前预期更好"的经验才值得模仿，否则会把过去较差的行为也学回来。
  - 只模仿正优势也让我们不需要对过去策略产生的数据做重要性采样修正，这沿用了 SIL 原论文的设计。
- **为什么用 reward head 的误差做权重？** 它直接衡量"想象中的奖励有多可信"，而这正是问题的根源。它可以在训练中直接算出，不需要额外的网络、多个模型的集成，或人为设定的时间表。
- **为什么要调节权重？** world model 可靠之后，想象能比有限的历史经验提供更好的训练信号；如果一直以满权重模仿过去，策略可能被拉向过去的行为（4.3 节：12M 上权重固定的 SI 在 3 个 seed 中有 2 个训练结束时较低）。
- **为什么全部 stop-gradient？** 保证 world model 和 critic 的训练与原版完全相同，改动只作用于 actor，便于把效果归因到这项改动。
- **尺度和超参数。** 自模仿优势除以原版 actor 使用的回报尺度 max(1, S)，使两个梯度来源的量级可比；权重 λ_SI = 1 和奖励事件阈值 0.5 在看到结果前就已固定，没有调参。

**预期如何解决问题。**
1. 在 reward head 学会少见奖励之前，自模仿会抵消想象给出的负信号，actor 不再回避有回报的动作；
2. actor 因此在真实游戏中继续收集成功经验，reward head 也能更早学会这个奖励；
3. 之后 g 下降，降低自模仿的权重，避免长期模仿过去的行为。

### 2.4 算法（Algorithm 1，用于正式报告）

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

符号沿用 DreamerV3 原文：x_t 观测，c_t 是否继续，s_t = (h_t, z_t) 模型状态，r̂ 和 ĉ 为 reward head 和 continue head，π_θ 为 actor，v_ψ 为 critic，R^λ 为想象轨迹上的 λ-return（第 7、9 行的 s、a 指想象轨迹上的状态和动作），R^rep_t 为回放序列上的 λ-return。sg(·) 表示 stop-gradient，S 为回报分布 5%–95% 分位数之差（代码中下限为 1，即 max(1, S)），η 为熵系数（3e-4），β 为 repval 的权重（0.3），κ = 0.5，λ_SI = 1。
第 1–9 行与第 18 行是原版 DreamerV3；**第 10–17 行是本研究新增或修改的部分**。

**关键行的作用：**

| 行 | 作用 | 说明 |
|---|---|---|
| 7 | 原版 actor 损失 | 只依赖想象回报 R^λ；当 r̂ 落后于真实奖励时，R^λ 会低估有回报动作的价值，这是回避的来源 |
| 8–9 | 原版 critic 的 repval 分支 | 真实奖励只在这里进入学习，并且只进入 critic；R^rep_t 的自举项是 R^λ（官方代码 `repl_loss` 的 `boot`） |
| 10 | 自模仿优势 | 复用第 8 行的 R^rep_t 和 critic 的 v_ψ(s_t)，不增加新的估计器；max(·, 0) 保证只模仿"好于预期"的动作 |
| 12–13 | 可靠度门控 | 在本批次的成就奖励事件（\|r_t\| > κ，不含生命值的 ±0.1）上衡量 reward head 的误差；早期 g ≈ 1，reward head 学会后 g 下降 |
| 16 | 自模仿损失 | 对 replay 中**实际执行的动作** a_t 做加权的最大似然；s_t 做 stop-gradient，只训练 actor π_θ |
| 17 | actor 更新 | 两个梯度来源相加：想象（第 7 行）提供对未见过动作的评估，真实经验（第 16 行）纠正想象中缺失的回报 |

额外计算：每步在回放序列上多一次 actor 和 critic 的前向、以及 reward head 的一次前向。同一块 GPU 上实测训练时间增加约 15%
（50k→150k：原版 3164 s，SI 3641 s，RG-SI 3650 s）。

### 2.5 实现细节（内部参考，不放入报告）

改动位于 `third_party/dreamerv3/dreamerv3/agent.py` 的 `Agent.loss` 中、`repval` 分支之后（补丁：`third_party/patches/dreamerv3-sil-actor-branch-*.patch`，
说明见 `third_party/PATCHES.md` 第 2 条）。下面是实际代码：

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

- **新增配置**：`agent.loss_scales.sil`（λ_SI，默认 0 即原版行为）、`agent.sil_gate`（`none` = SI / `reward_error` = RG-SI）、`agent.sil_event`（κ = 0.5）。
  实验配置还在 `logger.filter` 中加入 `train/sil/`，以记录门控 g 和 R^rep_t > v_ψ(s_t) 的比例。
- **动作对齐**：`prevact[:, t]` 是导致 s_t 的上一个动作，所以 s_t 上执行的动作是 `prevact[:, t+1]`（已在 `_apply_replay_context` 中核对）。
- **为什么 `losses['sil']` 在关闭时仍为零张量**：DreamerV3 断言损失项集合与 `loss_scales` 的键完全一致。
- **代码中没有出现的东西**：没有改 world model、critic 的损失，没有新的网络参数，没有改 replay 采样。
### 2.6 与已有工作的关系

| 工作 | 相同点 | 不同点 |
|---|---|---|
| Self-Imitation Learning（Oh et al. 2018） | 自模仿损失的形式 | 原工作用于 model-free 的 A2C/PPO；我们用于只在想象中训练的 DreamerV3 actor，并加入由 reward head 误差决定的权重 |
| CVRL（Ma et al. 2020） | 在 Dreamer 上增加一项基于真实数据的 model-free 损失 | CVRL 加的是 SAC 损失；我们只给 actor 加自模仿项，不需要 Q 函数，权重随 reward head 的可靠程度变化 |
| STEVE（Buckman et al. 2018）、MBPO（Janner et al. 2019） | 按模型可信度调节对模型的依赖 | 它们调节想象长度或模拟数据的比例；我们调节 actor 两个梯度来源的相对权重，依据是 reward head 的误差 |
| TDMPBC（2025） | 在 model-based 方法（TD-MPC2）上做自模仿 | 不是 DreamerV3，没有按模型可靠程度调节权重，也没有针对"回避有回报的动作"做诊断 |

**本研究的贡献：**
1. 诊断出 DreamerV3 在多种奖励并存时回避有回报动作的现象，并直接测量了它的原因（reward head 学得晚，actor 选择概率被压低）；
2. 设计可靠度门控自模仿（RG-SI），在 DreamerV3 中加入一项基于真实经验的 actor 训练信号，其权重由 reward head 的误差决定；
3. 在两个模型规模上各用 3 个 seed 验证，并用权重固定的 SI 作对照，区分自模仿本身（主要作用于早期）和权重调节（主要作用于 12M 的后期）各自的作用；
4. 用全部 22 个成就的综合评估和"达到 20% / 50% 所需步数"，说明 DreamerV3 在什么条件下能用更少的步数学会。

---

## 3. 实验设置与对照组选择

**环境与评估。**
- 与主项目完全相同：Crafter 1.8.3，目标是 place_table，使用 **Standard 奖励**。
- 训练用 50 张地图；评估用另外 50 张固定地图（held-out），每张地图玩 1 局。每 10k 步评估一次，所有方法、所有 seed 都用同样的 50 张评估地图。
- 所有指标都在 held-out 地图上计算。

**统计口径。**
- **seed**：同一配置只换随机种子、从头独立训练一次，算一个 seed。
- **合并**：把所述时间段内各个 seed、各次评估的局放在一起，算其中放了工作台的局所占的比例。例如 12M 在 20k–100k 步的数字，用的是 3 个 seed × 9 次评估 × 50 张地图 = 1350 局。
- **方括号**：按合并后总局数算出的 95% Wilson 置信区间。

**为什么只做 Standard。** 回避现象只出现在 Standard 下（图 1c）。Sparse 下 DreamerV3 已经是学得最快的方法，没有需要修正的早期落后。

**方法与角色：**

| 方法 | 角色 | 用在哪些图 | seed 数 / 训练步数 | 来源 |
|---|---|---|---|---|
| DreamerV3-12M | **主对照**（原版） | 全部 | 3 / 250k | 主项目 R13；机制诊断用另一次独立训练 R24 |
| **DreamerV3-12M + RG-SI** | **本研究方法** | 图 3–9 | 3 / 250k（seed 1、2 从 150k 续跑，见下） | 新训练（R41） |
| DreamerV3-12M + SI | 检验门控：只有自模仿，权重固定为 1 | 图 5、7、8、9 | 3 / 250k | 新训练（R42） |
| DreamerV3-1M | 小模型主对照（检验 H3） | 图 4–8 | 3 / 250k | 主项目 R15 |
| **DreamerV3-1M + RG-SI** | 小模型上的本研究方法 | 图 4–8 | 3 / 250k | 新训练（R39） |
| DreamerV3-1M + SI | 小模型上检验门控 | 图 5、7、8 | 3 / 250k | 新训练（R40） |
| PPO | 背景参照：比较学习速度和综合表现 | 图 0、1、4、6–9 | 3 / 250k（图 0 为 500k） | 主项目 R16 |
| PPO-LSTM、DQN (3-step) | 基础实验回顾，说明早期回避是 DreamerV3 特有的；在图 9 中比较学习所需步数 | 图 0、1、9 | 3 / 500k（图 9 只用前 250k） | 主项目 R17、R18 |
| Sparse 奖励下的 PPO、PPO-LSTM、DQN (3-step)、DreamerV3-12M | 只用于图 9：world model 能直接预测目标奖励时，各方法学会所需的步数 | 图 9 | 3 / 前 250k | 主项目（E5） |

**对照组选择的理由。**
- 研究问题是"DreamerV3 早期为什么落后、能否修正"，所以主对照是同一台机器、同一配置的原版 DreamerV3。
- PPO 是早期学得最快的 model-free 方法，作为"早期速度能达到多少"的背景参照，不是要和 RG-SI 比谁更好。
- PPO-LSTM 和 DQN (3-step) 早期都不比 PPO 快，而且跑在另一台机器上，只在回顾和问题展示（图 0、1）中出现，用来说明回避是 DreamerV3 特有的。
- DreamerV3-1M 必须纳入，因为 H3 需要它作为对照。

**变量控制。**
- 新实验只改 `agent.loss_scales.sil = 1.0` 和 `agent.sil_gate`，其余全部与主对照一致：size 配置、batch 16 × 64、train ratio 128、replay 100k、fp32、JAX 0.6.2、同一台机器（setup C）、同一组评估地图。
- λ_SI = 1 和事件阈值 0.5 在看到结果前就已固定，没有调参。

**训练步数与续跑。**
- 早期现象出现在 20k–100k 步；SI 和 RG-SI 的差别要等 g 下降后（约 100k 步以后）才能看出。所以所有新实验都训练到 250k 步，与 R13 的训练终点一致。
- 12M + RG-SI 的 seed 1、2 最初只训练到 150k 步（GPU 时间有限），之后用同一配置续跑到 250k 步：
  - 续跑从训练过程自动保存的最后一个完整状态开始（seed 1 为 146,352 步，seed 2 为 148,044 步），包括网络参数、优化器状态和回放缓冲区（DreamerV3 官方训练循环的 checkpoint 本身就保存这三项）。与一次不间断的训练相比，差别只在于正在进行的那一局重新开始、随机数状态不同，以及约 2k–4k 步重新训练；
  - 0–150k 步的评估用的 checkpoint 没有被覆盖，续跑后重新评估得到的 0–150k 结果与续跑前逐局完全相同（每个 seed 1600 局）；
  - 续跑的这两个 seed 的训练记录 `train_episodes.csv` 只覆盖 0–150k 步，本研究的所有结果都来自每 10k 步一次的 checkpoint 评估，不使用这个文件。
- 其余新实验都从头一次训练完成。

**主要指标：**
- **早期**：
  - 20k–100k 步合并的放工作台成功率；
  - 成功率**连续两个 checkpoint 达到 20%** 的最早步数（每个 seed 单独算）；
  - 20k–60k 步、已采到木头的局中放了工作台的比例（直接衡量回避）。
- **后期**：240k 和 250k 步合并的成功率，沿用主项目对 final 的定义；以及连续两个 checkpoint 达到 50% 的最早步数。
- **整体**：Crafter score（Crafter 原论文定义：S = exp(mean_i ln(1 + 100·s_i)) − 1，s_i 为第 i 个成就的成功率，共 22 个成就；它对"做到了多少种成就"更敏感）。
  - 4.1 节和第 5 节的 Crafter score 用 held-out 地图，与成功率一致；
  - 4.6 节的全成就综合评估用全部 100 张评估地图（50 张训练地图 + 50 张 held-out 地图），因为综合表现关心的是 agent 的整体能力，而不是对新地图的泛化，局数也多一倍。另外给出每个 seed 在 0–250k 步上 Crafter score 曲线的平均值（相当于曲线下面积），同时反映学得多快和最终多好。
- **机制**：权重 g、reward head 对工作台事件的预测、actor 在要放工作台的状态上的选择概率。

---

## 4. 实验结果与分析

### 4.1 主要结果：早期落后被消除，12M 后期不变差，1M 学会了任务（图 4）

![图 4](../../figures/extension/final/fig4_main_results.png)

*图 4：引入 RG-SI 前后的对比（held-out 地图，每种方法 3 个 seed 合并）。上排 DreamerV3-12M，下排 DreamerV3-1M；从左到右依次为放工作台成功率、已采到木头的局中放了工作台的比例、Crafter score。虚线为原版，同色实线为加 RG-SI，灰色实线为 PPO（背景参照）。逐 seed 的数值见 [figB1_main_results.png](../../figures/extension/brief/figB1_main_results.png) 和 [per_seed_table.md](../../results/analysis/extension/per_seed_table.md)。*

**DreamerV3-12M（上排）：RG-SI 消除了原版在 20k–60k 步几乎不放工作台的阶段。**

- **每个 seed 都更早达到 20%。** 连续两个 checkpoint 达到 20% 的最早步数，从 70k / 80k / 130k 提前到 40k / 60k / 40k（按 seed 0 / 1 / 2 排列，提前 20k–90k 步）。
  - 原版的 seed 2 到 120k 步仍只有 0–8%；加 RG-SI 的 seed 2 在 40k 步就达到 32%。
- **早期成功率与 PPO 持平。**
  - 20k–100k 步合并成功率：RG-SI 为 **24.0%** [22–26]，PPO 为 24.8% [23–27]，两者区间重叠；原版只有 9.3% [8–11]，区间与两者都不重叠。
  - 逐 seed 看，RG-SI 为 24.7% / 20.9% / 26.4%，原版为 12.9% / 14.9% / 0.2%，RG-SI 的每个 seed 都高于原版的每个 seed。
- **回避消失。** 20k–60k 步、已采到木头的局中放了工作台的比例：RG-SI 为 **37%**，原版为 1%，PPO 为 42%。
- **后期没有变差。** 240k–250k 步：RG-SI 为 **64.0%** [58–69]，原版为 58.0% [52–63]，区间重叠。
  - 逐 seed 看，RG-SI 为 64% / 65% / 63%，原版为 63% / 48% / 63%；合并后的差别主要来自原版 seed 1。
  - 所以能说的是"后期不低于原版，而且 3 个 seed 很一致"，不能说后期显著更高。
- **达到 50% 也更早。** 连续两个 checkpoint 达到 50% 的步数：RG-SI 为 160k / 190k / 190k，原版为 220k / 200k / 210k，PPO 为 180k / 250k 内未达到 / 240k。
- **Crafter score。** 除第 0 步外，RG-SI 在每个 checkpoint 都不低于原版；240k–250k 步为 5.7 对 3.6（held-out 地图）。全部 22 个成就的分析见 4.6 节。
- **放工作台的优势集中在早期。** 原版在约 80k 步"突然学会"之后，两者放工作台的成功率差距明显缩小。RG-SI 解决的主要是原版早期那段几乎不放工作台的阶段。

**DreamerV3-1M（下排）：RG-SI 让原本学不会的小模型学会了。**

- **3 个 seed 都学会了。** 原版 3 个 seed 在 250k 步内都没有连续两个 checkpoint 达到 20%；RG-SI 的 3 个 seed 分别在 140k / 110k / 180k 步达到。
- **训练结束时的成功率。** 240k–250k 步：**1.7% → 28.7%**（95% 区间 [1–4] 对 [24–34]，不重叠）。逐 seed 为 0% / 1% / 4% 对 29% / 33% / 24%。
- **回避减轻。** 20k–60k 步、已采到木头的局中放了工作台的比例：15% → 33%。
- **Crafter score。** 除第 0 步外，每个 checkpoint 都更高；250k 步时为 3.6 对 2.4。
- **仍明显低于 12M。** 1M + RG-SI 仍低于 12M（28.7% 对 12M 原版的 58.0%）。一个原因是前置条件：在 240k–250k 步：
  - 1M + RG-SI 有 53% 的局采到木头，12M + RG-SI 为 88%；
  - 在采到木头的局中，两者放工作台的比例分别为 54% 和 73%。

### 4.2 机制验证：RG-SI 绕过了想象中的错误信号，并间接让 reward head 更早学会（图 3 实线）

图 3 中，原版为 R24 的一次训练，RG-SI 为 seed 0 的一次训练。以下结论都是单次训练的结果。

- **actor 不再压低这个动作**（图 3c）：20k–60k 步时，RG-SI 的 actor 选择放工作台的概率为 0.031–0.038，是原版（0.0008）的约 40 倍，接近随机选择的 1/17。
- **想象本身没有被修正**（图 3d）：RG-SI 不改动 world model，20k–60k 步时，想象仍在 59%–72% 的状态中认为放工作台不如 actor 的平均选择。也就是说，RG-SI 不是修正了想象中的错误信号，而是用真实经验的训练信号**抵消**了它。这与设计一致，也支持 H1。
- **间接效应：reward head 更早学会工作台奖励**（图 3a、3b）。
  - RG-SI 不向 world model 回传梯度，但它的 reward head 比原版约早 20k 步学会工作台奖励：80k 步时预测值为 0.44 对 0.11，预测值超过 0.5 的事件比例为 42% 对 6%。
  - 原因在数据：不再回避之后，40k–60k 步时回放缓冲区中的真实放工作台事件是原版的 4–6 倍（34 对 8 次，76 对 13 次）。
  - 这形成一个循环：actor 不再回避 → 真实游戏中放得更多 → 回放缓冲区里的成功经历更多 → reward head 更早学会 → 想象中的信号更早变正确。

### 4.3 权重 g 的作用：SI 与 RG-SI 的对比（图 5）

![图 5](../../figures/extension/final/fig5_gate_ablation.png)

*图 5：门控对照（held-out 地图，每种方法 3 个 seed 合并）。(a) 12M 和 (b) 1M 的放工作台成功率：虚线为原版，点划线为 SI（权重固定为 1），实线为 RG-SI；(c) RG-SI 训练中的权重 g，细线为单个 seed，粗线为 3 个 seed 的平均；SI 恒为 1。*

- **早期两者一样有效。** 自模仿本身就能消除回避，门控在早期几乎不起作用：
  - 12M：20k–100k 步的成功率 SI 为 23.9% [22–26]，RG-SI 为 24.0% [22–26]；连续两个 checkpoint 达到 20% 的步数 SI 为 60k / 60k / 30k，RG-SI 为 40k / 60k / 40k；20k–60k 步、已采到木头的局中放工作台的比例 SI 为 41%，RG-SI 为 37%，原版为 1%。
  - 这符合设计：早期 reward head 还不准，g 接近 1，RG-SI 本来就和 SI 差不多。
- **12M 后期 SI 较低，而且不稳定。**
  - 240k–250k 步：SI 为 **49.3%** [44–55]，RG-SI 为 **64.0%** [58–69]，原版为 58.0% [52–63]。SI 与 RG-SI 的合并区间不重叠。
  - 逐 seed 看，SI 为 47% / 38% / 63%，RG-SI 为 64% / 65% / 63%：SI 有 2 个 seed 明显较低，1 个与 RG-SI 相同。SI 的 seed 1 到 250k 步还没有连续两个 checkpoint 达到 50%。
  - Wilson 区间把所有局当作独立样本，没有考虑 seed 之间的差别；SI 的 seed 之间差别很大，所以这只能算中等强度的证据：**门控在 12M 后期很可能有益，主要体现为结果更稳定**。
- **SI 后期较低的直接原因是采到木头的局变少，而不是又开始回避。**
  - 240k–250k 步，采到木头的局的比例：SI 为 72%（逐 seed 71% / 65% / 80%），RG-SI 为 88%，原版为 82%；
  - 在采到木头的局中放工作台的比例三者接近：SI 68%，RG-SI 73%，原版 70%；
  - SI 中采到木头最多的 seed 2（80%）正是放工作台最多的那个（63%）。
  - 为什么权重固定时采木头变少，我们没有直接测量。一个可能的解释是：固定权重会一直以最大强度模仿回放缓冲区里"曾经好于预期"的各种动作，把行为分散到更多成就上（4.6 节中 SI 做木镐、做木剑的比例也很高）。
- **权重 g 按设计变化**（图 5c，3 个 seed 的平均，各 seed 几乎重合）。
  - 12M：g 从训练开始时的 0.97 降到 20k 步的 0.61、40k 步的 0.41、240k 步的 0.21。
  - 1M：reward head 一直较弱，g 下降得慢得多：40k 步为 0.85，100k 步为 0.53，240k 步仍为 0.43。这与 H3 的预期一致：模型越不可靠，越依赖真实经验。
- **1M 上 RG-SI 早期略好于 SI。**
  - 20k–100k 步的成功率：RG-SI 为 12.7% [11–15]（逐 seed 12.9% / 12.9% / 12.4%），SI 为 9.5% [8–11]（7.6% / 9.1% / 11.8%）；RG-SI 每个 seed 都高于 SI 的每个 seed，但差距不大。
  - 20k–60k 步、已采到木头的局中放工作台的比例：33% 对 24%。
  - 连续两个 checkpoint 达到 20% 的步数没有一致差别（RG-SI 140k / 110k / 180k，SI 200k / 110k / 100k）；训练结束时两者区间重叠（28.7% [24–34] 对 24.7% [20–30]）。
  - 1M 的 g 一直较高，RG-SI 与 SI 的差别本来就应该比 12M 小；早期的小差别从哪里来，我们没有进一步分析。
- **综合表现上两者接近。** 全部 22 个成就的 Crafter score，SI 和 RG-SI 差别不大（4.6 节）。门控的作用主要体现在"采木头 → 放工作台"这条链上。

### 4.4 其他成就：放树苗、做木剑也有类似改善（图 6）

![图 6](../../figures/extension/final/fig6_other_achievements.png)

*图 6：其他成就（held-out 地图，每种方法 3 个 seed 合并）。左两列是需要消耗资源的动作（放树苗消耗一棵树苗；做木剑在工作台旁消耗木头），右列是不消耗资源的对照（喝水）。虚线为原版，实线为加 RG-SI，灰色为 PPO。*

新损失并不针对工作台：只要真实结果好于预期，任何动作都会被模仿；权重 g 用的也是所有成就奖励。因此我们检查了图 6 中的三个成就：

- **放树苗**与放工作台出现了同一类下跌：原版 12M 在 20k 步跌到 17%；原版 1M 在 40k 步跌到 10%，到约 120k 步才恢复。加 RG-SI 后两者都没有这个下跌（12M 在 20k 步为 88%，1M 在 40k 步为 73%）。
- **做木剑**（工具链更深一步）：原版 12M 在 250k 步内一直接近 0；RG-SI 12M 在 150k 步达到 11%，240k–250k 步为 20%（逐 seed 32% / 8% / 19%）；PPO 在 240k–250k 步为 6%。
- **喝水**（不消耗资源，作为对照）：
  - 12M：没有一致的方向。RG-SI 在 20k–40k 步略高、60k–150k 步略低；240k–250k 步两者相同（77% 对 78%）。
  - 1M：RG-SI 从约 80k 步起略高（240k–250k 步为 61% 对 55%）。
  - 所以，"只影响需要消耗资源的动作"这一说法在 12M 上成立，在 1M 上不完全成立。
- **Crafter score** 在 12M 和 1M 的早期、后期都更高（图 4 右列）。

这些结果说明改善不只出现在工作台上。4.6 节把 22 个成就放在一起做综合评估。

### 4.5 其他发现（包括负面结果）

- **权重 g 对少见奖励不够敏感。**
  - g 是本批所有成就奖励的平均误差，主要由醒来、采树苗这类常见奖励决定。
  - 12M 的 g 在 20k 步就降到 0.59，而这时 reward head 对放工作台的预测只有约 0.05，要到 80k 步之后才变好。也就是说，g 在少见奖励还没学会时就开始减弱自模仿。
  - 按奖励种类分别计算 g 可能更好，本研究没有验证。
- **少数成就在早期有所下降。** 1M 在 20k–100k 步打僵尸的比例从 6.3% 降到 1.5%（240k–250k 步时反而为 2.3% 对 5.0%）。12M 打僵尸在 240k–250k 步为 28%（原版）对 26%（RG-SI），没有明显差别。这说明自模仿会改变 agent 在各成就之间的行为分配，在 1M 早期影响了打僵尸。
- **单个 seed 的结论可能被推翻。** 只有 seed 0 时，SI 的 Crafter score 高于 RG-SI（5.3 对 4.6），看起来像"SI 探索更广"；补齐 3 个 seed 后，两者的 Crafter score 接近，RG-SI 略高（240k–250k 步，held-out 地图 5.2 对 5.7）。原先的解读不成立。这也说明 Crafter score 在单个 seed 上波动很大（RG-SI 三个 seed 为 4.6、6.6、4.7）。
- **训练开销约 15%**（2.4 节）。

### 4.6 全成就综合评估：RG-SI 提高的是整体能力，不只是放工作台（图 7、图 8）

**为什么要做综合评估。**
- Standard 奖励下，22 个成就每个在一局中第一次完成时都给 +1。这些成就构成一棵技术树：采木头 → 放工作台 → 做木镐、木剑 → 采石头 → ……。
- 所以放工作台不是"成功率越高越好"的终点，而是通往后面成就的一个中间里程碑：越早学会，后面的成就越早有机会出现。单看放工作台的成功率，不能完整衡量方法的好坏。
- 我们用三个综合指标，在全部 100 张评估地图（50 张训练地图 + 50 张 held-out 地图）上计算：
  1. **Crafter score**（Crafter 原论文的官方综合分）：22 个成就成功率的几何平均。只要有成就为 0，分数就会被拉低，所以它奖励"做到更多种成就"；
  2. **每局完成的成就数**：直接相加，常见成就权重大；
  3. **Crafter score 曲线的平均值**：每个 seed 在 0–250k 步所有 checkpoint 上的平均，再给出 3 个 seed 的均值 ± 标准差。它同时反映学得多快和最终多好。
- 在里程碑中，我们按约定把**采木头**和**放工作台**作为典型挑出来，并列出后续的做木镐、做木剑。

![图 7](../../figures/extension/final/fig7_all_achievements.png)

*图 7：全成就综合评估（全部 100 张评估地图，每种方法 3 个 seed 合并）。上排 DreamerV3-12M，下排 DreamerV3-1M；从左到右依次为 Crafter score、采木头的比例、放工作台的比例。虚线为原版，点划线为 SI，实线为 RG-SI，灰色为 PPO。*

| 方法 | Crafter score 曲线平均 0–250k（3 个 seed 均值 ± 标准差） | Crafter score 20k–100k | Crafter score 240k–250k | 每局成就数 20k–100k | 每局成就数 240k–250k |
|---|---|---|---|---|---|
| PPO | 3.60 ± 0.11 | 3.42 | 4.99 | 4.14 | 5.16 |
| PPO-LSTM | 3.25 ± 0.12 | 2.95 | 4.08 | 3.86 | 4.60 |
| DQN (3-step) | 2.37 ± 0.08 | 1.96 | 3.87 | 2.58 | 4.84 |
| DreamerV3-12M（原版） | 2.92 ± 0.20 | 2.67 | 3.67 | 3.87 | 5.33 |
| DreamerV3-12M + SI | 4.01 ± 0.41 | 3.51 | 5.79 | 4.29 | 5.73 |
| **DreamerV3-12M + RG-SI** | **4.11 ± 0.29** | **3.56** | **6.22** | **4.36** | **6.17** |
| DreamerV3-1M（原版） | 1.92 ± 0.11 | 2.01 | 2.38 | 2.58 | 3.81 |
| DreamerV3-1M + SI | 2.72 ± 0.07 | 2.33 | 3.67 | 3.39 | 4.45 |
| **DreamerV3-1M + RG-SI** | **2.98 ± 0.20** | **2.44** | **4.33** | **3.48** | **4.67** |

*数据来自 [composite_table.md](../../results/analysis/extension/composite_table.md)；各成就的比例见 [achievement_rates.csv](../../results/analysis/extension/achievement_rates.csv)。*

**木头这条技术链上的里程碑（全部 100 张地图，各局中完成该成就的比例）：**

| 方法 | 采木头 早期 → 训练结束 | 放工作台 早期 → 训练结束 | 做木镐 训练结束 | 做木剑 训练结束 |
|---|---|---|---|---|
| PPO | 57% → 80% | 25% → 56% | 15% | 6% |
| DreamerV3-12M（原版） | 55% → 84% | 9% → 58% | 0% | 0% |
| DreamerV3-12M + SI | 57% → 82% | 26% → 60% | 16% | 14% |
| **DreamerV3-12M + RG-SI** | 58% → **91%** | 27% → **72%** | **22%** | **20%** |
| DreamerV3-1M（原版） | 30% → 42% | 3% → 1% | 0% | 0% |
| DreamerV3-1M + RG-SI | 39% → 62% | 12% → 33% | 7% | 6% |

*早期为 20k–100k 步，训练结束为 240k–250k 步。这里的放工作台比例包含训练地图，所以高于前文只用 held-out 地图的数字。*

**主要发现：**

1. **原版 DreamerV3-12M 的技术树停在工作台。** 训练结束时它放工作台的比例与 PPO 相当（58% 对 56%），每局完成的成就数甚至略多（5.33 对 5.16，主要来自喝水 76% 对 56%、打僵尸 30% 对 4%），但 250k 步内从来没有做出木镐和木剑（0%）。Crafter score 因此只有 3.67，低于 PPO 的 4.99。
2. **RG-SI 让 12M 在综合表现上超过 PPO。**
   - Crafter score 曲线平均 4.11 ± 0.29 对 PPO 3.60 ± 0.11，原版 2.92 ± 0.20；逐 seed 为 4.04 / 4.43 / 3.86，每个 seed 都高于原版和 PPO 的每个 seed（原版 2.83 / 3.15 / 2.79，PPO 3.72 / 3.51 / 3.57）。
   - 训练结束时 Crafter score 6.22 对 PPO 4.99；做木镐、做木剑约 20%，PPO 为 15% 和 6%。
   - 从图 7a 看，40k 步以后，除 80k、90k、110k、160k 四个 checkpoint 略低外，RG-SI 的 Crafter score 都高于 PPO。
   - 解释：放工作台提前约 40k 步学会，后续的做工具也就有更多训练时间。这正是"在里程碑式的任务中，学得越快越好"的体现。
3. **门控对综合表现影响不大。** SI 与 RG-SI 的 Crafter score 曲线平均为 4.01 ± 0.41 对 4.11 ± 0.29，训练结束为 5.79 对 6.22，差别在 seed 之间的波动范围内。门控的作用主要在采木头和放工作台上（91% 对 82%，72% 对 60%）。
4. **1M 的整体能力也提高了，但仍低于 PPO。** Crafter score 训练结束时从 2.38 提高到 4.33，采木头从 42% 提高到 62%；但仍低于 PPO（4.99、80%）。

![图 8](../../figures/extension/final/fig8_achievement_breakdown.png)

*图 8：各成就的比例（全部 100 张评估地图，3 个 seed 合并）。左列为早期 20k–100k 步，右列为训练结束 240k–250k 步；上排 12M，下排 1M。灰色为 PPO，斜线空心柱为原版，带点的浅色柱为 SI，实心柱为 RG-SI。只画出至少一种方法达到 2% 的成就。*

**各成就的早期学习（图 8 左列）。** 原版 DreamerV3 早期并不是所有成就都慢：
- **12M 原版早期不慢于 PPO 的成就**：采树苗（92% 对 92%）、醒来（92% 对 92%）、喝水（47% 对 41%）、打僵尸（6% 对 2%）。
- **12M 原版早期落后的成就**：放工作台（9% 对 25%）、放树苗（78% 对 88%，20k 步时只有 19%）、做木镐和木剑（0% 对 6% 和 3%）。这些成就**都需要消耗资源**，与 1.3 节的诊断一致。
- **采木头的短暂下跌**：原版 12M 在 20k 步采木头的比例只有 11%（PPO 为 48%），40k 步恢复（图 7b）。采木头本身不消耗资源，这个下跌和放工作台的回避同时出现，可能是 actor 整体压低了与木头相关的行为，我们没有单独诊断。RG-SI 在 20k 步为 37%。
- **RG-SI 让这些落后的成就回到 PPO 的水平**：放工作台 27%，放树苗 92%，做木镐和木剑 3% 和 4%。
- **1M 原版早期落后的范围更大**：采树苗 67%、放树苗 36%、喝水 23%，都明显低于 PPO；RG-SI 让采树苗、放树苗回到 87%、83%，喝水变化不大（23% → 26%）。

**读图注意。**
- Crafter score 在单个 seed 上波动很大（RG-SI 12M 训练结束时三个 seed 的 held-out Crafter score 为 4.6、6.6、4.7），只有 3 个 seed 时应看曲线平均和每个 seed 的数值，不宜只看合并后的点。
- 250k 步内，采石头及以后的成就几乎都没有出现（各方法都在 7% 以下），所以综合评估实际衡量的是技术树前段和生存类成就。
- PPO-LSTM 和 DQN (3-step) 在另一台机器上运行，只作参照。

### 4.7 DreamerV3 能否"用更少的步数学会"：取决于 world model 能否预测目标奖励（图 9）

**问题。** 本项目的 proposal 和 presentation 都提出，model-based 的 DreamerV3 应该能用更少的真实交互步数学会任务。主项目的结果对这个说法时而支持、时而不支持。这里用同一个口径把它说清楚。

**口径。** 对每个 seed，计算 held-out 地图上放工作台的成功率**连续两个 checkpoint 达到 20%**（开始学会）和**达到 50%**（基本学会）的最早步数。这里只比较真实环境的交互步数，不比较计算时间。Sparse 奖励下的结果来自主项目 E5，只取前 250k 步。

![图 9](../../figures/extension/final/fig9_steps_to_learn.png)

*图 9：每个 seed 学会放工作台所需的步数（held-out 地图）。(a) 达到 20%，(b) 达到 50%，都按"连续两个 checkpoint 达到"计算。横线上方为 Standard 奖励，下方为 Sparse 奖励（只奖励放工作台，放成功即结束）。每个标记是一个 seed，竖线为 3 个 seed 的中位数，空心三角表示 250k 步内没有达到。*

| 奖励 | 方法 | 达到 20% 的步数（各 seed） | 达到 50% 的步数（各 seed） |
|---|---|---|---|
| Sparse | PPO | 60k / 30k / 40k | 90k / 70k / 90k |
| Sparse | PPO-LSTM | 40k / 30k / 50k | 120k / 110k / 180k |
| Sparse | DQN (3-step) | 70k / 50k / 70k | 100k / 90k / 90k |
| Sparse | **DreamerV3-12M** | **30k / 20k / 30k** | **60k / 50k / 40k** |
| Standard | PPO | 60k / 60k / 30k | 180k / 250k 内未达到 / 240k |
| Standard | PPO-LSTM | 30k / 40k / 60k | 都未达到 |
| Standard | DQN (3-step) | 180k / 250k 内未达到 / 180k | 250k 内未达到 / 250k 内未达到 / 210k |
| Standard | DreamerV3-12M（原版） | 70k / 80k / 130k | 220k / 200k / 210k |
| Standard | DreamerV3-12M + SI | 60k / 60k / 30k | 220k / 250k 内未达到 / 180k |
| Standard | **DreamerV3-12M + RG-SI** | **40k / 60k / 40k** | **160k / 190k / 190k** |

*数据来自 [steps_to_threshold.md](../../results/analysis/extension/steps_to_threshold.md)。DreamerV3-1M 的结果见第 5 节：原版 250k 步内没有达到 20%，加 RG-SI 后为 140k / 110k / 180k，都慢于 PPO。*

**四个观察：**

1. **Sparse 下，DreamerV3-12M 用的步数最少。** 达到 50% 的中位数为 50k 步，最快的 model-free 方法（PPO、DQN）为 90k 步，约少一半。这时只有放工作台一种奖励，reward head 很快就能学会它。
2. **Standard 下，原版 DreamerV3-12M 起步慢，后程快。** 达到 20% 要 70k–130k 步，晚于 PPO（30k–60k）和 PPO-LSTM（30k–60k）；但从 20% 到 50% 只用了 80k–150k 步，3 个 seed 都在 220k 步前达到 50%，PPO 只有 2 个 seed 在 250k 步内达到，PPO-LSTM 一个都没有。
3. **加 RG-SI 后，起步与 PPO 相当，达到 50% 的步数在 Standard 的所有方法中最少**（160k–190k）。
4. **其他成就也符合同一规律。** 在 Standard 下，原版 DreamerV3-12M 对不消耗资源的成就本来就比 PPO 学得快：喝水的比例在 60k 步达到 50%，PPO 要到 160k 步（全部 100 张地图合并的曲线）；训练结束时喝水 76% 对 56%，打僵尸 30% 对 4%。慢的只是需要消耗资源的成就（4.6 节）。

**解释（自洽的说法）。**
- DreamerV3 用更少步数学会的来源，是**反复利用每一步真实经验**：每个真实步在 world model 的训练中被重放很多次（train ratio 128），actor 再从这些状态出发在想象中练习。
- 这种反复利用会放大 world model 给出的信号，无论信号对不对：
  - 当 world model 已经能预测目标行为的奖励时（Sparse 下的工作台、Standard 下的喝水），放大的是正确信号，所以学得比 model-free 方法快；
  - 当目标奖励很少出现、而代价容易预测时（Standard 下约 100k 步之前的工作台），放大的是"只有代价、没有回报"的错误信号，于是出现回避，反而比 model-free 方法慢。
- RG-SI 在这段时间里给 actor 提供一条直接来自真实成功经验的训练信号，让第二种情况不再拖慢学习，DreamerV3 用更少步数学会的优势就回来了。
- 因此，报告中可以这样表述：**DreamerV3 能用更少的步数学会的前提，是它的 world model 已经能预测目标行为的奖励。Standard 奖励下，少见的工作台奖励在前约 100k 步打破了这个前提；RG-SI 不需要等 world model 学会，从而恢复了这个优势。**

**需要说明的限制。**
- **步数少不等于计算时间少。** 主项目 T40（P5，setup B）中，DreamerV3-12M 训练 500k 步所用的时间里，PPO 可以训练约 1118 万步，训练结束时在未见过的地图上，放工作台的成功率为 94.7% 对 75.3%。RG-SI 还要再增加约 15% 的训练时间。所以本节的结论只适用于"真实交互昂贵、计算相对便宜"的场景。
- **Sparse 同时改变了奖励和结束条件**（放成功即结束），不是只改奖励的对照；但两种改变都不涉及 world model 的结构，不影响"world model 能否预测目标奖励"这一解释。
- **1M 不成立。** 即使加了 RG-SI，DreamerV3-1M 达到 20% 也要 110k–180k 步，慢于 PPO。小模型的问题不只是奖励信号（4.1 节）。
- **证据规模有限。** 每种方法 3 个 seed，checkpoint 间隔 10k 步，步数的分辨率较粗；只有一个环境和一个目标成就。

---

## 5. 核心指标汇总

所有数字都在 held-out 地图上计算，方括号为 95% Wilson 区间。"早期"合并 20k–100k 步的 checkpoint，"训练结束"合并 240k 和 250k 步。PPO-LSTM 和 DQN (3-step) 在另一台机器（setup A）上运行，只作参照。

| 方法 | seed 数 | 连续两个 checkpoint 达到 20% 的最早步数（各 seed） | 达到 50% 的最早步数（各 seed） | 早期成功率（20k–100k） | 20k–60k、已采到木头的局中放工作台的比例 | 训练结束成功率（240k–250k） | Crafter score 早期 → 训练结束 |
|---|---|---|---|---|---|---|---|
| PPO（背景参照） | 3 | 60k / 60k / 30k | 180k / 未达到 / 240k | 24.8% [23–27] | 42% | 54.7% [49–60] | 3.2 → 4.9 |
| PPO-LSTM | 3 | 30k / 40k / 60k | 都未达到 | 21.0% [19–23] | 37% | 40.3% [35–46] | 2.9 → 4.1 |
| DQN (3-step) | 3 | 180k / 未达到 / 180k | 未达到 / 未达到 / 210k | 0.7% [0–1] | 3% | 39.0% [34–45] | 1.9 → 3.8 |
| **DreamerV3-12M（原版）** | 3 | 70k / 80k / 130k | 220k / 200k / 210k | 9.3% [8–11] | **1%** | 58.0% [52–63] | 2.7 → 3.6 |
| DreamerV3-12M + SI | 3 | 60k / 60k / 30k | 220k / 未达到 / 180k | 23.9% [22–26] | 41% | 49.3% [44–55] | 3.5 → 5.2 |
| **DreamerV3-12M + RG-SI** | 3 | **40k / 60k / 40k** | **160k / 190k / 190k** | **24.0% [22–26]** | **37%** | **64.0% [58–69]** | 3.4 → **5.7** |
| **DreamerV3-1M（原版）** | 3 | 都未达到 | 都未达到 | 2.6% [2–4] | 15% | 1.7% [1–4] | 2.0 → 2.4 |
| DreamerV3-1M + SI | 3 | 200k / 110k / 100k | 都未达到 | 9.5% [8–11] | 24% | 24.7% [20–30] | 2.4 → 3.4 |
| **DreamerV3-1M + RG-SI** | 3 | **140k / 110k / 180k** | 都未达到 | **12.7% [11–15]** | **33%** | **28.7% [24–34]** | 2.5 → **3.7** |

*"未达到"指 250k 步内没有连续两个 checkpoint 达到该比例。这里的 Crafter score 用 held-out 地图，与 4.6 节用全部 100 张地图的数字略有不同。逐 seed 数值见 [per_seed_table.md](../../results/analysis/extension/per_seed_table.md)，全成就综合指标见 [composite_table.md](../../results/analysis/extension/composite_table.md)。*

读表要点：
- **DreamerV3-12M 原版 → + RG-SI**：早期成功率 9.3% → 24.0%，已采到木头后放工作台的比例 1% → 37%；训练结束时 58.0% → 64.0%（区间重叠，不变差）；达到 50% 提前 20k–60k 步；Crafter score 3.6 → 5.7。
- **+ RG-SI 与 PPO**：早期 24.0% 对 24.8%，已采到木头后放工作台的比例 37% 对 42%。在这个任务上，DreamerV3 早期相对 PPO 的劣势消失了；训练结束时成功率和 Crafter score 都高于 PPO。
- **DreamerV3-1M 原版 → + RG-SI**：训练结束时 1.7% → 28.7%，3 个 seed 都学会了，但仍低于 PPO。
- **SI 与 RG-SI**：早期一样有效；12M 训练结束时 49.3% 对 64.0%（逐 seed 47% / 38% / 63% 对 64% / 65% / 63%），门控让后期更稳定；1M 早期 RG-SI 略好。

---

## 6. 研究发现与结论

1. **找到了 DreamerV3 早期落后的一个具体原因。**
   - 在多种奖励并存、目标奖励很少出现的设置下，reward head 学会这个奖励的时间（约 100k 步）晚于真实经验中出现它的时间。
   - 由于 DreamerV3 的 actor 只在想象中学习，想象里"有代价、无回报"的动作会被回避。实际测到的表现是：已采到木头的局中只有 1% 放了工作台（3 个 seed）；在真实要放工作台的状态上，actor 选择它的概率只有随机水平的 1/70（单次训练 R24）。
   - model-free 的 PPO 没有这个现象。
2. **RG-SI 修正了这个问题。**
   - DreamerV3-12M 的早期成功率从 9.3% 提高到 24.0%，与 PPO 持平；每个 seed 连续两个 checkpoint 达到 20% 的时间都提前了 20k–90k 步。
   - 训练后期没有变差：240k–250k 步为 64.0% 对 58.0%（区间重叠），3 个 seed 都在 63%–65%；达到 50% 的时间也提前了 20k–60k 步。
   - DreamerV3-1M 从 3 个 seed 都学不会，变成 3 个 seed 都学会了。
3. **作用方式是绕过而不是修正想象，并形成一个循环。**
   - RG-SI 不改动 world model，想象中的错误信号仍然存在，但 actor 不再被它主导。
   - 不回避之后，真实游戏中收集到更多成功经验，reward head 反而约提前 20k 步学会了这个奖励（单次训练的结果）。
   - 这回到了最初的动机，即让 world model 更早可靠；只不过实现方式是改变 actor 收集到的数据，而不是直接改 world model 的训练。
4. **自模仿本身负责早期，门控主要影响 12M 的后期。**
   - 权重固定的 SI 在早期与 RG-SI 一样有效（12M 早期成功率 23.9% 对 24.0%）。
   - 12M 训练结束时，SI 为 49.3% [44–55]，RG-SI 为 64.0% [58–69]；逐 seed 为 47% / 38% / 63% 对 64% / 65% / 63%。SI 有 2 个 seed 明显较低，直接原因是采到木头的局变少。由于 SI 的 seed 之间差别很大，这只是中等强度的证据。
   - 1M 上 RG-SI 早期略好于 SI，训练结束时两者区间重叠。
   - 权重 g 确实随 reward head 变准而下降，1M 上下降得更慢；3 个 seed 的 g 几乎重合。
5. **改善不只出现在工作台上。** 同样需要消耗资源的放树苗、做木剑也有改善；不消耗资源的喝水在 12M 上没有变化，在 1M 上略高。
6. **综合表现提高，12M 超过 PPO。** 全部 22 个成就的 Crafter score，12M 训练结束时从 3.67 提高到 6.22（PPO 4.99），0–250k 步的曲线平均从 2.92 提高到 4.11（PPO 3.60），每个 seed 都高于原版和 PPO 的每个 seed。原版的技术树停在工作台（做木镐、木剑为 0%），RG-SI 让它们达到约 20%。门控对综合分影响不大。
7. **"用更少的步数学会"有明确的前提。** DreamerV3 能否比 model-free 方法用更少步数学会，取决于 world model 能否预测目标行为的奖励：Sparse 下它达到 50% 所需的步数约为 PPO 的一半；Standard 下原版起步慢于 PPO，加 RG-SI 后起步相当、达到 50% 最早。这一说法只针对真实交互步数，不针对计算时间，也不适用于 1M。

**对照猜想：**
- **H1：支持。** 12M 和 1M 各 3 个 seed 的行为结果，加上单次训练的机制测量。
- **H2：在 12M 上部分支持。** SI 后期较低（3 个 seed 中 2 个），RG-SI 后期不降且 3 个 seed 一致；但 SI 有 1 个 seed 与 RG-SI 相同，seed 之间差别大，而且 SI 后期较低的直接原因（采到木头的局变少）与"被拉向过去的行为"之间的联系没有直接测量。1M 上门控的作用较小。
- **H3：部分支持。**
  - 1M 的权重 g 长期保持较高，RG-SI 让 1M 学会了任务，说明"reward head 不准导致想象信号不可用"是 1M 失败的一个原因。
  - 但 1M 采到木头的比例仍低于 12M，成功率达不到 12M 的水平，说明还有表征或感知能力的问题，RG-SI 不能弥补。

---

## 7. 潜在应用与研究局限

### 7.1 可能适合的任务类型（推测，未经实验验证）

RG-SI 最可能有用的条件是同时满足：
1. 真实交互代价高，需要 model-based 方法的样本效率；
2. 关键奖励很少出现，常见的小奖励很多；
3. 动作的代价（消耗资源、时间、风险）容易被 world model 预测，回报难预测；
4. 训练早期偶尔会出现真实的成功。

例如：
- **机器人操作与装配**：成功很少、真机交互代价高，偶然的一次成功应立即被利用，而不是等 world model 学会成功信号。
- **把已训练好的 world model 用到奖励不同的新任务**：动力学和代价已经学好，新任务的奖励需要从头学，正好是"代价已知、回报未知"的情形。
- **需要先投入资源才有回报的多步决策**：例如制作类游戏、库存与生产调度、预算投放。投入的代价立刻可见，回报延迟且少见。
- **只能部署小 world model 的场景**：reward head 可能长期不准，此时权重 g 会长期保持较高（DreamerV3-1M 的结果）。

可能不适合的情况：
- 奖励频繁、容易预测：g 会很快下降，几乎不起作用；
- 成功从未出现过：没有可模仿的经验，需要专门的探索方法；
- 随机性很强：偶然的好运可能被当成好动作来模仿。

### 7.2 研究局限与尚未完成的内容

- **只在一个环境、一个目标上验证**（Crafter，place_table）。"对其他动作也有效"的证据只来自同一环境中的放树苗和做木剑，跨环境的通用性没有验证。
- **seed 数有限。** 每种方法 3 个 seed。SI 在 12M 上 seed 之间差别很大（训练结束 38%–63%），门控的结论需要更多 seed 才能确定；Wilson 区间没有考虑 seed 之间的差别。
- **训练只到 250k 步。** 主项目的原版训练到 500k 步；RG-SI 在 250k 步之后是否仍保持优势、原版是否会追上，没有验证。技术树中采石头以后的成就在 250k 步内几乎都没有出现。
- **12M + RG-SI 的 seed 1、2 是续跑的**（第 3 节）。0–150k 步的评估结果续跑前后逐局相同，续跑与一次不间断训练的差别只在恢复点附近。
- **机制测量较简化。**
  - 每种方法只有一次训练（原版用 R24，RG-SI 用 seed 0），每个 checkpoint 只用 64 个状态。
  - actor 探针只往前想象一步，每个动作采样一次。更严格的做法是用完整的 15 步想象和 λ-return，并对多个 seed 重复。
- **权重 g 对少见奖励不敏感**（4.5 节）；按奖励种类分别计算的版本还没有尝试。
- **没有调参。**
  - λ_SI = 1 和事件阈值 0.5 是固定的；
  - 阈值依赖 Crafter 的奖励尺度（成就 +1、生命值 ±0.1），换环境需要改成相对阈值。
- **"用更少的步数学会"只比较了交互步数。** 计算时间上 DreamerV3 明显更慢（4.7 节），没有做 RG-SI 与 PPO 的等时间比较。
- **没有和其他修正方式比较。** 例如加大 reward head 对少见奖励的训练权重，或用 Curious Replay 等优先回放让 reward head 更快学会少见奖励。这些方法改的是 world model，RG-SI 改的是 actor，两者可能互补，但没有实验验证。
- **基线来自主项目。** 原版 DreamerV3 与新实验在同一台机器、同一配置上运行，但不是同一批次；PPO-LSTM 和 DQN (3-step) 在另一台机器上运行，只作参照。

---

## 8. 最终报告配图索引

图片链接均为相对路径。"主图"建议放进正文，"补充"建议放进附录或作为备选。

| 图 | 展示的内容 | 适合放在报告的部分 | 主图 / 补充 | 读图注意 |
|---|---|---|---|---|
| [figB0_standard_recap.png](../../figures/extension/brief/figB0_standard_recap.png) | 主项目 Standard 实验的全部 5 种算法：成功率曲线、早期与训练结束对比、已采到木头的局中放工作台的比例 | Motivation | 主图 | 500k 步，3 个 seed 合并；全实线；PPO-LSTM 和 DQN 在另一台机器上运行 |
| [fig0_recap_base_study.png](../../figures/extension/final/fig0_recap_base_study.png) | 主项目 Standard 与 Sparse 两种奖励的对比 | Motivation 或 Appendix | 补充 | 全实线；12M 的 250k 步之后来自续跑 R14；1M 没有 Sparse 实验 |
| [fig1_problem.png](../../figures/extension/final/fig1_problem.png) | 前 250k 步：成功率、已采到木头的局中放工作台的比例、Sparse 对照 | Motivation | 补充（与 figB0 部分重叠） | DreamerV3 都是原版，画虚线；点线为未训练策略 |
| [fig2a_dreamerv3_original.png](../../figures/extension/final/fig2a_dreamerv3_original.png) | 原版 DreamerV3 的训练流程 | Method | 补充 | 与 fig2b 布局相同，可并排对比 |
| [fig2b_dreamerv3_rgsi.png](../../figures/extension/final/fig2b_dreamerv3_rgsi.png) | 加入 RG-SI 后的结构与数据路径 | Method | 主图 | 橙色为新增；粗橙线是唯一的新梯度，只进 actor |
| [figB1_main_results.png](../../figures/extension/brief/figB1_main_results.png) | 12M 早期、1M 训练结束时的成功率，含每个 seed 的数值 | Results | 主图 | 每种方法 3 个 seed；(b)(d) 的柱子是 3 个 seed 合并，点为单个 seed |
| [fig4_main_results.png](../../figures/extension/final/fig4_main_results.png) | 12M 和 1M 的成功率、已采到木头的局中放工作台的比例、Crafter score | Results 或 Appendix | 补充 | 每种方法 3 个 seed 合并 |
| [figB2_mechanism_loop.png](../../figures/extension/brief/figB2_mechanism_loop.png) | 行为 → actor 选择概率 → 回放中的成功次数 → reward head 预测 | Results（机制分析） | 主图 | (a) 为 3 个 seed；(b)–(d) 每种方法只有 1 次训练（原版 R24，RG-SI seed 0） |
| [fig3_mechanism.png](../../figures/extension/final/fig3_mechanism.png) | 机制诊断，含想象中放工作台优势的面板 (d) | Results 或 Appendix | 补充 | 每种方法 1 次训练；探针只想象一步；(c)(d) 含 150k、250k 步的点 |
| [fig5_gate_ablation.png](../../figures/extension/final/fig5_gate_ablation.png) | SI（权重固定）与 RG-SI 的对比，以及权重 g 的变化 | Ablation | 主图 | 每种方法 3 个 seed；SI 的 seed 之间差别大，逐 seed 数值见 per_seed_table |
| [fig6_other_achievements.png](../../figures/extension/final/fig6_other_achievements.png) | 放树苗、做木剑、喝水（对照） | Results（补充）或 Limitations | 补充 | 喝水对照在 1M 上不干净 |
| [fig7_all_achievements.png](../../figures/extension/final/fig7_all_achievements.png) | 全成就综合评估：Crafter score、采木头、放工作台 | Results（综合表现） | 主图 | 全部 100 张评估地图；虚线原版、点划线 SI、实线 RG-SI |
| [fig8_achievement_breakdown.png](../../figures/extension/final/fig8_achievement_breakdown.png) | 各成就在早期和训练结束时的比例 | Results 或 Appendix | 补充 | 全部 100 张评估地图；只画至少一种方法达到 2% 的成就 |
| [fig9_steps_to_learn.png](../../figures/extension/final/fig9_steps_to_learn.png) | 每个 seed 达到 20% 和 50% 所需的步数，Standard 与 Sparse 对比 | Discussion（"用更少的步数学会"） | 主图 | 只比较交互步数，不比较计算时间；Sparse 同时改变奖励和结束条件 |

## 9. 补充结果

| 文件 | 内容 |
|---|---|
| [summary_table.md](../../results/analysis/extension/summary_table.md) | 全部方法的汇总表（英文），每种方法 3 个 seed |
| [composite_table.md](../../results/analysis/extension/composite_table.md) / [composite_table.csv](../../results/analysis/extension/composite_table.csv) | 全成就综合指标：Crafter score 曲线平均、早期与训练结束的 Crafter score、每局成就数，以及木头技术链上的里程碑（4.6 节） |
| [achievement_rates.csv](../../results/analysis/extension/achievement_rates.csv) | 每种方法在早期和训练结束时 22 个成就各自的比例（图 8） |
| [steps_to_threshold.md](../../results/analysis/extension/steps_to_threshold.md) / [steps_to_threshold.csv](../../results/analysis/extension/steps_to_threshold.csv) | 每个 seed 达到 20% 和 50% 所需的步数，含 Sparse 奖励（4.7 节、图 9） |
| [per_seed_table.md](../../results/analysis/extension/per_seed_table.md) / [per_seed_table.csv](../../results/analysis/extension/per_seed_table.csv) | 逐 seed 的成功率、已采到木头后放工作台的比例、连续两个 checkpoint 达到 20% 的步数和 Crafter score，括号中给出局数 |
| [ext_curves_table.md](../../results/analysis/extension/ext_curves_table.md) | 主要步数（20k、40k、……、250k）上的成功率、采木头比例等曲线数值。该表沿用实验记录中的旧名称：V1 = SI，V2 = RG-SI |
| [diag_actor_probe.csv](../../results/analysis/extension/diag_actor_probe.csv) | actor 探针（图 3c–d、figB2b）：每个 checkpoint 上选择放工作台的概率、想象优势低于平均的状态比例 |
| [diag_reward_head_place_table.csv](../../results/analysis/extension/diag_reward_head_place_table.csv) | reward head 在 48 次真实放工作台事件上的误差、预测值、预测值超过 0.5 的比例，以及各自回放缓冲区中的事件数（图 3a–b、figB2c–d） |
| [diag_gate_internals.csv](../../results/analysis/extension/diag_gate_internals.csv) | SI 和 RG-SI 各次训练的权重 g、优势为正的步数比例、自模仿损失和 actor 损失（图 5c） |

---

## 附录：复现与文件

| 内容 | 位置 |
|---|---|
| DreamerV3 补丁（自模仿和权重 g） | `third_party/patches/dreamerv3-sil-actor-branch-agent.patch`、`...-configs.patch`；说明：`third_party/PATCHES.md` 第 2 条 |
| 实验配置 | `configs/ext_sil_v{1,2}_size{12m,1m}_250k.yaml`、`configs/ext_sil_v2_size12m_150k.yaml`（v1 = SI，v2 = RG-SI） |
| 运行队列（显存和内存保护、中断后自动续跑、把已完成的 150k 训练续跑到 250k） | `scripts/run_ext_queue.py` |
| 新实验结果 | `results/ext_sil_standard_250k/` |
| 诊断工具与数据 | `scripts/ext_reward_head_check.py`（reward head 检查，数据在 `results/analysis/step0_reward_head/`）、`scripts/ext_imagined_advantage_probe.py`（actor 与想象优势探针） |
| 图表与汇总表 | `plots/ext_final_figures.py`（结果图、汇总表、逐 seed 表、诊断数据 CSV）、`plots/ext_architecture.py`（架构图）、`plots/ext_brief_figures.py`（brief 用图）→ `figures/extension/final/`、`figures/extension/brief/`、`results/analysis/extension/` |

- 运行一个配置：`venv_dreamer/bin/python scripts/run_dreamer_experiment.py --config configs/ext_sil_v2_size12m_250k.yaml --seed 0`
- 把 150k 的训练续跑到 250k：在队列计划中写 `["configs/ext_sil_v2_size12m_250k.yaml", 1, {"extend_from": "configs/ext_sil_v2_size12m_150k.yaml"}]`，再运行 `venv_dreamer/bin/python scripts/run_ext_queue.py --plan <plan.json>`；续跑前后的元数据保存在结果目录的 `meta_part1.json`、`execution_part1.json` 和 `execution.json` 的 `extension` 字段中
- 重新生成图表：`venv_baseline/bin/python plots/ext_final_figures.py`、`venv_baseline/bin/python plots/ext_architecture.py`、`venv_baseline/bin/python plots/ext_brief_figures.py`

## 参考文献

- Hafner et al. *Mastering Diverse Domains through World Models* (DreamerV3). https://arxiv.org/abs/2301.04104
- Hafner. *Benchmarking the Spectrum of Agent Capabilities* (Crafter), ICLR 2022. https://arxiv.org/abs/2109.06780
- Oh, Guo, Singh, Lee. *Self-Imitation Learning.* ICML 2018. https://arxiv.org/abs/1806.05635
- Buckman, Hafner, Tucker, Brevdo, Lee. *Sample-Efficient Reinforcement Learning with Stochastic Ensemble Value Expansion.* NeurIPS 2018. https://arxiv.org/abs/1807.01675
- Janner, Fu, Zhang, Levine. *When to Trust Your Model: Model-Based Policy Optimization.* NeurIPS 2019. https://arxiv.org/abs/1906.08253
- Ma et al. *Contrastive Variational Reinforcement Learning for Complex Observations* (CVRL). CoRL 2020. https://arxiv.org/abs/2008.02430
