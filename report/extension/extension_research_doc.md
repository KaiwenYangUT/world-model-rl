# 可靠度门控自模仿（Reliability-Gated Self-Imitation，RG-SI）：让 DreamerV3 在 world model 尚不可靠时也能利用真实成功经验

> **扩展研究详细文稿（2026-12-16）。** 本文按"问题 → 设计 → 实验 → 结论"组织，作为正式报告的资料基础。
> - 两分钟速览版：[extension_research_doc_brief.md](extension_research_doc_brief.md)。
> - 英文对照版：[extension_research_doc_en.md](extension_research_doc_en.md)。
> - 图由 `plots/ext_final_figures.py`、`plots/ext_architecture.py`、`plots/ext_brief_figures.py` 生成；所有数字以 [summary_table.md](../../results/analysis/extension/summary_table.md) 和结果数据为准。
>
> **图的约定。**
> - 同一个算法的不同版本用同一种颜色：DreamerV3-12M 深蓝，DreamerV3-1M 浅蓝。
> - DreamerV3 原版画虚线，加 RG-SI 画实线，只有自模仿、权重固定为 1 的 SI 画点划线。
> - model-free 方法都画实线：PPO 深灰，PPO-LSTM 绿，DQN (3-step) 琥珀色。
> - 例外：图 0（基础实验回顾）只比较各算法，所有线都画实线。

**摘要。**
- **问题。** 主项目发现，在 Crafter 的 Standard 奖励下，DreamerV3 训练结束时与 PPO 相当，但训练早期明显慢于 PPO。
- **原因。** 我们发现，训练早期的 DreamerV3 即使已经采到木头，也很少去放工作台。在已采到木头的局中，放了工作台的只有 1%，低于未训练随机策略的约 16%。原因在于 DreamerV3 的 actor 只在 world model 生成的模拟轨迹上学习：world model 预测奖励的部分（reward head）要到约 100k 步才学会"放工作台得 +1"，在此之前，模拟中的放工作台只有代价（消耗木头），没有回报。
- **方法。** 我们提出**可靠度门控自模仿（Reliability-Gated Self-Imitation，RG-SI）**，由两部分组成：
  - **自模仿（Self-Imitation）**：给 actor 增加一项训练信号，直接模仿自己在真实游戏中做过、而且结果好于预期的动作；
  - **可靠度门控（Reliability-Gated）**：这项信号的权重由 reward head 在真实奖励上的预测误差决定，预测越不准，权重越大。
- **结果。**
  - DreamerV3-12M：20k–100k 步的放工作台成功率从 9.3% 提高到 24.0%（3 个 seed），与 PPO 的 24.8% 持平。训练后期只有 seed 0 跑满 250k 步，在这个 seed 上没有变差（63% 对 64%）。
  - DreamerV3-1M：原本学不会这个任务，加 RG-SI 后 3 个 seed 都学会了；240k–250k 步的成功率从 1.7% 提高到 28.7%。
  - 放树苗、做木剑这两个同样需要消耗资源的成就也有类似改善。
- **证据边界。** 门控本身是否有益只有单种子证据，而且置信区间有重叠，只能说"可能有益"。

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
2. 训练早期正是真实交互最贵、最需要样本效率的阶段，而样本效率正是 model-based 方法的卖点；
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
- **为什么要调节权重？** world model 可靠之后，想象能比有限的历史经验提供更好的训练信号；如果一直以满权重模仿过去，策略可能被拉向过去的行为（4.3 节的结果与此一致，但只有单种子证据）。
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
3. 在两个模型规模上验证，并用权重固定的 SI 作对照，初步区分自模仿本身和权重调节各自的作用（后者只有单种子证据）。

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
| **DreamerV3-12M + RG-SI** | **本研究方法** | 图 3–6 | seed 0 到 250k，seed 1、2 到 150k | 新训练 |
| DreamerV3-12M + SI | 检验门控：只有自模仿，权重固定为 1 | 图 5 | 1（seed 0）/ 250k | 新训练 |
| DreamerV3-1M | 小模型主对照（检验 H3） | 图 4–6 | 3 / 250k | 主项目 R15 |
| **DreamerV3-1M + RG-SI** | 小模型上的本研究方法 | 图 4–6 | 3 / 250k | 新训练 |
| DreamerV3-1M + SI | 小模型上检验门控 | 图 5 | 1（seed 0）/ 250k | 新训练 |
| PPO | 背景参照：只用来比较早期学习速度 | 图 0、1、4、6 | 3 / 250k（图 0 为 500k） | 主项目 R16 |
| PPO-LSTM、DQN (3-step) | 基础实验回顾，说明早期回避是 DreamerV3 特有的 | 仅图 0、1 | 3 / 500k | 主项目 R17、R18 |

**对照组选择的理由。**
- 研究问题是"DreamerV3 早期为什么落后、能否修正"，所以主对照是同一台机器、同一配置的原版 DreamerV3。
- PPO 是早期学得最快的 model-free 方法，作为"早期速度能达到多少"的背景参照，不是要和 RG-SI 比谁更好。
- PPO-LSTM 和 DQN (3-step) 早期都不比 PPO 快，而且跑在另一台机器上，只在回顾和问题展示（图 0、1）中出现，用来说明回避是 DreamerV3 特有的。
- DreamerV3-1M 必须纳入，因为 H3 需要它作为对照。

**变量控制。**
- 新实验只改 `agent.loss_scales.sil = 1.0` 和 `agent.sil_gate`，其余全部与主对照一致：size 配置、batch 16 × 64、train ratio 128、replay 100k、fp32、JAX 0.6.2、同一台机器（setup C）、同一组评估地图。
- λ_SI = 1 和事件阈值 0.5 在看到结果前就已固定，没有调参。
- 全部从头训练，没有从已有 checkpoint 继续训练。

**训练步数。**
- 早期现象出现在 20k–100k 步；SI 和 RG-SI 的差别要等 g 下降后（约 100k 步以后）才能看出。所以 12M 的 seed 0 和全部 1M 都训练到 250k 步，与 R13 的训练终点一致。
- 由于只有一块 GPU，12M + RG-SI 的 seed 1、2 只训练到 150k 步。这已覆盖早期窗口，用于检验早期效果能否重复；但 150k 步之后的 12M + RG-SI 曲线只有 seed 0。

**主要指标：**
- **早期**：
  - 20k–100k 步合并的放工作台成功率；
  - 成功率**连续两个 checkpoint 达到 20%** 的最早步数（每个 seed 单独算）；
  - 20k–60k 步、已采到木头的局中放了工作台的比例（直接衡量回避）。
- **后期**：240k 和 250k 步合并的成功率，沿用主项目对 final 的定义。
- **整体**：Crafter score（Crafter 原论文定义：22 个成就成功率的几何平均，对少见成就更敏感）。
- **机制**：权重 g、reward head 对工作台事件的预测、actor 在要放工作台的状态上的选择概率。

---

## 4. 实验结果与分析

### 4.1 主要结果：早期落后被消除，12M 后期在 seed 0 上没有变差（图 4）

![图 4](../../figures/extension/final/fig4_main_results.png)

*图 4：引入 RG-SI 前后的对比。上排 DreamerV3-12M，下排 DreamerV3-1M；从左到右依次为放工作台成功率、已采到木头的局中放了工作台的比例、Crafter score。虚线为原版，同色实线为加 RG-SI，灰色实线为 PPO（背景参照）。每条线把该步数上已有的 seed 合并；上排的竖向点线表示 150k 步之后 12M + RG-SI 只有 seed 0。逐 seed 的数值见 [figB1_main_results.png](../../figures/extension/brief/figB1_main_results.png) 和 [per_seed_table.md](../../results/analysis/extension/per_seed_table.md)。*

**DreamerV3-12M（上排）：RG-SI 消除了原版在 20k–60k 步几乎不放工作台的阶段。**

- **每个 seed 都更早达到 20%。** 连续两个 checkpoint 达到 20% 的最早步数，从 70k / 80k / 130k 提前到 40k / 60k / 40k（按 seed 0 / 1 / 2 排列，提前 20k–90k 步）。
  - 原版的 seed 2 到 120k 步仍只有 0–8%；加 RG-SI 的 seed 2 在 40k 步就达到 32%。
- **早期成功率与 PPO 持平。**
  - 20k–100k 步合并成功率：RG-SI 为 **24.0%** [22–26]，PPO 为 24.8% [23–27]，两者区间重叠；原版只有 9.3% [8–11]，区间与两者都不重叠。
  - 逐 seed 看，RG-SI 为 24.7% / 20.9% / 26.4%，原版为 12.9% / 14.9% / 0.2%，RG-SI 的每个 seed 都高于原版的每个 seed。
- **回避消失。** 20k–60k 步、已采到木头的局中放了工作台的比例：RG-SI 为 **37%**，原版为 1%，PPO 为 42%。
- **后期在 seed 0 上没有变差。** 只有 seed 0 跑满 250k 步，所以后期只比较同一个 seed：240k–250k 步，原版 seed 0 为 63% [53–72]，RG-SI seed 0 为 64% [54–73]。原版 3 个 seed 合并为 58.0% [52–63]，不宜直接与单个 seed 比较。
- **Crafter score。** 除第 0 步外，RG-SI 在每个 checkpoint 都不低于原版。150k 步之后 RG-SI 只有 seed 0。
- **优势集中在早期。** 原版在约 80k 步"突然学会"之后，两者的成功率大体相当。RG-SI 解决的正是原版早期那段几乎不放工作台的阶段。

**DreamerV3-1M（下排）：RG-SI 让原本学不会的小模型学会了。**

- **3 个 seed 都学会了。** 原版 3 个 seed 在 250k 步内都没有连续两个 checkpoint 达到 20%；RG-SI 的 3 个 seed 分别在 140k / 110k / 180k 步达到。
- **训练结束时的成功率。** 240k–250k 步：**1.7% → 28.7%**（95% 区间 [1–4] 对 [24–34]，不重叠）。逐 seed 为 0% / 1% / 4% 对 29% / 33% / 24%。
- **回避减轻。** 20k–60k 步、已采到木头的局中放了工作台的比例：15% → 33%。
- **Crafter score。** 除第 0 步外，每个 checkpoint 都更高；250k 步时为 3.6 对 2.4。
- **仍明显低于 12M。** 1M + RG-SI 仍低于 12M（28.7% 对 12M 原版的 58%–63%）。一个原因是前置条件：在 240k–250k 步：
  - 1M + RG-SI 有 53% 的局采到木头，12M + RG-SI（seed 0）为 86%；
  - 在采到木头的局中，两者放工作台的比例分别为 54% 和 74%。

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

*图 5：门控对照，每条曲线都只有 seed 0（SI 每个模型规模只训练了 1 个 seed，原版和 RG-SI 也取 seed 0 做同 seed 比较）。(a) 12M 和 (b) 1M 的放工作台成功率：虚线为原版，点划线为 SI（权重固定为 1），实线为 RG-SI；(c) 训练中的权重 g，SI 恒为 1。*

- **早期两者都有效。** SI 和 RG-SI 都消除了回避：12M seed 0 在 20k–60k 步、已采到木头的局中放工作台的比例分别为 32% 和 43%，原版 seed 0 为 3%。这说明主要作用来自自模仿本身。
- **后期 SI 在目标任务上较低，但证据有限。**
  - 12M 在 240k–250k 步：SI 为 **47%** [38–57]，RG-SI 为 **64%** [54–73]，原版 seed 0 为 63% [53–72]。SI 与 RG-SI 的区间**有重叠**，而且只有 1 个 seed，所以只能说"门控**可能有益**"。
  - 一个可能的解释：SI 的 agent 采到木头的比例下降（85% → 71%，与原版 seed 0 比），做木镐的比例上升（16%，原版 seed 0 为 0%）。固定权重的自模仿会持续推动所有"曾经好于预期"的动作，木头被分去做工具。
- **权重 g 按设计变化**（图 5c）。
  - 12M：g 从训练开始时的 0.96 降到 40k 步的 0.43、240k 步的 0.21。
  - 1M：reward head 一直较弱，g 下降得慢得多，240k 步时仍为 0.43。这与 H3 的预期一致：模型越不可靠，越依赖真实经验。
- **1M 上 RG-SI 早期好于 SI。** 两者都是 seed 0：
  - 连续两个 checkpoint 达到 20% 的步数：140k 对 200k；
  - 20k–100k 步的成功率：12.9% 对 7.6%；
  - 训练结束时两者接近：29% [21–39] 对 27% [19–36]。

### 4.4 其他成就：放树苗、做木剑也有类似改善（图 6）

![图 6](../../figures/extension/final/fig6_other_achievements.png)

*图 6：其他成就。左两列是需要消耗资源的动作（放树苗消耗一棵树苗；做木剑在工作台旁消耗木头），右列是不消耗资源的对照（喝水）。虚线为原版，实线为加 RG-SI，灰色为 PPO。上排的竖向点线表示 150k 步之后 12M + RG-SI 只有 seed 0。*

新损失并不针对工作台：只要真实结果好于预期，任何动作都会被模仿；权重 g 用的也是所有成就奖励。因此我们检查了图 6 中的三个成就：

- **放树苗**与放工作台出现了同一类下跌：原版 12M 在 20k 步跌到 17%；原版 1M 在 40k 步跌到 10%，到约 120k 步才恢复。加 RG-SI 后两者都没有这个下跌（12M 在 20k 步为 88%，1M 在 40k 步为 73%）。
- **做木剑**（工具链更深一步）：原版 12M 一直接近 0；RG-SI 12M 在 150k 步达到 11%（3 个 seed），seed 0 在 240k–250k 步达到 32%；PPO 的合并曲线最高约 9%。
- **喝水**（不消耗资源，作为对照）：
  - 12M：没有一致的方向。150k 步之前（3 个 seed），RG-SI 在 20k–40k 步略高、60k–150k 步略低；240k–250k 步的同 seed 比较（seed 0）为原版 64%、RG-SI 74%。
  - 1M：RG-SI 从约 80k 步起略高（250k 步为 63% 对 54%）。
  - 所以，"只影响需要消耗资源的动作"这一说法在 1M 上不完全成立。
- **Crafter score** 在 12M 和 1M 的早期、后期都更高（图 4 右列）。

这些结果说明改善不只出现在工作台上，但只在放树苗和做木剑两个例子上看到，而且只在 Crafter 一个环境中。

### 4.5 其他发现（包括负面结果）

- **权重 g 对少见奖励不够敏感。**
  - g 是本批所有成就奖励的平均误差，主要由醒来、采树苗这类常见奖励决定。
  - 12M 的 g 在 20k 步就降到 0.59，而这时 reward head 对放工作台的预测只有约 0.05，要到 80k 步之后才变好。也就是说，g 在少见奖励还没学会时就开始减弱自模仿。
  - 按奖励种类分别计算 g 可能更好，本研究没有验证。
- **一些成就有所下降。** 1M 在 20k–100k 步打僵尸的比例从 6.3% 降到 1.5%（240k–250k 步时反而为 2.3% 对 5.0%）；12M 打僵尸在 240k–250k 步为 28%（原版 3 个 seed）对 21%（RG-SI seed 0）。这说明自模仿会改变 agent 在各成就之间的行为分配。
- **SI 的 Crafter score 最高，但目标任务较低。** 240k–250k 步，seed 0 的 Crafter score：SI 5.3，RG-SI 4.6，原版 3.3。SI 在更多少见成就上有非零的成功率，"整体探索更广"和"目标任务做得更好"之间存在取舍，固定权重偏向前者。
- **训练开销约 15%**（2.4 节）。

---

## 5. 核心指标汇总

所有数字都在 held-out 地图上计算，方括号为 95% Wilson 区间。"早期"合并 20k–100k 步的 checkpoint，"训练结束"合并 240k 和 250k 步。PPO-LSTM 和 DQN (3-step) 在另一台机器（setup A）上运行，只作参照。

| 方法 | seed 数 | 连续两个 checkpoint 达到 20% 的最早步数（各 seed） | 早期成功率（20k–100k） | 20k–60k、已采到木头的局中放工作台的比例 | 训练结束成功率（240k–250k） | Crafter score 早期 → 训练结束 |
|---|---|---|---|---|---|---|
| PPO（背景参照） | 3 | 60k / 60k / 30k | 24.8% [23–27] | 42% | 54.7% [49–60] | 3.2 → 4.9 |
| PPO-LSTM | 3 | 30k / 40k / 60k | 21.0% [19–23] | 37% | 40.3% [35–46] | 2.9 → 4.1 |
| DQN (3-step) | 3 | 180k / 250k 内未达到 / 180k | 0.7% [0–1] | 3% | 39.0% [34–45] | 1.9 → 3.8 |
| **DreamerV3-12M（原版）** | 3 | 70k / 80k / 130k | 9.3% [8–11] | **1%** | 仅 seed 0：63.0% [53–72] | 2.7 → 3.3（seed 0） |
| DreamerV3-12M + SI | 1 | 60k | 21.8% [18–26] | 32% | 仅 seed 0：47.0% [38–57] | 3.4 → 5.3 |
| **DreamerV3-12M + RG-SI** | 3 | **40k / 60k / 40k** | **24.0% [22–26]** | **37%** | 仅 seed 0：64.0% [54–73] | 3.4 → 4.6（seed 0） |
| **DreamerV3-1M（原版）** | 3 | 250k 内都未达到 | 2.6% [2–4] | 15% | 1.7% [1–4] | 2.0 → 2.4 |
| DreamerV3-1M + SI | 1 | 200k | 7.6% [5–10] | 23% | 27.0% [19–36] | 2.3 → 3.8 |
| **DreamerV3-1M + RG-SI** | 3 | **140k / 110k / 180k** | **12.7% [11–15]** | **33%** | **28.7% [24–34]** | 2.5 → 3.7 |

*12M 三行的"训练结束"两列只用 seed 0，因为 12M + RG-SI 只有 seed 0 训练到了 250k 步。原版 12M 三个 seed 合并的训练结束成功率为 58.0% [52–63]，Crafter score 为 3.6；[summary_table.md](../../results/analysis/extension/summary_table.md) 中原版 12M 一行用的是这两个 3 seed 的数字。逐 seed 数值见 [per_seed_table.md](../../results/analysis/extension/per_seed_table.md)。*

读表要点：
- **DreamerV3-12M 原版 → + RG-SI**：早期成功率 9.3% → 24.0%，已采到木头后放工作台的比例 1% → 37%；训练结束时 seed 0 为 63% → 64%，没有变差。
- **+ RG-SI 与 PPO**：早期 24.0% 对 24.8%，已采到木头后放工作台的比例 37% 对 42%。在这个任务上，DreamerV3 早期相对 PPO 的劣势消失了。
- **DreamerV3-1M 原版 → + RG-SI**：训练结束时 1.7% → 28.7%，3 个 seed 都学会了。
- **SI 与 RG-SI**：早期都有效；训练结束时 12M 为 47% 对 64%，但只有单种子且区间重叠，只能说门控可能有益。

---

## 6. 研究发现与结论

1. **找到了 DreamerV3 早期落后的一个具体原因。**
   - 在多种奖励并存、目标奖励很少出现的设置下，reward head 学会这个奖励的时间（约 100k 步）晚于真实经验中出现它的时间。
   - 由于 DreamerV3 的 actor 只在想象中学习，想象里"有代价、无回报"的动作会被回避。实际测到的表现是：已采到木头的局中只有 1% 放了工作台（3 个 seed）；在真实要放工作台的状态上，actor 选择它的概率只有随机水平的 1/70（单次训练 R24）。
   - model-free 的 PPO 没有这个现象。
2. **RG-SI 修正了这个问题。**
   - DreamerV3-12M 的早期成功率从 9.3% 提高到 24.0%，与 PPO 持平；每个 seed 连续两个 checkpoint 达到 20% 的时间都提前了 20k–90k 步。
   - 训练后期只有 seed 0 可比较，该 seed 上没有变差（63% 对 64%）。
   - DreamerV3-1M 从 3 个 seed 都学不会，变成 3 个 seed 都学会了。
3. **作用方式是绕过而不是修正想象，并形成一个循环。**
   - RG-SI 不改动 world model，想象中的错误信号仍然存在，但 actor 不再被它主导。
   - 不回避之后，真实游戏中收集到更多成功经验，reward head 反而约提前 20k 步学会了这个奖励（单次训练的结果）。
   - 这回到了最初的动机，即让 world model 更早可靠；只不过实现方式是改变 actor 收集到的数据，而不是直接改 world model 的训练。
4. **门控可能有益，但证据不足。**
   - 权重固定的 SI 同样能消除早期回避。12M 训练结束时 SI 为 47% [38–57]，RG-SI 为 64% [54–73]，区间有重叠，而且每个模型规模只有 1 个 seed。
   - 权重 g 确实随 reward head 变准而下降，1M 上下降得更慢。
5. **改善不只出现在工作台上。** 同样需要消耗资源的放树苗、做木剑也有改善；不消耗资源的喝水在 12M 上没有一致的变化，在 1M 上略高。这两个例子只来自同一个环境。

**对照猜想：**
- **H1：支持。** 12M 和 1M 各 3 个 seed 的行为结果，加上单次训练的机制测量。
- **H2：没有得到确认。** 结果方向与 H2 一致（SI 后期较低、RG-SI 不降），但每个模型规模只有 1 个 seed，且区间重叠。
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
- **seed 数有限。**
  - 12M + RG-SI 只有 seed 0 跑满 250k 步，seed 1、2 到 150k 步，所以"后期没有变差"只有一个 seed 的证据，图 4、图 6 的 12M 曲线在 150k 步前后的 seed 数不同。
  - SI 对照每个模型规模只有 1 个 seed。
- **机制测量较简化。**
  - 每种方法只有一次训练（原版用 R24，RG-SI 用 seed 0），每个 checkpoint 只用 64 个状态。
  - actor 探针只往前想象一步，每个动作采样一次。更严格的做法是用完整的 15 步想象和 λ-return，并对多个 seed 重复。
- **权重 g 对少见奖励不敏感**（4.5 节）；按奖励种类分别计算的版本还没有尝试。
- **没有调参。**
  - λ_SI = 1 和事件阈值 0.5 是固定的；
  - 阈值依赖 Crafter 的奖励尺度（成就 +1、生命值 ±0.1），换环境需要改成相对阈值。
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
| [figB1_main_results.png](../../figures/extension/brief/figB1_main_results.png) | 12M 早期、1M 训练结束时的成功率，含每个 seed 的数值 | Results | 主图 | 12M + RG-SI 在 150k 步之后只有 seed 0；(b)(d) 的柱子是 3 个 seed 合并 |
| [fig4_main_results.png](../../figures/extension/final/fig4_main_results.png) | 12M 和 1M 的成功率、已采到木头的局中放工作台的比例、Crafter score | Results 或 Appendix | 补充 | 线为可用 seed 合并；12M + RG-SI 在 150k 步之后只有 seed 0 |
| [figB2_mechanism_loop.png](../../figures/extension/brief/figB2_mechanism_loop.png) | 行为 → actor 选择概率 → 回放中的成功次数 → reward head 预测 | Results（机制分析） | 主图 | (a) 为 3 个 seed；(b)–(d) 每种方法只有 1 次训练（原版 R24，RG-SI seed 0） |
| [fig3_mechanism.png](../../figures/extension/final/fig3_mechanism.png) | 机制诊断，含想象中放工作台优势的面板 (d) | Results 或 Appendix | 补充 | 每种方法 1 次训练；探针只想象一步；(c)(d) 含 150k、250k 步的点 |
| [fig5_gate_ablation.png](../../figures/extension/final/fig5_gate_ablation.png) | SI（权重固定）与 RG-SI 的对比，以及权重 g 的变化 | Ablation | 主图 | 所有曲线都只有 seed 0；12M 训练结束时区间重叠，只能说门控可能有益 |
| [fig6_other_achievements.png](../../figures/extension/final/fig6_other_achievements.png) | 放树苗、做木剑、喝水（对照） | Results（补充）或 Limitations | 补充 | 喝水对照在 1M 上不干净；12M + RG-SI 在 150k 步之后只有 seed 0 |

## 9. 补充结果

| 文件 | 内容 |
|---|---|
| [summary_table.md](../../results/analysis/extension/summary_table.md) | 全部方法的汇总表（英文）。注意：其中 12M + RG-SI 的训练结束成功率只有 seed 0，原版 12M 为 3 个 seed 合并的 58.0% |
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
| 运行队列（显存和内存保护、中断后自动续跑） | `scripts/run_ext_queue.py` |
| 新实验结果 | `results/ext_sil_standard_250k/` |
| 诊断工具与数据 | `scripts/ext_reward_head_check.py`（reward head 检查，数据在 `results/analysis/step0_reward_head/`）、`scripts/ext_imagined_advantage_probe.py`（actor 与想象优势探针） |
| 图表与汇总表 | `plots/ext_final_figures.py`（结果图、汇总表、逐 seed 表、诊断数据 CSV）、`plots/ext_architecture.py`（架构图）、`plots/ext_brief_figures.py`（brief 用图）→ `figures/extension/final/`、`figures/extension/brief/`、`results/analysis/extension/` |

- 运行一个配置：`venv_dreamer/bin/python scripts/run_dreamer_experiment.py --config configs/ext_sil_v2_size12m_250k.yaml --seed 0`
- 重新生成图表：`venv_baseline/bin/python plots/ext_final_figures.py`、`venv_baseline/bin/python plots/ext_architecture.py`、`venv_baseline/bin/python plots/ext_brief_figures.py`

## 参考文献

- Hafner et al. *Mastering Diverse Domains through World Models* (DreamerV3). https://arxiv.org/abs/2301.04104
- Hafner. *Benchmarking the Spectrum of Agent Capabilities* (Crafter), ICLR 2022. https://arxiv.org/abs/2109.06780
- Oh, Guo, Singh, Lee. *Self-Imitation Learning.* ICML 2018. https://arxiv.org/abs/1806.05635
- Buckman, Hafner, Tucker, Brevdo, Lee. *Sample-Efficient Reinforcement Learning with Stochastic Ensemble Value Expansion.* NeurIPS 2018. https://arxiv.org/abs/1807.01675
- Janner, Fu, Zhang, Levine. *When to Trust Your Model: Model-Based Policy Optimization.* NeurIPS 2019. https://arxiv.org/abs/1906.08253
- Ma et al. *Contrastive Variational Reinforcement Learning for Complex Observations* (CVRL). CoRL 2020. https://arxiv.org/abs/2008.02430
