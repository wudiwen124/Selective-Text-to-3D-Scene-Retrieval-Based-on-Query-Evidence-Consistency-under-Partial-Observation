# TARC 替代方案：因果轨迹感知的选择性文本—三维场景检索

> 状态：**QES 的预注册替代方案，不代表当前已经切换主线。** 只有正式
> `B_full` 完成后，Probe C 仍接近随机，或 QES 在 matched control / paired
> scene-cluster bootstrap 下不能稳定优于静态置信度基线时，才激活本方案。
>
> 版本：2026-09-26；适配当前 150-scene trajectory gallery、5 cm 体素协议和
> `B_full` / `B_partial` 两个正式 backbone 状态。

## 1. 一句话定义

TARC（**Causal Trajectory-Aware Risk Control**）在时刻 $t$ 仅利用查询、当前已经
观测到的场景前缀以及此前检索状态，估计当前 Top-1 结果的错误风险，并决定立即返回
还是继续观察：

\[
\hat r_t=P(\hat i_t\neq i^\star\mid q,O_{\le t},S_{\le t}),
\]

其中 $O_{\le t}$ 是截至当前时刻的观测，$S_{\le t}$ 是截至当前时刻的检索历史。
测试时绝不读取后续观测、完整 mesh、最终轨迹长度或 oracle coverage。

它要回答的问题不是“看完整条轨迹后，20% 时的答案对不对”，而是：

> **只根据目前已经发生的检索演化，当前答案是否已经稳定到值得提前返回？**

## 2. 为什么它可以替代 QES

QES 的机制依赖 object-unit prompt 在 hard candidates 内提供增量区分信号，而现有 cheap
backbone 的 Probe C PairAcc 约为 0.49--0.54，存在明显 No-Go 风险。TARC 不依赖：

- object noun 解析、同义词表或 unit prompt；
- object presence / visibility 作为模型输入；
- 完整场景推理特征；
- 点云补全、未来到过去蒸馏或主动探索。

TARC 改为利用当前项目最独特的资产：同一真实 RGB-D 轨迹产生的**渐进观测前缀**。
它关注检索分布、候选排名和场景嵌入随新观测到来的因果演化，而不是把一个静态
margin 再送进小 MLP。

预期论文贡献可改写为：

1. trajectory-derived partial-observation T3SR protocol 与可审计数据链；
2. visibility--ambiguity 条件下的 residual false-confidence 分析；
3. prefix-only trajectory evidence、策略级风险校准与在线提前检索。

## 3. 研究问题与可证伪假设

### RQ-T1：历史轨迹是否提供当前静态置信度之外的信号？

令静态特征为 $x_t^{\mathrm{static}}$，严格因果的历史特征为
$x_t^{\mathrm{traj}}$。

- $H_0$：控制当前 Top-1 score、margin、entropy、当前点数后，历史轨迹特征不能
  进一步预测当前 Top-1 correctness。
- $H_1$：正确检索更常表现为 winner 持续存活、margin 平稳增长、检索分布收敛和
  embedding drift 下降；这些特征可以在未见场景上改善 Risk--Coverage。

**证伪条件：** 相比同容量静态 reliability head，TARC 的
$\Delta\mathrm{AURC}_{risk}$ 在 paired scene-cluster bootstrap 下不能稳定小于 0，
且 Risk@50/70 coverage 均无稳定改善。

### RQ-T2：TARC 能否在目标风险下更早返回？

- $H_0$：达到相同实际风险时，TARC 的平均首次接受成本不低于 margin / entropy。
- $H_1$：在不超过预注册目标风险的条件下，TARC 可以降低平均观察帧数，或提高最终
  接受率。

**证伪条件：** 在相同测试风险容差内，TARC 的 observation cost 不降、接受率也不升。

### RQ-T3：信号是否来自真实观测顺序，而非“多算了几次分数”？

- $H_0$：打乱历史顺序、换成同点数 random dropout，或把历史替换为其他场景的历史，
  不会使性能下降。
- $H_1$：真实 prefix ordering 明显优于这些 negative controls。

这项假设用于防止把普通模型集成或重复测量包装成 trajectory innovation。

## 4. 因果边界：硬性约束

### 4.1 时刻 $t$ 允许使用的输入

```text
model_inputs/
    query
    current_partial_point_cloud
    current_and_past_scene_embeddings
    current_and_past_gallery_scores
    current_and_past_topk_ids
    current_processed_frame_count
    optional_current_and_past_observable_occupancy_stats
```

允许的历史必须满足时间戳 $\tau\le t$。当前帧数、当前已观测体素数和从当前 map
直接计算的 frontier 等是在线可观测量。

### 4.2 只允许离线构造或评测使用的变量

```text
oracle_eval_only/
    full_scene_mesh
    final_trajectory_length
    future_frames_or_future_embeddings
    target_absolute_coverage
    relative_to_final_overlap
    final_absolute_coverage
    object_visibility_from_full_mesh
    annotation_ambiguity_and_D_pct
```

特别禁止：

- 用 40%、60%、80% 或轨迹终点的信息判断 20% 时刻；
- 把“当前是完整场景的 20%”作为风险头输入；
- 用当前帧数除以最终帧数；
- 用完整 mesh 计算的 coverage / visibility 作为训练特征；
- 用 future-to-current KL、一整条序列的双向编码器或事后平滑；
- 根据 validation/test 的最终结果反复选择特征、窗口或阈值。

完整轨迹可以生成当前时刻的 correctness 标签，也可以用于最终分析，这与分类训练使用
真实标签相同；但模型的 forward 和在线 decision 不得读取它。

## 5. 在线检查点：解决“20% 时没有历史”的问题

现有 20/40/60/80%/trajectory-end 是用完整 mesh coverage 离线构造的评测位置，不能
充当在线时钟。TARC 另设固定因果检查间隔：

\[
t_j=j\Delta,\qquad \Delta=10\ \text{usable sampled frames}.
\]

当前 pipeline 每 20 个原始帧采一个深度帧，因此默认每累计约 200 个原始帧运行一次
检索。`Δ=10` 是初始冻结值；只允许在 train split 上做一次 5/10/20 的成本—稳定性
检查，然后固定，不能用 official validation 调参。

在任一离线 coverage stage $c$ 上评测时，只取不晚于该 stage source frame 的最近
检查点及其历史：

\[
j(c)=\max\{j:t_j\le t(c)\}.
\]

因此 20% 时刻可以利用 0--20% 内已经发生的若干检查点，但不能看到 20% 之后。
轨迹特别短、尚不足两个检查点时，trajectory features 使用显式 missing mask，模型退化
为静态置信度；不能用未来值补齐。

## 6. 检索状态与特征设计

对 query $q$，在检查点 $t$ 对固定 gallery 的相似度为

\[
s_t(i)=\cos(f_T(q),f_P(P_i^{(t)})),\quad i=1,\ldots,N.
\]

经 train/calibration 上固定的 temperature $T$ 得到

\[
p_t(i)=\frac{\exp(s_t(i)/T)}{\sum_k\exp(s_t(k)/T)}.
\]

所有分布变化必须在**相同候选 gallery 和相同排序协议**下比较。

### 6.1 静态检索特征 $x_t^{static}$

用于强基线和 TARC 的当前状态：

\[
x_t^{static}=[s_{(1)},\ s_{(1)}-s_{(2)},\ H(p_t)/\log N,\ p_{(1)},\
\log(1+n_t^{points})].
\]

其中 entropy 除以 $\log N$，减少 gallery size 改变引起的机械变化。

### 6.2 因果检索轨迹特征 $x_t^{score-traj}$

主版本只保留下列可解释统计，不训练 RNN/Transformer：

1. **Winner survival**：当前 Top-1 连续保持第一名的检查点数及对应已处理帧数；
2. **Recent flip rate**：最近 $L=3$ 个转移中 Top-1 改变的比例；
3. **Rank persistence**：当前 winner 在最近 $L$ 个检查点中的平均 reciprocal rank；
4. **Top-k overlap**：当前与上一个检查点 Top-5 集合的 Jaccard 相似度；
5. **Distribution drift**：$JS(p_t,p_{t-1})$ 及最近窗口均值；
6. **Margin dynamics**：margin 的一阶差分和最近窗口最小斜率；
7. **Winner-score dynamics**：当前 winner 分数的一阶差分及窗口方差。

对当前 winner $w_t$，例如：

\[
\mathrm{RRP}_t=\frac{1}{L}\sum_{k=0}^{L-1}
\frac{1}{\mathrm{rank}_{t-k}(w_t)},
\]

\[
\mathrm{FlipRate}_t=\frac{1}{L-1}\sum_{k=0}^{L-2}
\mathbb I[w_{t-k}\ne w_{t-k-1}].
\]

### 6.3 表征轨迹特征 $x_t^{embed-traj}$

对当前 target partial scene embedding $z_t$：

\[
d_t^{emb}=1-\cos(z_t,z_{t-1}).
\]

同时记录最近窗口的 embedding drift 均值和下降斜率。它表示新增观测是否仍在显著改变
场景表示。不能与 full-scene embedding 比较，因为那会引入未来信息。

### 6.4 可观测建图特征 $x_t^{obs}$：受控增强，不是默认核心

现有 pipeline 已缓存 free / occupied / unknown / frontier 统计，可测试：

\[
x_t^{obs}=[\log(1+n_t^{obs}),\ \Delta n_t^{obs},\
\rho_t^{frontier},\ \Delta n_t^{occ},\ \text{pose-span}_t].
\]

这些量只能由当前及历史传感器数据计算。`unknown_voxels / grid_cells` 如果其 grid 边界
由完整 mesh bbox 定义，则属于 oracle，**不能直接输入**；实施前必须改为由当前局部 map
边界或固定传感器工作空间定义。主结果先跑不含 occupancy 的 TARC，occupancy 作为一项
受控增强，避免把创新归因混在一起。

## 7. 风险模型与在线决策

### 7.1 风险头

冻结 retrieval backbone，只训练极轻模型：

\[
\hat r_t=\sigma(h_\theta(
x_t^{static},x_t^{score-traj},x_t^{embed-traj},m_t)),
\]

其中 $\hat r_t$ 是当前 Top-1 错误概率，$m_t$ 是历史不足的 missing mask。

主模型使用 L2 logistic regression；两层 MLP 只作容量对照。标签为：

\[
y_{q,t}^{err}=\mathbb I[\hat i_{q,t}\ne i_q^\star].
\]

同一 scene 的多个 query/checkpoint 高度相关，因此训练时按 scene 等权，或每轮从每条
query trajectory 随机抽一个检查点，不能把密集 checkpoint 当成大量独立样本。

### 7.2 不可逆的停止策略

给定阈值 $\tau_\alpha$ 和最短 winner survival $h=2$：

\[
\pi_t=
\begin{cases}
\mathrm{Accept}(w_t),& \hat r_t\le\tau_\alpha\ \land\ L_t^{survive}\ge h,\\
\mathrm{Continue},& \text{otherwise}.
\end{cases}
\]

一旦接受，策略立即停止，后续预测不再参与该样本。轨迹结束仍未接受则记为 abstain。
`h=2` 只利用当前和过去，是防止单检查点尖峰的 hysteresis；需要与 `h=1` 做消融。

TARC 不决定机器人下一步去哪里，也不声称是 active exploration / next-best-view。

### 7.3 阈值校准

阈值不是逐 checkpoint 独立选择，而是在 calibration scenes 上完整模拟上述“首次接受后
停止”的策略。对候选阈值从严到松扫描，在满足预注册目标风险
$\alpha\in\{0.05,0.10\}$ 的候选中选择最终接受率最高者。

为避免少量接受样本造成虚假低风险，约束使用 scene-cluster bootstrap 的单侧 95% 风险
上界；若没有阈值满足要求，则该方法在此 $\alpha$ 下报告“无法安全接受”，不能通过
观察 test 后放松阈值。

这属于 validation-calibrated empirical risk control。除非后续补充严格的序贯统计证明，
论文不得把它表述为分布无关保证或 conformal guarantee。

## 8. 数据拆分与防泄漏协议

### 8.1 Backbone 与 TARC 分离

- `B_full`：只按现有 SceneDepict train split 训练，完成后冻结；
- `B_partial`：从 `B_full` 初始化，只使用训练场景的真实 trajectory prefixes；
- TARC：分别在冻结的 `B_full`、`B_partial` 上拟合一个 risk head；
- official SceneDepict validation scenes 只在所有特征、窗口、模型和阈值冻结后打开一次。

### 8.2 150 个 trajectory scenes

当前名单为 120 train + 30 validation。默认：

- 90 个 train scenes：risk-head fitting；
- 30 个 train scenes：temperature 与停止阈值 calibration；
- 30 个 official validation scenes：最终测试。

90/30 的划分按 scene 固定，并至少运行 3 个预注册随机种子。最终报告 mean ± std；核心
方法差异再做 paired scene-cluster bootstrap。

### 8.3 Gallery protocol

由于 trajectory feature 依赖整个 gallery 的分数历史，所有比较必须使用相同 gallery。
推荐同时冻结两种口径：

1. **严格 split-isolated 主口径**：在 train-fit、train-cal、validation 各自构造相同规模
   的固定 gallery，并用重复的、预注册 distractor sampling 保持难度；任何场景都不跨
   risk-fit/cal/test target split；
2. **150-scene operational 口径**：把 150 个场景视作部署前已知的固定检索库，仅使用
   validation target queries 做最终报告，并明确标注为 transductive fixed-gallery
   setting。

主论文优先使用严格口径；150-scene 口径用于与当前 hard-gallery 分析衔接。两者不能
混写。具体 gallery 大小须在实现前根据 30 个 validation scenes 的可用样本量一次冻结。

## 9. Baselines 与公平比较

所有方法共享同一 backbone、同一 query--gallery similarity、同一检查点和同一停止模拟。

| 类别 | 方法 | 作用 |
| --- | --- | --- |
| Sanity | Random confidence | 检查指标实现 |
| 经典静态 | Top-1 similarity / margin / entropy | 最低成本基线 |
| 校准静态 | Temperature scaling | 静态 calibration 基线 |
| 强简单基线 | Static logistic head | 与 TARC 同标签、近似同容量，只移除历史 |
| 观测基线 | Current observable geometry / occupancy only | 判断收益是否只是“看得多” |
| 时序负对照 | Shuffled history / cross-scene history | 判断真实顺序是否必要 |
| 部分观测对照 | Point-count-matched random dropout trajectory | 区分传感器轨迹与随机删点 |
| 主方法 | TARC | static + score trajectory + embedding trajectory |
| 可选增强 | TARC + observable occupancy | 只在主 TARC 成立后报告 |

若届时 QES 通过自己的 gate，则加入 QES 和 TARC 的同协议比较；如果 QES 已 No-Go，
不为凑表继续调 QES。

## 10. 主实验与三项消融

### 主表 A：检索基础能力

对 `B_full` / `B_partial` 报各离线 stage 的 R@1、R@5、R@10，确认 TARC 不是在不可用
backbone 上选择性拒答。stage 仅用于分层报告，不进入 TARC。

### 主表 B：逐时刻选择性检索

报告 Risk@50% Coverage、Risk@70% Coverage、AURC、Brier、ECE。主要结论依据前三项，
ECE/Brier 为辅助。

### 主表 C：因果提前决策

对每个目标风险 $\alpha$ 报告：

- 实际 test risk；
- 最终接受率；
- mean / median processed sampled frames to first acceptance；
- 用离线 stage 表示的 mean ObsCost（只便于解释）；
- 错误早停率；
- 单 checkpoint 延迟、峰值显存与缓存大小。

### 固定三项主消融

1. **Static vs. trajectory**：静态 risk head vs. 加入全部 prefix trajectory；
2. **Score vs. representation dynamics**：移除 embedding drift，判断分布演化是否已足够；
3. **Survival / hysteresis removal**：`h=2` vs. `h=1`，判断持续稳定是否是有效机制。

occupancy、不同 checkpoint stride 和 backbone 状态属于 robustness，不继续扩成主消融。

## 11. 统计分析

同一 scene 下有 10 条文本、多个检查点，不能作为独立样本。所有主差异使用 paired
scene-cluster bootstrap：

1. 以 scene 为 cluster 有放回采样；
2. 每个 scene 携带全部 query trajectories；
3. 同一 replicate 内所有方法使用相同 scenes；
4. $B=1000$；
5. 对差值直接构造 95% CI。

至少 3 个训练随机种子，理想情况下 5 个；报告 mean ± std。除准确率外同时记录墙钟
时间、单次 checkpoint 推理开销和显存。

主要比较：

\[
\Delta\mathrm{Risk}@50,\quad
\Delta\mathrm{Risk}@70,\quad
\Delta\mathrm{AURC}_{risk},\quad
\Delta\mathrm{ObsCost}@\alpha.
\]

error-first audit 继续报告 oracle visibility、ambiguity、$M$ 和 stage，但这些变量只用于
解释 TARC 仍然失败在哪些样本，不进入 risk head。

## 12. 因果性自动测试

实施时必须新增以下测试，任何一项失败都不能报告 TARC 结果：

1. **Prefix invariance**：同一前缀接两个不同未来 suffix，当前输出必须 bitwise / tolerance
   一致；
2. **Truncation equivalence**：单独运行截断轨迹，与运行完整轨迹后读取相同时间点结果
   必须一致；
3. **Feature allowlist**：risk dataset 只能包含第 4.1 节列出的字段；
4. **Oracle denylist**：字段名包含 `final_`、`target_absolute_coverage`、
   `relative_to_final`、`full_scene`、未来 timestamp 时直接报错；
5. **Split isolation**：risk fit / calibration / final-test scene IDs 不相交；
6. **Frozen threshold**：test evaluator 只能读取已保存阈值，不能重新拟合；
7. **Stop semantics**：首次 accept 后的记录全部 mask，确保评测没有“错了再改”的机会；
8. **Negative controls**：random confidence 接近随机，打乱轨迹不应神奇变好。

## 13. Go / No-Go 标准

### 前置 Gate

- `B_full` 的 full-scene retrieval 必须明显高于随机；
- trajectory partial scenes 必须造成可测且不等同于 random dropout 的变化；
- 每个 official validation scene 在早期阶段前至少有两个因果检查点，否则只能评价静态
  风险，不能支撑 trajectory 方法。

### TARC Go

在所有设计选择只使用 fit/calibration scenes 的前提下，final validation 至少满足：

1. 相比 static logistic head，AURC 改善方向稳定，paired scene-cluster bootstrap 的
   95% CI 不跨 0；
2. Risk@50 或 Risk@70 至少一个有稳定改善；
3. 在 $\alpha=10\%$ 下不突破校准风险容忍范围，并降低 observation cost 或提高最终
   acceptance；
4. shuffled / cross-scene history 明显弱于真实 prefix history，证明收益来自观测演化。

### TARC No-Go

满足以下任一项即停止扩大方法：

- 轨迹特征在控制静态 margin/entropy 后没有增量信号；
- 收益只来自 oracle stage、最终轨迹归一化或完整 mesh bbox；
- 只在一个随机种子、一个阈值或少数 scenes 上成立；
- 风险下降完全由拒绝几乎全部样本换来；
- observation cost 没有改善，且选择性风险也没有改善；
- `B_full` / `B_partial` 本身在 partial scenes 上接近不可用。

No-Go 后不追加 LSTM、Transformer、点云补全或主动探索来“救活”结果，可将论文收缩为
benchmark + failure analysis，或更换课题。

## 14. 预期工程文件（激活后再创建）

```text
configs/tarc.yaml
src/t3sr/tarc.py
scripts/cache_causal_checkpoints.py
scripts/extract_tarc_features.py
scripts/train_tarc.py
scripts/evaluate_tarc.py
tests/test_tarc_causality.py
outputs/tables/tarc_selective_metrics.csv
outputs/tables/tarc_early_decision.csv
outputs/logs/tarc_<backbone>_<seed>.json
```

缓存建议：

```text
causal_scene_features[scene_id][checkpoint]
similarity_history[query_id][checkpoint][scene_id]
topk_history[query_id][checkpoint]
observable_map_stats[scene_id][checkpoint]   # optional
```

不必保存每个 checkpoint 的完整稠密点云；可保存 voxel key / 点采样缓存、场景 embedding
和分数矩阵。特征抽取完成后，risk-head 与统计实验主要在 CPU 上运行。

## 15. 实施顺序与算力

1. 先在 GPU 上完成并冻结正式 `B_full`；
2. 立即完成 QES Probe A/B/C，同时生成少量因果 checkpoint 检索历史；
3. 若 QES 达到 No-Go 条件，激活本方案，不同时维护两套复杂主方法；
4. 用 10--20 个 train scenes 验证因果缓存、特征和自动测试；
5. 扩展 120 train scenes，完成 risk fit / calibration；
6. 冻结全部设计后一次性评估 30 validation scenes；
7. 若 TARC 成立，再训练 `B_partial` 做 robustness，不反过来重调 TARC。

主要 GPU 成本仍是 `B_full` / `B_partial` 和各 checkpoint 的 scene encoding；TARC 的
logistic/MLP 风险头几乎不占 GPU。为了避免重复编码，应在 backbone 租用期间一次性缓存
所有 causal checkpoint embeddings 和 gallery scores。

## 16. 论文表述边界

可以声称：

- 提出 prefix-only、trajectory-aware 的 T3SR reliability estimator；
- 在真实传感器轨迹构造的 partial scenes 上研究选择性检索和因果提前停止；
- 轨迹稳定性提供静态 margin / entropy 之外的增量信号（仅在实验通过后）。

不能声称：

- 系统知道场景已经观察了百分之多少；
- 系统预测了未观察区域里有什么；
- 系统拥有严格分布无关风险保证；
- 系统选择了 next best view；
- 离线的“稳定正确阶段”是在线可知量。

建议英文核心表述：

> **Reliable early retrieval should depend on how the retrieval state has evolved over the
> observed prefix, not on information from the unobserved future or a single static confidence
> score.**

## 17. 当前决策

TARC 当前只作为已经写清接口、因果边界和证伪条件的 Plan B。现在不改主计划、不提前
实现风险头。最近的唯一关键动作仍是租 GPU 完成正式 `B_full`，随后：

- Probe C 通过：继续验证 QES，以 TARC 作为对照/备选；
- Probe C 不通过：停止 object-unit 方法，切换到本文件的 Causal-TARC；
- `B_full` 本身不可用：先修 backbone，QES 与 TARC 都不能进入正式实验。

