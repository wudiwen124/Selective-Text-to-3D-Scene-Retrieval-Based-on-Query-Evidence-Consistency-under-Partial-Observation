# QES 方法线判决：No-Go（2026-10-10）

## 0. 判决

按研究计划 §实验 0.5 的三条判据（Probe A/B/C），**QES（gallery-relative unit evidence
consensus）判定为 No-Go**：Probe C 早已在随机水平，本轮补上的 **Probe B 也失败**，
Probe A 只有弱信号。方法线按计划转 TARC（预注册方案见 `docs/TARC替代方案.md`）。

## 1. 三条判据的全部证据

### Probe A：object prompt 是否携带"对象存在"语义（full-scene AUROC）

| 场景侧表示 | unit prompt 来源 | AUROC | AP |
| --- | --- | ---: | ---: |
| oracle（正对照） | 标签 | 1.000 | 1.000 |
| reference_proj（grid 特征 + 训练投影） | CLIP | 0.724 | 0.339 |
| desc-clip（描述文本） | CLIP | 0.716 | 0.341 |
| B_full（PointBERT + 训练 proj） | CLIP | 0.677 | 0.321 |
| **本次学生嵌入（bp_v3b / bpartial_a）** | **BiGRU 短模板** | **0.611 / 0.607** | — |
| B_zero（零样本 PointBERT） | CLIP | 0.554 | 0.199 |
| random（负对照） | — | 0.514 | 0.160 |

读法：用**学生所在文本空间（BiGRU）**编码的短模板，presence 语义**弱但非随机**
（0.61 vs 随机 0.51）；比 CLIP 版模板（0.68–0.72）明显更差——因为 BiGRU 是在
108 词的长描述上训练的，短模板对它偏 OOD。

### Probe B：unit 响应是否随**该对象的可见性**变化（本轮新增）

定义（照计划）：$a_{o,i}^{(t)}=\cos(f_T(T(o)), z_i^{(t)})$，
$\Delta a = a_{o}-{\rm mean}_k\,a_{o^-_k}$（负对照为该场景中不存在的对象），
$r_{o,i}^{(t)}$ 取 real partial 流水线的 `visibility_ratio`。

| 指标 | bp_v3b | bpartial_a |
| --- | ---: | ---: |
| 参与统计的 (scene, unit) 对数 | 2736 | 2736 |
| $\rho$(visibility, $a$) 均值 | **−0.016** | −0.075 |
| $\rho$(visibility, $\Delta a$) 均值 | **−0.003** | −0.009 |
| $\rho>0$ 占比 | 47.2% | 47.1% |
| $\Delta a$ 均值（正负对照差） | +0.054 | +0.054 |
| $\Delta a>0$ 占比 | 62.1% | 62.0% |

分箱响应曲线（bp_v3b，$\Delta a$ 按可见性分箱）：

| 可见性区间 | [0,0.05) | [0.05,0.25) | [0.25,0.5) | [0.5,0.75) | [0.75,1] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 平均 $\Delta a$ | 0.043 | 0.067 | 0.051 | 0.061 | 0.054 |
| 样本数 | 2634 | 838 | 1386 | 2723 | 6073 |

**结论：Probe B 不通过。** 存在对象确实比不存在对象略高（$\Delta a>0$ 占 62%），
但这个信号**完全不随该对象的可见性变化**（$\rho\approx 0$，分箱曲线平坦）。
两个独立学生给出同样结果，排除单模型偶然。

### Probe C：annotation-matched hard candidates 内 unit 结构是否仍有增量信号

（2026-09-27 已有结果，原样引用）**所有表示都停在随机水平**：

| 表示 | PairAcc |
| --- | ---: |
| oracle（正对照） | 0.683 |
| B_zero | 0.541 |
| random（负对照） | 0.514 |
| B_full | 0.504 |
| desc-clip | 0.487 |
| reference_proj | 0.486 |

## 2. 为什么这构成 No-Go（而不是"再调调看"）

1. **三条判据里两条明确失败、一条只有弱信号**：Probe C 在随机水平（且不是单个模型的
   问题，六种表示全部如此）；Probe B 的可见性响应为 0；Probe A 0.61 距随机太近。
2. **失败不是"学生太弱"能解释的**：Probe B 检验的是**相关性**（同场景内跨 stage 的
   单调性），模型整体强弱会压低绝对分数，但不会把单调相关压成 0。
3. **已有的最强表示（grid 特征 + 训练投影）在 Probe C 上也只有 0.486** ——
   连"数据链上限"的表示都没有 candidate-internal unit 信号，
   说明这不是训练不足，而是**该信号在当前表示里不存在**。

按计划的规定（"若 unit structure 对 hard candidates 完全没有增量信息，则后续
consensus 机制缺乏依据"），**停止 QES 主线**，不再在其上投入新的网络分支。

## 3. 这对论文形态的影响

三点贡献里的第 ③ 条改为**基于校准的渐进可靠性**（TARC，已预注册设计），
而不是 unit-evidence consensus：

| 贡献 | 状态 |
| --- | --- |
| ① trajectory-derived partial-observation T3SR protocol + 可审计数据链 | ✅ 已完成（Gate 0 / 150 gallery / real+sim partial） |
| ② 控制 query length 后的 visibility–ambiguity failure analysis | ✅ 已有核心证据（`docs/observation_curve_and_risk.md`：轨迹 vs 同覆盖率随机区域、噪声 vs 区域偏置、conditional risk、74–84% 退化率、false confidence） |
| ③ 选择性检索 / progressive early-decision | 🔁 **改走 TARC**：prefix-only 轨迹信号 + 校准（top-1/margin/entropy/temp scaling 作 baseline），不做 unit consensus |

同时把 **Probe A/B/C 的负面结果本身**写成方法探针的一节（"为什么 unit-level evidence
在这里不工作"），这比硬做失败的方法更有价值：它是可复现、可解释的负面结论。

## 4. 下一步（TARC 落地）

1. **建 prefix-only 特征表**：对每个 (query, stage) 记录
   `top1 sim / margin / entropy / temperature-scaled score` + 轨迹侧
   `coverage / new-voxels / frontier / invalid-pose rate / 已观测 instance 数`；
2. **风险校准**：用 train split 拟合 L2 logistic regression，validation 上选阈值
   $\tau_\epsilon$ 使 selective risk ≤ ε；报告 Risk@50/70、AURC，与
   top-1/margin/entropy/temp-scaling 四个 baseline 对比；
3. **progressive early-decision**：按 stage 顺序评估"首次接受阶段"，报告
   stable-correct / flip / 早停收益；
4. paired scene-cluster bootstrap 做显著性。

数据已具备：`outputs/distill/dump_{v3b,bpa}.npz`（per-query × per-condition 的
相似度/名次/top1/margin/entropy）+ `outputs/partial/main/*.json`（逐 stage 的
occupancy 与 instance visibility）。

## 5. 产物

| 路径 | 内容 |
| --- | --- |
| `scripts/probe_b_partial_unit_response.py` | Probe B 实现（BiGRU 模板 + 学生各 stage 嵌入 + 负对照 + 分箱曲线） |
| `outputs/distill/probe_b.json` / `probe_b_bpa.json` | 两个学生的完整记录（13654 条 (scene,unit,stage)） |
| `docs/qes_no_go_decision.md` | 本判决书 |
