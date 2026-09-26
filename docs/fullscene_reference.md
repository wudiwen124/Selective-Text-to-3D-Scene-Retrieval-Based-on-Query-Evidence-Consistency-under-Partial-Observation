# Full-scene reference 与 Probe 冒烟结果（2026-09-26）

目的：在**不租 GPU**的前提下，尽可能提前回答两个问题——
(1) full-scene 检索这个任务本身有没有信号；(2) B_full 的训练流程能不能跑通。

背景：计划里的 B_zero（OpenShape PointBERT）取不到模型定义（发布方把代码仓库清空，
HF 上只有 `model.pt`），因此改用可控替代方案。

## 1. Full-scene 检索参考（计划里的 Baseline 1 替身）

做法：**冻结 SceneDepict 已发布的 grid 特征作为场景侧，只训练文本投影头**
（CLIP ViT-B/32 文本特征 → 1024 维），对比学习。全量 564 训练场景 / 141 验证场景。

| 配置 | train R@1 | **val R@1** | val R@5 | val R@10 | val 中位排名 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 岭回归 + mean 池化 | 0.049 | 0.042 | 0.153 | 0.242 | 32 |
| 岭回归 + max 池化 | 0.077 | 0.047 | 0.128 | 0.214 | 48 |
| 岭回归 + meanmax 池化 | 0.071 | 0.053 | 0.140 | 0.222 | 45 |
| SGD + mean，80 epoch | 0.134 | 0.101 | 0.340 | 0.524 | 10 |
| **SGD + mean，200 epoch** | 0.255 | **0.106** | **0.360** | **0.536** | **9** |
| SGD + meanmax，80 epoch | 0.207 | 0.104 | 0.352 | 0.533 | 9 |
| 随机水平 | — | 0.007 | 0.035 | 0.071 | 70 |

结论：

1. **任务有信号**：10.6% R@1 是随机水平（0.71%）的约 15 倍，full-scene 检索不是无解。
2. **但这个参考模型很弱，瓶颈在表征不在优化**：训练集 R@1 也只有 0.255，属于
   underfitting；岭回归（只优化平方误差、不优化排序）掉到 0.042–0.053，说明
   **排序目标本身有价值**，不是单纯"训练不够久"。
3. **把 200 个点均值池化成一个向量是主要损失来源**。真正可用的场景表示需要
   结构化使用这些 token（论文里 RoMa 自己的架构就是这么做的）。
   ——尝试过带 CLS query 的一层 Transformer 注意力池化，但 CPU 上单步代价约
   50 秒（201 token × 1024 维 × FFN 2048），成本过高，已放弃。

## 2. 训练流程冒烟（第二层）

同一个脚本切到 `--backend pointnet`：从 mesh 采样 2048 点，训练一个小型点云编码器
（Conv1d + maxpool + MLP）+ 文本投影，120 训练 / 30 验证场景，300 epoch，**89 秒**。

| 指标 | 数值 |
| --- | ---: |
| loss 起点 → 终点 | 4.4 → 0.55 |
| **训练集 R@1（过拟合检查）** | **0.701** |
| 验证集 R@1 / R@5 / R@10 | 0.110 / 0.310 / 0.490 |
| 随机水平（30 场景） | 0.033 |

结论：**dataloader、点云编码器、对比损失、评估、检查点全部跑通**，loss 稳定下降、
训练集可以拟合到 0.70。烧 GPU 才发现"代码有 bug"的风险基本排除。
训练集 0.70 vs 验证集 0.11 的差距说明小编码器在 120 场景上严重过拟合——
这正是需要真骨干（PointBERT/ULIP 类）和更多训练场景的原因。

## 3. Unit Probe 四路对照（含真实 3D 特征）

| backbone | 场景侧表示 | Probe A macro AUROC | Probe A macro AP | Probe C PairAcc |
| --- | --- | ---: | ---: | ---: |
| oracle | 标签（正对照） | **1.000** | 1.000 | 0.677 |
| desc-clip | SceneDepict 描述文本 | 0.765 | **0.424** | 0.494 |
| reference | **真实 grid 特征**（均值池化 + 训练投影） | 0.723 | 0.339 | 0.526 |
| random | 随机（负对照） | 0.512 | 0.159 | 0.514 |

**最重要的发现**：把场景侧从"描述文本"换成"真实 3D 特征"，Probe A **没有变好**
（0.723 vs 0.765），而所有真实 backbone 的 **Probe C 都停在随机水平（0.49–0.53）**。

这与 full-scene R@1 只有 10.6% 是同一件事的两面：**这个 cheap 表征没有为物体存在
判断提供超出文本描述的额外信息，更没有为"多个候选都满足物体集时该选谁"提供区分力。**

## 4. 对项目决策的意义

原始担心是"会不会 B_full 训完才发现结果不好"。现在可以分层回答：

| 风险 | 现在能提前知道多少 |
| --- | --- |
| 训练代码有 bug、跑不起来 | ✅ 已排除（第二层冒烟 89 秒跑通） |
| full-scene 检索无信号 | ✅ 已排除（10.6% vs 随机 0.71%） |
| full-scene 检索太弱、撑不起论文 | ⚠️ 有预警：cheap 表征只有 10.6%，但真骨干应该显著更高，第 4 周 Backbone Gate 见分晓 |
| **Probe C 无候选内部信号 → QES 方法线 No-Go** | 🔴 **风险信号已经出现**：三个真实 backbone 全部停在 0.49–0.53 |

第 4 行是最需要警惕的。计划里 Probe C 的判据是"annotation-matched hard candidates
内存在非随机的联合 unit incremental signal；否则 unit-QES 直接 No-Go"。
目前所有 cheap 表示都不过这道门。

**但必须保留的 caveat**：这些表示本身很弱（R@1 10.6%），weak model 在 hard candidate
上失败是意料之中的。**不能据此判定强 B_full 也会失败**，正式判据仍以第 4 周的
B_full 为准。真正该做的是：**在 B_full 训练完成后，Probe C 要作为第一优先检查项**，
而不是等到第 6 周才发现。

## 5. 复现

```powershell
# 文本特征（dl 环境一次）
dl\python.exe scripts\extract_caption_features.py

# 第三层：冻结特征参考
dl\python.exe scripts\train_b_full.py --backend frozen_features --tag reference_long `
    --pooling mean --epochs 200 --batch-size 128 --lr 0.002

# 第二层：点云冒烟
dl\python.exe scripts\train_b_full.py --backend pointnet --tag smoke `
    --scenes-file configs\prototype_scenes.txt --epochs 300 --batch-size 32 --lr 0.002

# 真实 3D 特征的 Probe A / C
dl\python.exe scripts\probe_with_reference.py --checkpoint data\processed\b_full_reference_long.pt
```
