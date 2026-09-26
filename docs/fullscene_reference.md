# Full-scene reference 与 Probe 冒烟结果（2026-09-26）

> **当前口径**：本文按排查时间保留了早期错误判断。第 6–8 节是后续核验后的
> 有效结论，并取代开头“B_zero 取不到”和“均值池化是主要瓶颈”等历史判断。
> 现有 `b_full_*.pt` 均是 CPU 参考或训练流程冒烟，不是正式可训练点云骨干 B_full。

目的：在**不租 GPU**的前提下，尽可能提前回答两个问题——
(1) full-scene 检索这个任务本身有没有信号；(2) B_full 的训练流程能不能跑通。

历史背景：最初误判 B_zero 的 PointBERT 模型定义不可获得，因此先做了可控替代方案；
第 6–7 节已经更正该判断并给出严格加载与正确 CLIP 文本投影后的结果。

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

---

## 6. 重要更正：B_zero 其实能加载（2026-09-26 晚）

**此前"B_zero 拿不到"的判断是错的。** 错误原因：我按 `pointbert.py` / `point_encoder.py`
这些**文件名**去搜，而 OpenShape 把 PointBERT 的实现放进了 `ppat.py`
（Point-Patch-Attention Transformer 的缩写）。`src/models/__init__.py` 里写得很明确：

```python
elif config.model.name == "PointBERT":
    model = ppat.make(config)
```

### 6.1 逐键匹配验证

把 `ppat.py` + `pointnet_util.py` vendored 到 `third_party/openshape/`（只把
`farthest_point_sample` 的 `dgl.geometry` 换成上游自带的纯 PyTorch 实现，去掉
DGL 依赖），然后构造模型加载 checkpoint：

| 项 | 结果 |
| --- | --- |
| 参数量 | 25.3 M |
| checkpoint 张量数 | 159 |
| **missing / unexpected keys** | **0 / 0（严格逐键匹配）** |
| 架构参数 | scaling=3：dim 512 / depth 12 / heads 8 / mlp_dim 1024 / sa_dim 128 / patches 128 / prad 0.35 / nsamp 128，in_dim=6（xyz+rgb） |
| 前向 | 真实 ScanNet 点云 + RGB → (1, 512) 归一化特征，0.1 秒 |

通道数由 checkpoint 反推并自洽：`sa.mlp_convs.0` 需要 9 通道 = 3（分组后相对坐标）
+ 6（点特征 xyz+rgb）；`lift.0` 的 131 = sa_dim(128) + 3。

### 6.2 真 B_zero 的 Probe 结果：出乎意料

150 个 gallery 场景各采样 4096 点（带 RGB），用 B_zero 编码，与 CLIP ViT-B/32
的 object prompt 特征做零样本对比：

| 指标 | 数值 |
| --- | ---: |
| Probe A macro AUROC | **0.4744**（等于随机） |
| Probe A macro AP | 0.1553 |
| Probe C PairAcc | 0.4857（随机 0.5） |

### 6.3 但不是编码器坏了——线性探针把它区分开了

| object | 线性探针 AUROC | 零样本 AUROC |
| --- | ---: | ---: |
| chair | 0.789 | 0.557 |
| window | 0.779 | 0.557 |
| pillow | 0.788 | 0.365 |
| sink | 0.756 | 0.550 |
| tv | 0.736 | 0.389 |
| couch | 0.724 | 0.463 |
| door | 0.714 | 0.429 |
| table | 0.675 | 0.501 |
| shelf | 0.656 | 0.506 |
| trash can | 0.643 | 0.472 |
| curtain | 0.638 | 0.474 |
| cabinet | 0.589 | 0.451 |

特征健康度检查也正常：跨场景余弦 mean 0.48 / min 0.03 / max 0.87，无维度坍缩
（0/512 个维度近似常数）。

**结论：B_zero 的特征里确实含有物体存在信息（线性探针平均 AUROC ≈ 0.72），
缺的是与 CLIP 文本空间的对齐（零样本 ≈ 0.47）。**

最可能的原因是 `make()` 里的 `proj` 层（`nn.Linear(512, out_channel)`）不在
checkpoint 中：checkpoint 的 key 是 `pc_encoder.sa.*` / `lift` / `cls_token` /
`transformer`，即 `pc_encoder` 直接就是 `PointPatchTransformer`，而 raw CLS token
没有经过那个把特征投到 CLIP 空间的对齐头。

### 6.4 这件事对项目判断意味着什么

- **B_zero 作为"probe 代码冒烟"的用途现在真的完成了**：计划里第 2–3 周允许的那件事，
  已经用官方 checkpoint 跑过一遍。
- **但它作为"提前预测 B_full 会不会好"的用途依然无效**——问题出在它自己的对齐坏了，
  而不是任务没信号。这从反面印证了计划为什么规定"B_zero 不进主表、正式决策只以
  B_full 为准"。
- **判据没有变**：QES 方法线的生死仍然由 B_full 的 Probe A/B/C 决定。

### 6.5 复现

```powershell
dl\python.exe scripts\run_b_zero_probe.py --prompt T2
```

---

## 7. 再次更正：不是 B_zero 的对齐坏了，是我抽错了文本特征

第 6.3 节的结论"B_zero 特征缺 CLIP 对齐"**也是错的**。真正的原因是：

**CLIP 的文本嵌入是 `text_projection(pooler_output)`，而我用的是 `CLIPTextModel`
的 `pooler_output`——`CLIPTextModel` 根本不含 `text_projection`。**
最初加载权重时那句 `text_projection.weight | UNEXPECTED` 就是线索，被我忽略了。

修正后（`text_projection(text_model(...).pooler_output)`）的结果：

| 指标 | 未投影（错） | **投影后（对）** |
| --- | ---: | ---: |
| B_zero Probe A macro AUROC | 0.4744 | **0.5542** |
| B_zero Probe A macro AP | 0.1553 | 0.1990 |
| B_zero Probe C PairAcc | 0.4857 | **0.5405** |

信号回来了，虽然仍弱。

### 7.1 修正后的四路对照（全部用投影后的文本特征）

| backbone | 是否零样本 | Probe A macro AUROC | Probe A macro AP | Probe C PairAcc |
| --- | --- | ---: | ---: | ---: |
| oracle（正对照） | — | 1.000 | 1.000 | 0.677 |
| desc-clip（文本-文本） | 是 | 0.716 | 0.342 | 0.487 |
| reference_proj（真实 grid 特征 + 训练投影） | 否（投影头在本数据上训过） | 0.724 | 0.339 | 0.486 |
| **B_zero（OpenShape PointBERT）** | 是 | **0.554** | 0.199 | **0.541** |
| random（负对照） | — | 0.512 | 0.159 | 0.514 |

两个观察：

1. **零样本下，纯文本路线（desc-clip 0.716）明显强于 3D 路线（B_zero 0.554）。**
   SceneDepict 的描述文本本身就把物体名写出来了，而 OpenShape 是在 Objaverse
   物体级数据上训练的，室内场景点云对它来说是强 OOD。这正是 B_full 需要在
   SceneDepict 上微调的原因。
2. **Probe C 依然全员停在 0.49–0.54**，包括训练过的 reference_proj。这条仍然是最需要
   警惕的信号，但弱表示上的失败不足以判定强 B_full 也会失败。

### 7.2 第三层 reference 同步修正

用投影后文本重训：**val R@1 0.106 → 0.116**，R@5 0.360 → 0.372，R@10 0.536 → 0.538。
提升有限，说明瓶颈确实在"均值池化丢空间结构"，不在文本侧。

---

## 8. 复查发现的两个问题（2026-09-26 深夜）

### 8.1 Bug：Probe 的 presence 标签用了精确字符串匹配

`probe_a` 早先版本用 `unit in scene_labels[s]` 判断对象是否存在，**把
`query_audit` 辛苦建的单复数等价类丢了**。影响：15/304 个 unit 的正例被少算，
共 53/2745（1.9%）；最严重的是 `shoe`（正例 17 被算成 3，直接因低于阈值被跳过）,
以及 `book`（19→13）、`kitchen cabinet`（16→11）、`cabinet`（61→56）。

修正后受影响 unit 从 102 个涨到 104 个被评分，各项指标基本不变
（desc-clip 0.716、B_zero 0.5545、reference_proj 0.7237）。

**这个修正还暴露了第二处不一致**：`OracleEmbeddingBackbone` 建场景向量时也是
按原始标签精确查表，于是它和新的等价类标签对不上，正对照的 AUROC 从 1.0
掉到 0.9859。修好后回到 **1.000**。

—— 这正说明了为什么要把 oracle 正对照留在流程里：它抓出了我自己修得不够彻底。

### 8.2 设计问题：我用的都是"与查询无关的固定池化"

用户的质疑成立。复查确认：

| 位置 | 我实际用的 | 是否查询引导 |
| --- | --- | --- |
| 第三层 frozen_features | 200 token **均值池化**（或 max、mean+max 拼接） | ❌ |
| 第二层 mini 点云编码器 | 逐点 **max 池化** | ❌ |
| frozen_tokens（已放弃） | 可学习 CLS query 的注意力池化 | ❌ CLS 是常量，与文本无关 |

**已补上真正的查询引导注意力池化**（`--backend token_attn`）：

$$\mathrm{score}(q,s)=\tau\log\sum_j\exp\!\big(\langle t_q,p_{sj}\rangle/\tau\big)$$

τ→0 退化为 ColBERT 式 max-sim。**每个场景的表示随查询而变**，模型可以对不同
query 关注场景的不同部位。

**实测结果（同为 60 epoch / batch 96 / 只训文本侧）**：

| 配置 | token 数 | val R@1 | val R@5 | val R@10 |
| --- | ---: | ---: | ---: | ---: |
| 均值池化 | 200（池化） | 0.0816 | 0.3142 | 0.4929 |
| **查询引导注意力池化** | 50 | **0.0830** | 0.3319 | 0.4943 |

**同预算下没有差别。** 这**否定了我此前"均值池化丢了空间结构是主要瓶颈"的说法**：
用 50 个 token 做查询引导注意力，并不比把一个池化向量喂进去更好。

更合理的解释是：**瓶颈在冻结的场景特征本身**。场景侧不参与训练时，无论怎么在
文本侧做池化，都只是在一个固定的 1024 维场景空间里找线性映射；token 并没有被
训练成"适合被注意力挑选"的形式。查询引导注意力要发挥作用，前提是**点云编码器
可训练**——那正是 B_full 该做的事。

### 8.3 另一个必须说清的架构权衡

查询引导打分（cross-encoder）**破坏预计算**：场景嵌入不再能离线算好，检索时必须
对每个 query-scene 对重新前向。计划里的 Baseline 2 明确要求 dual encoder
（$z_q=f_T(q)$、$z_i=f_P(P_i)$、$s_i=\cos(z_q,z_i)$），Progressive / early-decision
评价也要反复调用——所以固定嵌入是架构上的默认选择。

**结论**：查询引导注意力不该放在"最后打分"这一步，而应该放进**点云编码器内部**
（用文本 query 对点 token 做 cross-attention，再输出一个可预计算的场景嵌入，
或者接受 cross-encoder 成本）。这同样要求可训练的点云塔。

### 8.4 复现

```powershell
dl\python.exe scripts\train_b_full.py --backend token_attn --tag attn_s4_e60 `
    --epochs 60 --batch-size 96 --lr 0.002 --attn-temp 0.07 --token-stride 4
dl\python.exe scripts\train_b_full.py --backend frozen_features --tag pool_mean_e60 `
    --pooling mean --epochs 60 --batch-size 96 --lr 0.002
```
