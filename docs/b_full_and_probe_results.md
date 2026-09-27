# B_full 训练与 Unit Probe 结果（2026-09-27，AutoDL RTX 4090D）

这是第一次在 GPU 上完成的正式实验。结论对项目方向有直接影响，因此单列一份。

## 1. 环境与产出

| 项 | 值 |
| --- | --- |
| 实例 | AutoDL RTX 4090D 24GB / 128 核 / 503 GB 内存 / 80 GB 数据盘 |
| 环境 | PyTorch 2.8.0+cu128，CUDA 可用（驱动 595.91.07） |
| 上传 | 193 MB（代码 + 预采样点云 + 文本特征 + PointBERT 权重，不含 mesh） |
| 点云塔 | OpenShape PointBERT，**逐键匹配加载**，25.82M 参数 |

## 2. B_full 训练结果

两种配置，全量 564 train / 141 val：

| 配置 | epochs | batch | lr | train R@1 | **val R@1** | val R@5 | val R@10 | 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 冻结骨干 | 500 | 64 | 0.001 | 0.764 | 0.0738（峰值 0.1014@310） | 0.233 | 0.364 | 539 s |
| **解冻微调** | 200 | 32 | 0.0005 | 0.591 | **0.0993** | 0.260 | 0.387 | 238 s |
| 参照：grid 特征 + 文本 MLP | 200 | 128 | 0.002 | 0.237 | **0.116** | 0.372 | 0.538 | 66 s（CPU） |

随机水平 = 1/141 = **0.0071**。

**三条观察：**

1. **B_full 没有超过那个便宜的参照。** 用 SceneDepict 已发布的 grid 特征 +
   一个文本 MLP 就能拿到 0.116，而真点云骨干只到 0.0993。
2. **冻结版在 epoch 310 见顶后回落**（0.1014 → 0.0738），是典型过拟合——
   而脚本只保存最后一个检查点，**最好的那个反而丢了**（已记为待修）。
3. 训练集 R@1 能到 0.59–0.76，说明拟合没问题，**瓶颈在泛化**。

## 3. Unit Probe 四路对照（同一套 probe 代码）

| backbone | 场景侧表示 | 是否零样本 | Probe A AUROC | Probe A AP | **Probe C PairAcc** |
| --- | --- | --- | ---: | ---: | ---: |
| oracle（正对照） | 标签 | — | 1.000 | 1.000 | 0.683 |
| desc-clip | SceneDepict 描述文本 | 是 | 0.716 | 0.341 | 0.487 |
| reference_proj | grid 特征 + 训练投影 | 否 | 0.724 | 0.339 | 0.486 |
| **B_full（本次）** | **PointBERT + 训练 proj** | 否 | **0.677** | **0.321** | **0.504** |
| B_zero | PointBERT 零样本 | 是 | 0.554 | 0.199 | 0.541 |
| random（负对照） | 随机 | — | 0.514 | 0.160 | 0.514 |

**Probe A**：B_full 的 0.677 **低于纯文本基线 0.716**。把场景侧从"描述文本"
换成"我们训出来的 3D 特征"，物体存在语义不但没变强，反而变弱了。

**Probe C**：**0.504，完全在随机水平。** 而且不是只有 B_full 这样——
**所有测过的表示都停在 0.486–0.541**，包括真 B_zero 与训练过的 grid 特征参照。

## 4. 按计划判据的结论

### 4.1 Backbone Gate：**未通过**

计划要求"$B_{\mathrm{full}}$ 在 full-scene validation 上必须表现为一个正常可用的
retrieval model，而不是接近 random / trivial baseline"。

实测 0.0993 相对随机是 14×，**不是 trivial**；但绝对只有 9.9%，且低于一个便宜的
参照模型。判定为"**非平凡但不够可用**"。

### 4.2 Unit Probe Gate：**Probe C 不通过**

计划原文："annotation-matched hard candidates 内若不存在非随机的联合 unit
incremental signal，则 unit-QES 直接 No-Go。"

Probe C = 0.504 在随机水平，**这条判据不通过**。

### 4.3 但这个失败目前无法归因

计划同时规定："若 $B_{\mathrm{full}}$ 本身在 full scenes 上不可用，应先修
backbone，不能用 TARC 给坏模型做拒答并包装成方法贡献。"

在一个 **9.9% R@1** 的检索器上，要求它在"多个候选都含查询物体"的**最难子集**里
把 GT 排到第一，本来就接近不可能。因此现在的 Probe C 失败**无法区分**两种情况：

- (a) unit 证据本身没有增量信号；
- (b) backbone 太弱，任何方法在这个子集上都做不到。

**这正是计划里"先修 backbone 再判定方法线"那一条存在的原因。**
TARC（Plan B）的触发条件**尚未满足**。

## 5. 为什么会这样（我的判断）

OpenShape 的 PointBERT 是在 **Objaverse 物体级数据**上预训练的，而我们要处理的是
**室内场景级点云**，是强 OOD；我们只有 564 个场景去微调，量级远不够弥合域差。
三条间接证据：

1. 零样本 B_zero 的 Probe A 只有 0.554，而训练后的 B_full 也只升到 0.677；
2. 用**同数据集上训过的** RoMa grid 特征（reference_proj）能到 0.724，
   明显高于 B_full——差别就在特征的域内程度；
3. train R@1 0.59–0.76 而 val R@1 0.10，是典型的小样本过拟合。

## 6. 下一步的三个选项

### A. 先修 B_full（推荐）

具体可做、且我们已经知道怎么做的：

1. **保存 best-by-val 检查点**——冻结版最好的 0.1014 就是因为只存最终态而丢了；
2. **解冻文本塔**（现在冻结 CLIP + 2 层 MLP，可能限制上限）；
3. **增强增广**（现在是 4 个固定点云变体，且无旋转）；
4. **调小学习率 + 早停**（冻结版 500 epoch 明显过拟合）；
5. **换更域内的场景侧初始化**：既然 grid 特征（RoMa，在本数据集上训过）明显更强，
   值得考虑用它做蒸馏目标或直接作为 baseline 主线。

### B. 降级成 benchmark / analysis 论文

计划的风险 6 明确写了这条退路：若控制可见度与歧义后方法线不成立，可把工作转为
benchmark/analysis 贡献。目前"44.9% 的自然语言 query 含粒度不一致的物体词"
与"所有表示在 hard candidate 上都到不了随机以上"本身也是有价值的负面结果。

### C. 直接上 TARC

**按计划不合规**——TARC 的前提是 backbone 可用。若跳过这一条，等于用 TARC
给一个弱模型做拒答，审稿人会直接质疑。

## 7. 复现

```bash
# 云端（GPU）
python scripts/train_b_full.py --backend openshape --tag bfull_unfrozen_e200 \
    --epochs 200 --batch-size 32 --lr 0.0005 --unfreeze-point \
    --clouds-file data/interim/cloud_cache.npz

# gallery 场景过 B_full 编码（缓存点云特征）
python scripts/cache_b_full_scene_features.py \
    --checkpoint data/processed/b_full_bfull_unfrozen_e200.pt

# 本地（有全部标注）跑 Probe
python scripts/probe_with_reference.py \
    --checkpoint <下载回来的 .pt> \
    --scene-features <下载回来的 b_full_scene_features.npz> \
    --tag bfull_unfrozen
```
