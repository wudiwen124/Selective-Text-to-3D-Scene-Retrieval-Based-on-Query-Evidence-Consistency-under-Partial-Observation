# 150-scene gallery 与训练集重叠：影响评估与处理方案（2026-09-27）

## 0. 问题

partial benchmark 的 gallery 是 **150 场景 = 120 train + 30 val**
（`configs/prototype_scenes.txt`，由 `.sens` 体积 300–1200 MB + 标注类别数 ≥ 12 +
按 scene_id 等间隔选出，**纯粹出于数据可得性**）。

而所有 SceneDepict 上的模型（我们的 B_full/B_partial，以及刚复现的 RoMa）都训在
**564 个 train 场景**上 —— 也就是说 **gallery 里 80% 的场景（120/150）模型训练时见过**，
对应 **1200/1500 = 80% 的 query**。

标准检索评测要求 gallery 与训练集不相交，所以这是一个必须处理的协议问题。

## 1. 实测：影响有多大（不是推测）

用刚复现好的 RoMa（`--ckpt …/checkpoint_44.pth`，3 个种子）在两种 gallery 上评测，
脚本 `scripts/eval_roma_gallery.py`，结果 json 在 `outputs/roma_repro/gallery_eval/`。

### 1.1 150-scene gallery 整体 vs 按 seen/unseen 分组（Text→Point cloud，%）

| query 子集 | 场景数 | R@1 | R@5 | R@10 |
| --- | ---: | ---: | ---: | ---: |
| 全 gallery（会当成 headline 用的那个数） | 150 | **82.3** | 90.5 | 94.9 |
| **seen**（120 个训练见过的场景） | 120 | **98.9** | 100.0 | 100.0 |
| **unseen**（30 个真·留出场景） | 30 | **15.6** | 52.4 | 74.3 |

（3 seed 均值；逐 seed：全 gallery 82.3/82.6/82.0，seen 99.2/98.9/98.7，
unseen 14.3/17.3/15.3。）

**结论 1**：headline 82.3 里绝大部分是"查表"——见过的场景几乎 100% 命中，
没见过的只有 15.6。这个数字**既不能跟 RoMa 的 29.3 比，也不能当作部分观测下的能力**。

### 1.2 更隐蔽的第二个效应：记忆场景会当"强吸引子"，把干净 query 挤下去

取**同一批 30 个 unseen 场景、同样的 10 条描述**，只改 gallery 里放谁：

| 检索范围 | 同一批 30 个 unseen query 的 T2P R@1 | 说明 |
| --- | ---: | --- |
| 只放这 30 个场景 | **47.9** | 干扰项最少 |
| 141 个 val 场景（RoMa 的标准划分） | **23.7** | 干扰项变多 |
| 150 个混合场景（120 记忆 + 30 val） | **15.6** | 干扰项换成"记忆过的"场景 |

从 141 val → 150 混合，gallery 只多了 9 个场景，但同一批 query 的 R@1 从 23.7 掉到 15.6
（**相对 −34%**）。这不是"干扰项变多"能解释的量级，而是**模型把训练见过的场景当成了
过强的吸引子**。

**结论 2**：污染 gallery 不只抬高平均分，还会**改变每个 query 的排名** ——
未见过场景的检索被系统性地压低。

## 2. 对研究结论的三层影响

### 2.1 主命题：visibility → 性能曲线会被压平

我们要论证的是"可见性下降 → 证据不足 → 检索退化"。如果 80% 的 query 靠文本记忆就能命中
（seen 场景在第 0 期/最少观测时也能接近 100%），那么测出来的曲线是
"记忆（平的）+ 真实退化（陡的）"的混合，**退化幅度被系统性低估**，
严重时甚至得出"部分观测影响不大"的反向结论。这是会被审稿人直接质疑的点。

### 2.2 选择性预测 / 置信度这条线：会出现"假的可信度"

模型对记忆场景会同时给出**高置信度 + 高正确率**。于是"高置信度 ⇒ 高正确率"这一关系
会被人为制造出来（来源是记忆，不是 3D 证据）。QES / TARC 这类可靠性方法的效果会被虚高，
而且是**无法通过换指标补救**的那种虚高。

### 2.3 Probe 与表示分析：部分受影响，方向已知

* `scripts/probe_with_reference.py`、`run_b_zero_probe.py` 都在 **150 gallery** 上跑；
* 其中**训练过的**表示（`reference_proj`、`B_full`）在 120 个训练场景上是"调过的"；
* 但三个对照（oracle / random / desc-clip 零样本）不受影响，且实测
  `reference_proj` 与 `desc-clip` 只差 0.008（A）/0.001（C）——
  **目前这层污染对结论影响不大**，但要在论文里说明，并在切换训练集后重跑。

### 2.4 不受影响的部分

标注侧分析（`|C_ann|`、`D_abs`、`D_pct`、near-miss 词典 44.9%、200-query 人工 audit）
**完全不涉及模型**，只跟 gallery 的标注构成有关 → **照用，不需要改**。

## 3. 处理方案（推荐方案 1）

| 方案 | 做法 | 优点 | 代价 |
| --- | --- | --- | --- |
| **1（推荐）** | **从训练集里剔除 gallery 的 120 个 train 场景** → 训练用 444 场景，150 个 gallery 场景全部未见 | gallery、query、audit、指标口径全部不用改；RoMa baseline 与 partial 模型立刻可比 | 训练数据 −21%（RoMa 已实测 5 epoch 就摸到 R@1≈27，收敛不吃紧；重训约 45 min GPU） |
| 2 | gallery 缩到 30 个 val 场景 | 天然无重叠 | 项目已实测 20–30 场景会压制 $D_{\rm abs}$ 变异与 Probe C 样本量（150 场景才有 202 条 $\lvert C_{\rm ann}\rvert\ge2$），**不推荐** |
| 3 | 照旧跑，但所有结果按 seen/unseen 分组报告 | 不改数据 | **救不了 partial 曲线**（曲线本身仍被记忆污染），只能当补充 |
| 4 | 120 个训练场景不进训练、也不当 query，只当 gallery 干扰项 | 保留 150 个候选 | gallery 里有 80% 场景没有 query，等价于方案 1 + 更多干扰项；仅在"需要大 gallery"时考虑 |

**执行清单（方案 1）**

1. 固定「150 gallery 场景集合」为**评测集**，从 564 train 里扣除其中的 120 个 → 训练集 444；
2. RoMa baseline、B_full、B_partial **全部用这 444 重训**，保证三个模型同口径；
3. 所有检索指标在 150 gallery 内计算，且此时 100% 是未见场景；
4. 论文里单独写一句：gallery 的 120 个场景虽属 SceneDepict 官方 train 划分，
   但**已从训练集中剔除**，故评测等价于 held-out。

## 4. 复现命令

```bash
# 在 RoMa_port 的 run_root 下
python scripts/eval_roma_gallery.py --run-root /root/roma_run \
  --ckpt /root/roma_run/runs/roma_bigru_ourdata/checkpoint_44.pth \
  --gallery proto150 --proto-file /root/t3sr/configs/prototype_scenes.txt \
  --out /root/roma_run/eval_proto150_final.json

# 加 --report-proto-subset 可让 val141 那次评测额外报告「其中的 150-list 子集」，
# 用来把「这些场景本身难」与「被记忆场景挤下去」分开（见 §1.2）
```

## 5. 替代方案实测：「只从 val 选 gallery、训练集一点不动」到底够不够用

用户关心「444 会不会太少」，所以另一条路值得认真算：**gallery 只从 val split 里选**，
训练集保持 564 不动。代价是 gallery 会变小。用 `scripts/analyze_gallery_options.py`
（枚举 ScanNet 官方 `.sens` 体积 + `aggregation.json` 的类别数，再用与 Gate-0 完全相同的
词典与度量算判别性）实测：

### 5.1 纯 val 能凑出多大

| 筛选条件 | 可用场景数 | 其中已在现有 gallery | 还需下载 |
| --- | ---: | ---: | ---: |
| `.sens` ≤ 1200 MB + 类别 ≥ 12 | **64** | 30 | 34 个 / **23.9 GB** |
| `.sens` ≤ 2000 MB + 类别 ≥ 12 | 77 | 30 | 47 个 / 43.1 GB |
| 不限体积 + 类别 ≥ 12 | **80**（val 的上限） | 30 | 50 个 / 50.2 GB |

（val 共 141 场景，其中 93 个类别数 ≥ 12；体积门槛再砍掉一部分，最多 80。）

### 5.2 但判别性会明显变差

| 方案 | 场景 | query | MapRate | usable | $\lvert C_{\rm ann}\rvert$ 中位 | $\lvert C_{\rm ann}\rvert\ge2$ | $D_{\rm abs}$ 中位 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **现状 150（含泄漏）** | 150 | 1500 | 99.9% | **367** | **2.0** | **211** | 0.862 |
| 纯 val 64（≤1200 MB） | 64 | 640 | 100% | 114 | 1.5 | 57 | 0.917 |
| 纯 val 80（不限体积） | 80 | 800 | 100% | 144 | 1.0 | 70 | 1.000 |

关键列是 **usable 与 $\lvert C_{\rm ann}\rvert\ge2$**：它们正是 Probe C / QES 这条主线的样本量。
纯 val 方案会把**硬候选 query 从 211 条砍到 57–70 条（−67%）**，$D_{\rm abs}$ 中位从 0.862
回到 0.917–1.000（越大越"不模糊"）。也就是说：**能干净，但代价是主分析的统计量只剩三分之一。**

### 5.3 两个方案并列（决定权在数据量学习曲线上）

| | 方案 A：扣掉 gallery 场景再训 | 方案 B：纯 val gallery |
| --- | --- | --- |
| 训练集 | 564 → **444**（−21%） | 564（不动） |
| gallery | 150（**全部未见**） | 64 ~ 80（全部未见） |
| 硬候选 query | 211 | 57 ~ 70 |
| 额外成本 | 约 45 min GPU 重训 | 24 ~ 50 GB 下载 + 下载/校验时间 |
| 风险 | 看数据量曲线（§`docs/train_size_learning_curve.md`） | 主分析样本量只有 1/3，多个分层会失去统计意义 |

两者**不互斥**：也可以训练集扣掉 gallery（方案 A）**同时**把 gallery 扩成
「val-only 64 + 已下载的 train 场景」—— 但那样又回到泄漏问题，所以不行。
真正可组合的是：**gallery 用 val-only 的干净子集，同时训练集也只从非 gallery 场景里取**
（等价于把方案 A 的 444 里再排掉 val-only 场景？不需要，val 场景本就不在训练集里）。
