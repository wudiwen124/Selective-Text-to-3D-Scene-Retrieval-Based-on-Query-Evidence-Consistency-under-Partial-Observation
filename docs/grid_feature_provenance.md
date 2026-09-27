# grid 特征来源调查 + RoMa 复现可行性判断（2026-09-27）

这份文档回答两个问题：**SceneDepict 发布的 grid 特征到底是什么、能不能审计**；
以及**在这个答案下，我们还有哪些路可走**。所有结论都能追溯到具体文件或实测数字。

## 0. 结论速览

| 问题 | 答案 | 依据 |
| --- | --- | --- |
| grid 特征是什么模型提的？ | **DGCNN**，提取的是 **patch-level 特征** | RoMa 论文正文（arXiv 2403.19386）v1 §6.1 与 v3 §VI.A 都写明 |
| 提取代码/权重发布了吗？ | **没有**，只发布了特征本身 | 官方仓库文件树 + Google Drive 目录清单 |
| 我们能自己重算吗？ | **不能**（没有权重、没有采样规则、没披露训练数据） | 同上 + 下方 §3 的 pos 实测 |
| 能复现 RoMa 的数字吗？ | **能，且不需要提取器** | RoMa 的点云塔只吃发布好的 200×1024 token（`lib/pos_encoder.py`） |
| 能拿 grid 特征做我们的 partial 实验吗？ | **不能** | 部分点云没有对应特征；必须自训一个点云编码器 |
| grid 特征还有用吗？ | **有**：当作"完整场景教师信号"（蒸馏严格走变体 a） | 见 §5 |

## 1. 证据链

### 1.1 论文正文（决定性）

arXiv 2403.19386 两个版本里，方法/实验章节都只给了一句话说明点云侧怎么来的：

* v3（TMM 2025 版）§VI.A *Experimental Settings*：

  > "For point-cloud data processing, we adopt the widely used **DGCNN** [46] to
  > obtain **patch-level features**."

* v1（2024-03 版）§6.1：

  > "For data processing, without loss of generality, we adopt the widely used
  > **DGCNN** [41] to obtain patch-level features for point clouds and employ both
  > Bi-GRU [10] and BERT [14] to acquire word-level features for the texts."

全文**再没有**第二处提到提取器：用什么权重、在哪份数据上训的、200 个 patch 怎么切的、
为什么逐 token L2 归一化——全部没有。

### 1.2 官方仓库没有预处理代码

`https://github.com/Yangl1nFeng/RoMa` 的完整文件树只有：

```
BERT/{train.py, arguments.py, lib/**, sh/**}
BiGRU/{train.py, arguments.py, lib/**, sh/**}
vocab/  imgs/  data/datafiles_put_into_this_dir  README.md
```

没有任何 `preprocess/`、`extract/`、`dgcnn*`。也就是说**训练侧代码齐全，特征侧代码缺席**。
（本地快照：`third_party/RoMa/`，未改动。）

### 1.3 README 里的下载链接是空的

README 原文有两处半个链接：

> "the pre-extracted grid feature we used could be found in )"
> "the new generated text data and existing text data could be found in ."

括号里是空的。真正可用的只有 Google Drive 文件夹
`18QE38xkDeuvgshaH1yiwbnHat7qEktzW`，其清单为：

| 文件 | 用途 |
| --- | --- |
| `3D_Text_Retrv_grid_{train,val}.npy` / `..._pos_{train,val}.npy` / `..._final_sorted.json` | SceneDepict-3D2T（我们用的） |
| `pt2vec_200_random_{train,val}.npy` / `..._pos_...` | ScanRefer / Nr3D 用，**200 个随机点** |
| `3d_llm_grid_{train,val}.npy` / `3d_llm_pos_...` | 3D-LLM-Scene 用，**grid 采样** |
| `scanrefer_*.jsonl` / `nr3d_*.jsonl` / `3d_llm_*_sorted.json` | 各数据集文本 |

**没有提取器权重、没有配置文件。** 命名也说明问题：同一个提取器，
两套 200 点的采样方式（`random` vs `grid`），所以"grid"指的是**采点方式**，不是模型。

### 1.4 本地文件指纹（实测）

用 `scripts/check_roma_data.py` 在我们下载到的文件上实测：

* shape：`grid (564, 200, 1024)` / `(141, 200, 1024)`，`pos (N, 200, 3)`，官方是 float64；
* **每个 token 的 L2 范数严格等于 1.0000**（min = max = 1.0000）；
* 1024 维恰好等于 `dgcnn.pytorch` 分割版里 5 层 EdgeConv 特征拼接维度
  `64 + 64 + 128 + 256 + 512 = 1024`，与论文自述的 DGCNN 吻合；
* 200 个 token 是固定尺寸（官方代码里 `SharedConv1d(kernel_size=1024)`、
  `self.ts = 500.` 之类都是写死的）。

## 2. 我们必须承认的未知数（写论文时要写）

**DGCNN 用什么权重、在哪份数据上训的，论文没写，也无法审计。** 三种可能：

| 情形 | 后果 |
| --- | --- |
| (a) 合成物体分类（ModelNet40/ShapeNet 等）预训练后直接当特征器 | 没有 ScanNet 污染。**最可能**，因为这是社区最常见的用法 |
| (b) 在 ScanNet 上做过分割/检测训练 | train 场景被"见过"，但 ScanNet v2 train/val 不重叠 → **val 数字基本干净**，只是 train/val gap 被放大 |
| (c) 在包含 val 的全量数据上训过 | val 数字被高估，我们和它的比较都不成立 |

**无法排除 (c)**，所以：

* 引用 RoMa 的 29.3 / 42.0 时，必须注明"其特征提取器的训练数据与权重未披露"；
* 这属于"数据链上限"的证据强度问题，建议写进 limitation / threats to validity；
* 我们的**主实验不能依赖 grid 特征**（原因见 §4），所以这个不确定性只影响 baseline 的可比性，
  不影响我们自己的方法链。

## 3. `pos` 文件的实测异常（避免以后踩坑）

`pos` 理论上是那 200 个 token 的坐标（官方只取前两维做正弦位置编码）。实测它**不是场景点云坐标的子采样**：

* scene0011_00 的房间 mesh bbox = **5.84 × 8.25 × 2.62 m**；
  而 `pos` 第 0 行的 200 个点只跨越 **1.15 × 1.12 × 1.73 m**，且 z 最小值恰好是 0.000；
* 141 个 val 里，`pos` 行的尺寸签名（按最大边归一化后排序）均值是 `(1, 0.75, 0.65)`，
  房间 mesh 是 `(1, 0.81, 0.42)`：**房间永远是 z 最扁（层高 2.4 m），而 pos 是 z 最高**，
  任何等比缩放 + 坐标轴置换都对不上；
* 反过来，把 `pos` 第 0 行平移到 scene0011_00 的房间里做 5 cm 体素表面命中率搜索：
  随机点基准 **10.2%**，最优平移 (dx=5.04, dy=2.92, dz=0.05) 下命中率 **66.5%**——
  明显高于随机，但远达不到"就是表面采样"应有的 ~100%。

**解读（保守）**：`pos` 的坐标与对应房间的几何是相关的，但它是**局部/规范化后的坐标**，
尺度只有房间的一小部分。可能来自 patch 局部坐标系，或来自与 `vh_clean_2` 网格不同的
重建（例如深度融合点云）再做裁剪。**论文没有说明，我们无法复原。**

**对我们的影响**：

1. 不影响复现 RoMa —— 官方代码怎么用 `pos`，我们就怎么用；
2. 但进一步确认了 §0 那条结论：**grid 特征不可重算**，因为连采样点在哪都复原不出来。

## 4. 为什么 grid 特征不能用在我们的 partial 实验里

我们的课题是"部分观测下的检索"：推理时只能看到轨迹前若干 stage 的点云。
而 grid 特征是**一次性的、针对完整场景发布的 200×1024 向量**：

* 没有提取器 → 给定"部分点云"也算不出对应特征；
* 采样规则未知（§3）→ 即使我们自己训一个 DGCNN，也复现不出同一套 token。

所以 grid 特征在我们这条线上只能有两种角色：

1. **完整场景参照**（已经有：R@1 0.116，16× 随机）；
2. **完整场景教师**（蒸馏，见 §5）。

需要"能编码任意点云（含部分点云）"的能力，只能**自己训一个点云编码器**。

## 5. 由此得到的三条路（按推荐度）

### 路 A：复现 RoMa 作为 Baseline 1（正在做，可行）

理由：RoMa 的"点云塔" `EncoderImageAggr` 的输入就是发布的 `(200, 1024)` token，
它自己只做 MLP/FC 残差 → 加 2D 正弦位置编码 → 双注意力聚合 → L2 归一化。
**不需要 DGCNN，也不需要原始点云。** 代码 + 特征 + 文本 + 词表我们都有。

移植只做了设备/尺寸相关的最小改动，逐条记录在
`third_party/RoMa_port/PORTING_NOTES.md`；目标数字（同表）：

| 分支 | Point cloud→Text R@1/R@5/R@10 | Text→Point cloud R@1/R@5/R@10 |
| --- | --- | --- |
| VSE（最简基线） | 9.9 / 35.5 / 47.5 | 11.1 / 35.5 / 48.6 |
| **RoMa Bi-GRU** | **42.0 / 73.0 / 84.4** | **29.3 / 68.9 / 82.1** |
| RoMa BERT | 44.1 / 70.9 / 82.9 | 32.5 / 71.0 / 82.8 |

意义：把"数据链上限"从我们 harness 的 11.6 抬到 ~29–42，之后的 partial 退化曲线才有参照物。

### 路 B：自训一个可编码部分点云的编码器（本课题的正路）

用 DGCNN 或 PointNeXt/Point Transformer 类骨干，**自己**在训练集上训一个
"patch encoder + 聚合 + 文本"模型：

* 训练时用完整场景（离线训练 → 部分观测部署，这个偏移正是我们研究的对象）；
* 目标可以是普通对比学习，也可以**蒸馏** grid 特征（严格按变体 a：输入完整点云、
  目标完整场景特征；**绝不能**用 partial 点云去拟合完整场景特征，那是计划明令禁止的泄漏）。

这条路顺带解决了"OpenShape PointBERT 是物体级预训练、域不匹配"的问题。

### 路 C：放弃场景侧自训，改做分析型论文

如果路 B 在预算内做不到，就把"部分观测下的可靠性/选择性预测"作为主线，
点云侧沿用现成表示，收窄贡献。风险最高，留作 fallback。

## 6. 复现清单（本次实际用到的东西）

| 文件 | 作用 |
| --- | --- |
| `third_party/RoMa/` | 官方代码快照（**未改动**，用于 diff） |
| `third_party/RoMa_port/` | 移植副本（Bi-GRU 分支）+ `PORTING_NOTES.md` 逐条改动说明 + `my_data_vocab.json` |
| `scripts/prepare_roma_data.py` | 把项目数据摆成官方要求的 `<root>/{data,vocab}` 布局 |
| `scripts/check_roma_data.py` | 训练前体检：行序对齐、token 归一化、分词长度 ≤500、词表覆盖率 |
| `outputs/roma_repro/` | 生成的运行目录/日志（已 gitignore） |

体检结果（2026-09-27）：grid/pos/json 行序一致；token 范数 1.0000；
最长描述 456 token（< 500，安全）；官方词表覆盖我们文本的 **99.0–99.1%**
（最高频 OOV 是 `correct / choose / chosen / selected` 这类选择题式措辞）。

## 7. 重跑命令（本地 → 云端）

```powershell
# 1) 本地：摆数据（float32 化，约 577 MB）+ 体检
python scripts/prepare_roma_data.py --out outputs/roma_repro/bundle
python scripts/check_roma_data.py --root outputs/roma_repro/bundle

# 2) 上传（特征本地留一份，云端可反复重跑）
scp -P 20981 -r outputs/roma_repro/bundle/data  root@<host>:/root/roma_run/
scp -P 20981 -r outputs/roma_repro/bundle/vocab root@<host>:/root/roma_run/
scp -P 20981 -r third_party/RoMa_port/BiGRU    root@<host>:/root/roma_run/

# 3) 云端：官方超参训练（nltk 的 punkt/punkt_tab 必须先装好）
cd /root/roma_run/BiGRU
CUDA_VISIBLE_DEVICES=0 python train.py --data_path ../data/our_data \
  --data_name our_data --vocab_path ../vocab/ \
  --logger_name ../runs/roma_bigru/log --model_name ../runs/roma_bigru \
  --num_epochs=45 --lr_update=20 --learning_rate=.0003 --workers 8 --log_step 200 \
  --embed_size 1024 --vse_mean_warmup_epochs 3 --batch_size 8 --hardnum 2 --max_violation

# 4) 取数：每个 epoch 的指标落在 runs/<tag>/metrics.jsonl，最终权重在 checkpoint_*.pth / model_best.pth
```

实例环境注意事项（踩过的坑）：`google drive` 不可达（特征只能本地上传）；
`nltk` 的 `punkt`/`punkt_tab` 走 `https://ghproxy.net/https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/...`
镜像下载后解压到 `~/nltk_data/tokenizers/`；实例上 `python` 要写全路径
`/root/miniconda3/bin/python`。
