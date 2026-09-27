# RoMa (Bi-GRU) 复现报告 —— Baseline 1

日期：2026-09-27 ｜ 代码：`third_party/RoMa_port/`（官方 Bi-GRU 分支，改动见 `PORTING_NOTES.md`）
｜ 数据：SceneDepict-3D2T val（141 场景 / 1410 条描述，gallery = 141）

## 1. 结论

**复现成功。** 三个独立种子（官方超参，45 epoch）在 Text→Point cloud 上平均
**R@1 = 30.8 ± 1.3 / R@5 = 69.5 ± 0.8 / R@10 = 81.7 ± 0.7**，
与论文报告的 **29.3 / 68.9 / 82.1** 逐项相差 ≤ 1.5 个点。

这条 baseline 的意义：本项目此前的"最好成绩"是自己 harness 的 T2P R@1 = 11.6，
已经确认只相当于论文里最简基线 **VSE（11.1）** 的水平。现在数据链上限被抬到
**~31（偏差 1.5 点以内）**，partial 退化曲线才有真正的参照物。

## 2. 主结果

### 2.1 与论文逐项对比（val，%）

| 指标 | 论文 RoMa Bi-GRU | 本次复现（final epoch，3 seed 均值 ± SD） | 差 |
| --- | ---: | ---: | ---: |
| Point cloud→Text R@1 | 42.0 | **44.0 ± 3.0** | +2.0 |
| Point cloud→Text R@5 | 73.0 | 71.6 ± 1.7 | −1.4 |
| Point cloud→Text R@10 | 84.4 | 83.9 ± 0.3 | −0.5 |
| Text→Point cloud R@1 | 29.3 | **30.8 ± 1.3** | +1.5 |
| Text→Point cloud R@5 | 68.9 | 69.5 ± 0.8 | +0.6 |
| Text→Point cloud R@10 | 82.1 | 81.7 ± 0.7 | −0.4 |

参照：论文里最简基线 VSE 是 P2T 9.9/35.5/47.5、T2P 11.1/35.5/48.6。
我们自己的 harness（冻结 grid 特征 + 均值池化 + CLIP 文本 MLP）是 T2P 11.6/37.2/53.8
——**正好在 VSE 档位**，说明差距来自模型（DAP 聚合 + 训练过的文本编码器 + RNCL），
不是我们的数据处理。

### 2.2 三个种子逐次

| run | final epoch | P2T R@1/R@5/R@10 | T2P R@1/R@5/R@10 |
| --- | ---: | --- | --- |
| `roma_bigru_ourdata` | 44 | 46.1 / 71.6 / 84.4 | 31.8 / 68.6 / 81.9 |
| `roma_bigru_seed2` | 44 | 46.1 / 73.8 / 83.7 | 31.6 / 69.4 / 80.9 |
| `roma_bigru_seed3` | 44 | 39.7 / 69.5 / 83.7 | 28.9 / 70.6 / 82.4 |
| **均值 ± SD** | 44 | **44.0 ± 3.0 / 71.6 ± 1.7 / 83.9 ± 0.3** | **30.8 ± 1.3 / 69.5 ± 0.8 / 81.7 ± 0.7** |

按官方 `model_best.pth` 的选择准则（P2T R@1+R@5+R@10 最大）取 checkpoint：
P2T **46.6 ± 1.3 / 74.7 ± 0.9 / 83.0 ± 0.6**，T2P **31.5 ± 1.3 / 70.9 ± 0.7 / 82.1 ± 1.0**
（epoch 分别落在 23 / 42 / 26）。
注意：该准则在 val 上选模型，属于**乐观估计**，引用时与 final-epoch 数字并列写清楚。

### 2.3 训练轨迹（3 seed 平均 R@1，%）

| epoch | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 44 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text→Point cloud | 12.5 | 26.7 | 29.2 | 30.3 | 30.8 | 31.3 | 31.0 | 30.6 | 30.8 | 30.8 |
| Point cloud→Text | 17.5 | 37.6 | 39.7 | 41.8 | 42.1 | 43.7 | 43.7 | 44.2 | 42.8 | 44.0 |

第 5 个 epoch 就摸到 ~27，`lr_update=20`（第 20 epoch 学习率 ×0.1）之后再涨约 1 个点后进入平台。
说明这个 baseline 收敛很快、对种子不敏感——后面做 partial 实验时预算可控。

## 3. 复现保真度说明（写论文时按这段口径）

1. **数据完全一致**：官方 Google Drive 发布的 grid/pos/npy 与 `*_final_sorted.json` 原样使用；
   唯一处理是把 float64 落成 float32（官方训练第一步 `torch.Tensor(image)` 本来就会转
   float32，数学等价）。
2. **代码只做设备/尺寸适配**：`.cuda()` 硬编码、`torch.eye(8)` 写死 batch、`self.ts=500*ones(8)`
   三处，逐条记录在 `third_party/RoMa_port/PORTING_NOTES.md`，其余（数据读法、词表、
   评测协议 `eval_div=10` 与 `i2t`/`t2i`、CCL 损失、AdamW、学习率表）与上游一致。
3. **超参与官方 sh 脚本一致**：45 epoch、lr 3e-4、batch 8、embed 1024、`--hardnum 2`、
   `--vse_mean_warmup_epochs 3 --max_violation`。
4. **差异**：论文数字是 10 次运行平均（arXiv v1 §6.1），我们是 3 次；官方一版是
   RTX 3090，我们是 RTX 4090D。都没有设随机种子（与上游一致）。
5. **必须写进 limitation 的外在不确定性**：grid 特征的提取器（DGCNN）训练数据与权重
   未披露（见 `docs/grid_feature_provenance.md` §2），无法排除 val 污染。

## 4. 产物与复现入口

| 路径 | 内容 |
| --- | --- |
| `third_party/RoMa_port/` | 可运行的移植代码（Bi-GRU 分支）+ 改动说明 |
| `scripts/prepare_roma_data.py` / `check_roma_data.py` | 数据摆放 + 训练前体检（行序 / token 范数 / 分词长度 / 词表覆盖） |
| `outputs/roma_repro/runs/<tag>/metrics.jsonl` | 逐 epoch 的 P2T/T2P R@1/R@5/R@10/R@30（已 gitignore） |
| `outputs/roma_repro/runs/<tag>/model_best.pth` | 官方准则选出的最优 checkpoint（51.6 MB/个），可直接复用其文本编码器与 DAP |
| `outputs/roma_repro/runs/<tag>.log` | 原始训练日志 |
| 云端 `/root/roma_run/runs/` | 另有每 epoch 的 `checkpoint_*.pth`（每个 run 2.3 GB，共 ~7 GB），实例空闲时可清理 |

## 5. 这一步之后的位置

* 计划里的 **Baseline 1（RoMa full-scene）已交付**：T2P R@1 ≈ 31，作为
  "完整观测下的上限参考"。
* 但它**不能直接跑 partial**：其点云塔吃的是发布好的 (200,1024) 冻结 token，
  部分点云无从产生（`docs/grid_feature_provenance.md` §4）。
* 因此下一步是 **path B**：自训一个能编码任意点云的编码器（DGCNN/PointNeXt 类
  patch encoder + 同样的 DAP/文本侧），训练时用完整场景（或蒸馏 grid 特征，
  严格走变体 a），推理时喂部分点云 —— 这才是"渐进局部场景"主线真正需要的模型。
