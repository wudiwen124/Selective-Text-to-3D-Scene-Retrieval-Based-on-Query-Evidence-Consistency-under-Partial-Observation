# RoMa_port：官方 RoMa 代码的最小移植副本

上游：<https://github.com/Yangl1nFeng/RoMa>（paper: *PointCloud-Text Matching:
Benchmark Dataset and Baseline*, IEEE TMM 2025）。
本地原始快照保留在 `third_party/RoMa/`（**未改动**，用于随时 diff）。

## 为什么要复制一份

官方代码要求 `python 3.8.16 + torch 1.12.1`，我们本机和 AutoDL 实例是
`python 3.12 + torch 2.8`。官方代码里有若干**硬编码 `.cuda()` 和硬编码
batch_size=8**，在 torch 2.x + 设备无关的环境里会直接报错。为了让
「复现官方的数字」这件事可审计，我们：

* 把 `third_party/RoMa/BiGRU/`（Bi-GRU 分支）整棵拷过来；
* 只做下面列出的最小改动，每处都在源码里用 `PORT(2026-09-27)` 注释标出；
* 不复制 BERT 分支（需要额外下载 bert-base-uncased，且论文的 Bi-GRU 分支
  已经覆盖我们要的 baseline）。

选 Bi-GRU 分支还有一个原因：它的文本侧是**自训词表 + 随机初始化 GRU**，
不依赖任何外部预训练权重，最容易被完整复现。

## 改动清单（逐条）

| 文件 | 官方写法 | 我们的写法 | 原因 |
| --- | --- | --- | --- |
| `lib/loss.py` `CCL.__init__` | `torch.tensor(self.mask_2).cuda()` | 去掉 `.cuda()` | 构造 loss 时机器上可能没有 CUDA |
| `lib/loss.py` `CCL.forward` | `torch.eye(...,).cuda()`、`torch.arange(n).cuda()` | 用 `device=scores.device` | 同上，且跟随输入设备 |
| `lib/loss.py` `CCL.forward` `criterion` | `torch.eye(8)`（写死 batch=8） | `torch.eye(scores1.size(0))` | 跑非 8 的 batch 时会形状不匹配 |
| `lib/vse.py` `forward_emb` | `torch.Tensor(lengths).cuda()` | `torch.as_tensor(..., device=images.device)` | 上游漏了 cuda 可用性判断 |
| `lib/pos_encoder.py` `EncoderText.__init__` | `self.ts = 500. * torch.ones(8)` | `self.ts_len = 500` | 写死 batch=8 且是 float；`pack_padded_sequence` 需要长度张量 |
| `lib/pos_encoder.py` `EncoderText.forward` | `pack_padded_sequence(x_emb, self.ts, ...)` | 按 `x_emb.size(0)` 现造 long 张量 | 同上；语义不变（每条都按 500 计，即 GRU 跑满 padding，再用真实长度 mask） |
| `train.py` | 指标只进日志 | 额外写 `metrics.jsonl` | 纯附加记录，便于出表/出图 |

**没有改动**：数据集读法（`../data/3D_Text_Retrv_*.npy`）、词表、评测协议
（`eval_div=10`、`i2t`/`t2i`）、损失函数数学形式、优化器与学习率表。

## 目录约定

官方把数据路径写死成 `../data/...`，所以运行目录必须是

```
<run_root>/
  data/     # 3D_Text_Retrv_grid_{train,val}.npy / _pos_*.npy / _*_final_sorted.json
  vocab/    # my_data_vocab.json
  BiGRU/    # 本目录
```

用 `python scripts/prepare_roma_data.py --out <run_root>` 生成 `data/` 和
`vocab/`。

## 官方超参（`sh/train_GRU_our_data.sh`）

```bash
cd BiGRU
python3 train.py --data_path ../data/our_data --data_name our_data --vocab_path ../vocab/ \
  --logger_name runs/our_data_butd_ESAregion_bigru/log --model_name runs/our_data_butd_ESAregion_bigru \
  --num_epochs=45 --lr_update=20 --learning_rate=.0003 --workers 10 --log_step 200 \
  --embed_size 1024 --vse_mean_warmup_epochs 3 --batch_size 8 --hardnum 2 --max_violation
```

## 论文里要对比的目标数字（SceneDepict-3D2T，Table I / Fig. results_2.png）

| 分支 | Point cloud→Text (R@1/R@5/R@10) | Text→Point cloud (R@1/R@5/R@10) |
| --- | --- | --- |
| VSE（最简基线） | 9.9 / 35.5 / 47.5 | 11.1 / 35.5 / 48.6 |
| **RoMa Bi-GRU** | **42.0 / 73.0 / 84.4** | **29.3 / 68.9 / 82.1** |
| RoMa BERT | 44.1 / 70.9 / 82.9 | 32.5 / 71.0 / 82.8 |
