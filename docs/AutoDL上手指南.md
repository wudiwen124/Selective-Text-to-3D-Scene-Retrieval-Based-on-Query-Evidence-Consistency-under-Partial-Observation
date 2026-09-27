# AutoDL 上手指南（B_full 训练）

前置：本地已准备好上传包 `D:\25328\t3sr_upload.zip`（约 210 MB）。

包里**不含 mesh**：点云已预采样成 `cloud_cache.npz`（88 MB，每场景 4 个变体），
比上传 4.19 GB 的 mesh 小 48 倍。

## 0. 上传前先确认余额

实例显示「**余额不足 24 小时**」。按 ¥1.88/h 算余额不到 ¥45，而 B_full 训练 +
后续 Probe 实验估计需要 20–30 小时。**先充值**，否则可能在训练中途被停机。

## 1. 上传

在本地 Windows PowerShell 里跑。端口和主机用实例页面「SSH 登录指令」里的值
（形如 `ssh -p 12345 root@region-xx.autodl.com`），注意 `scp` 的端口参数是**大写 -P**：

```text
scp -P <端口> D:\25328\t3sr_upload.zip root@<主机>:/root/
```

如果 `scp` 太慢，直接用控制台的 JupyterLab 拖拽上传，走同一台机器通常更快。

## 2. 解包与环境

```bash
cd /root
unzip -q t3sr_upload.zip -d t3sr
cd t3sr
pip install -q einops torch_redstone
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
pip install -q einops torch_redstone
```

`einops` 和 `torch_redstone` 必须手动装：我 vendored 的 OpenShape 点云塔依赖它们，
而基础镜像不带。

数据放数据盘（系统盘只有几十 GB）：

```bash
mkdir -p /root/autodl-tmp/t3sr/interim
mv /root/t3sr/data/interim/* /root/autodl-tmp/t3sr/interim/
rmdir /root/t3sr/data/interim
ln -s /root/autodl-tmp/t3sr/interim /root/t3sr/data/interim
```

## 3. 短冒烟（先别开长训练）

```bash
cd /root/t3sr
python scripts/train_b_full.py --backend openshape --tag gpu_smoke \
    --epochs 2 --batch-size 8 --limit-scenes 16 \
    --clouds-file data/interim/cloud_cache.npz
```

四条要确认：

1. `PointBERT 骨干逐键匹配 True（missing 0 / unexpected 0）`
2. 没有 CUDA OOM
3. 每 epoch 的**真实耗时**——用它来定正式训练的 batch 与 epoch
4. 另开终端看 `nvidia-smi`，记下显存占用

## 4. 正式训练

按冒烟实测的吞吐调 batch：显存只用了几 GB 就把 batch 拉到 64–128；
接近 24 GB 就保持 32。

```bash
cd /root/t3sr
nohup python scripts/train_b_full.py --backend openshape --tag b_full_main \
    --epochs 100 --batch-size 64 \
    --clouds-file data/interim/cloud_cache.npz \
    > /root/autodl-tmp/train_main.log 2>&1 &
tail -f /root/autodl-tmp/train_main.log
```

产物：`outputs/tables/b_full_b_full_main_metrics.csv`、`outputs/logs/b_full_b_full_main.json`、
`data/processed/b_full_b_full_main.pt`。

## 5. 训完立刻看两个数

**第一，full-scene 验证集 R@1（Backbone Gate）。** 141 个候选场景下随机水平是
0.007；远高于它才算"正常可用的检索模型"，接近随机就先修训练再往下。

**第二，Probe C。** 这是 QES 方法线的生死点，目前所有弱表示（含真 B_zero 与
训练过的 reference）都停在 0.49–0.54。

要把 Probe 跑在 B_full 自己的点云特征上（而不是 SceneDepict 发布的 grid 特征），
需要先把 gallery 场景过一遍 B_full 编码并缓存——GPU 上几秒钟的事，但**脚本还没写，
这是上机后第一个要补的小工具**。

## 6. 省钱与防翻车

- **训完立刻关机**，按量计费挂着也扣钱。
- 长训练建议设个「定时关机」当兜底。
- 日志和检查点都写 `/root/autodl-tmp`（数据盘），别写系统盘。
- 实例**关机 15 天后释放**；要隔几天回来，先把检查点下载回本地。
- 脚本没有断点续训逻辑，要么一次跑完，要么把 epoch 拆成几批。

## 7. 包里有什么

| 内容 | 体积 | 用途 |
| --- | ---: | --- |
| `src/` `scripts/` `third_party/openshape/` `configs/` `tests/` | ~5 MB | 全部代码 |
| `data/interim/cloud_cache.npz` | 88 MB | 预采样点云（705 场景 × 4 变体 × 2048 点 × xyz+rgb） |
| `data/interim/caption_features.npz` | 15 MB | 7050 条 SceneDepict 描述的 CLIP 文本特征 |
| `data/interim/clip_text_embeddings.npz` | 5.5 MB | 304 个 object unit × 4 模板的 CLIP 文本特征 |
| `data/weights/openshape-pointbert-vitb32-rgb/model.pt` | 101 MB | B_full 点云塔的初始化权重 |

**不含**：CLIP 权重（577 MB，文本特征已预算好）、ScanNet mesh（4.19 GB，已换成
点云缓存）、`.sens`（100 GB，partial 流水线在本地已跑完）。

---

## 8. 换卡 / 换实例重建清单（2026-09-27 补充）

**结论：换别的显卡基本没代价。** 当前主线（RoMa 复现 + 蒸馏点云编码器 + B_partial 域适配）
只用 pip 装的东西，实测单次训练显存峰值 **3.8–5.5 GB**（两任务并发 15.7 GB），
所以**任何 ≥12 GB 显存的卡都够**（4090/4090D/A5000/3090/3080Ti…）。

### 8.1 只换卡（关机后原机开机，只是型号不同）——什么都不用做

* PyTorch 是 `2.8.0+cu128` 的 pip 轮子，通常自带多架构 kernel，3090/4090/A5000/A100 可直接跑；
* 主线唯一依赖的 CUDA 扩展是 **`torch_cluster 1.6.3+pt28cu128`（pip 轮子）**，同样跨架构；
* ⚠️ **避开 V100（sm_70）**：cu128 轮子一般不带它的 kernel；
* 路径 2（PointNeXt / `torch-pointcloud`）另外用到**本机编译**的
  `pointnet2_cuda` / `pointops`，换架构可能需要重编（`nvcc` 在 `/usr/local/cuda-12.8/bin/`）；
  **但当前主线不需要它们**。

### 8.2 换新实例（原盘不跟过来）——约 30 分钟

1. 租实例：镜像选 PyTorch 2.4+ / CUDA 12.x，**显存 ≥12 GB**；
2. `pip install -q numpy pandas h5py scikit-learn pyyaml einops torch_redstone nltk`
   （`nltk` 的 punkt/punkt_tab 走 `ghproxy.net` 镜像，见 `docs/grid_feature_provenance.md` §7）；
   `torch_cluster` 按官网索引装 `+pt28cu128` 版本；
3. 传工程：`scp -P <端口> -r <本地工程> root@<主机>:/root/t3sr`（或 clone 仓库后 checkout）；
4. 传数据（都能从本地重建/备份里拿）：
   * `outputs/roma_repro/bundle/{data,vocab}` → `/root/roma_run/`（1.2 GB，float32 grid 特征 + 文本 + 词表）
   * `data/interim/cloud_cache.npz`（88 MB）、`data/processed/synth_partials/`（100 MB）、
     `data/processed/partial_clouds/`（12 MB）、`configs/`
   * `data/weights/openshape-pointbert-vitb32-rgb/model.pt`（96 MB）
5. 传模型权重：`outputs/distill/ckpts/`（595 MB，444 教师 3 seed + 各学生）
   → `/root/distill/` 与 `/root/roma_sub/sub444_clean/runs/sub444_clean/`；
6. 冒烟：`python scripts/eval_roma_gallery.py --gallery proto150 ...`（几秒出表即环境正确）。

### 8.3 换卡后第一件该做的事

用 `scripts/eval_roma_gallery.py`（教师）与 `scripts/eval_point_encoder_gallery.py`（学生）
在 150-gallery 上各跑一次，对照 `docs/distill_point_encoder_verdict.md` §6.3 的表：
数字一致 → 环境没问题，继续；不一致 → 先查 torch / 扩展版本，别急着开新训练。
