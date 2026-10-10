# 渐进局部场景下的 T3SR
### Selective Text-to-3D Scene Retrieval under Partial Observation

面向具身/机器人场景的**文本→3D 场景检索**研究：当智能体只能沿真实传感器轨迹**逐步**看到场景时，
检索结果如何变化、错误由什么构成、以及**可靠性信号在部分观测下是否还可用**。

> 本仓库同时是完整的研究记录：`工作日志.md`（55 节，按日期）与 `docs/`（23 份专题报告）
> 记录了每一步的决定、踩过的坑与更正。**建议先读 `docs/` 再读代码。**

---

## 1. 主要结论（当前）

| # | 结论 | 关键数字（150-scene gallery，随机 R@1 = 0.67%） |
| --- | --- | --- |
| 1 | **覆盖率收益在前 ~40% 就吃完**：之后再多的覆盖几乎不涨 | 连续曲线（140 检查点，9%→85% 覆盖率）：R@1 2.5%（9%）→ 5.4%（35%）→ 5.9–6.5% 饱和（45–85%）；同点数随机区域 (8.6) ≈ 完整点云 (10.7) |
| 2 | **"看的是哪一块"才是**：轨迹观测远差于同覆盖率的随机区域 | stage20 vs rand20: **−3.87 [−6.60, −0.80]**（scene-cluster bootstrap） |
| 3 | **传感器噪声的代价在高覆盖才显现** | stage80 vs 同区域干净点: **−5.73 [−9.70, −1.60]** |
| 4 | **退化是主要现象、但原始错误多来自标注缺口** | 完整能对的 query 有 **74–84%** 在部分观测下失手；错误中 **76%** 属"query 与标注粒度不一致" |
| 5 | **低可见性下置信度失效** | Risk@50 从 full 的 86.5% 升到 stage20 的 **95.3%**（= 总体错误率），且"错得更自信" |
| 6 | **两类可靠性方法线均 No-Go** | unit-evidence（Probe A/B/C）与 prefix-trajectory（TARC）都无稳定增量，见 `docs/qes_no_go_decision.md`、`docs/tarc_pretest_result.md` |
| 7 | **benchmark 的文本侧极强（需谨慎解读 3D 数字）** | 纯文本 CLIP 留一法 R@1 **46.0%**，单条参考协议 16.7%，而 RoMa 复现为 **23.4%** |

Baseline 复现：RoMa（TMM 2025）T2P R@1 **30.8 ± 1.3**（论文 29.3）/ P2T 44.0（论文 42.0）。

## 2. 仓库结构

```
src/t3sr/          核心库：ScanNet 读取、voxel、partial 几何流水线、query 审计词典、unit probe
scripts/           全部可执行脚本（数据检查 / partial 导出 / 训练 / 评测 / 分析 / 发布前检查）
configs/           gallery 名单、stage 冻结配置、数据路径模板
tests/             18 个单元测试（pytest 风格，unittest 可直接跑）
third_party/       第三方代码（见 NOTICE）：openshape（Apache-2.0）、RoMa（**无 license，不随公开版发布**）
docs/              15 份专题报告 + 数据发布方案 + datasheet
outputs/           表、图、日志与派生统计（几何与原始文本不入库）
工作日志.md        按日期的完整研究记录（决定、踩坑、更正）
研究计划_..._v4_final/
                   研究计划（LaTeX 源码 + PDF）
```

## 3. 环境

```bash
# 纯 numpy / 分析脚本（本地主环境）
pip install numpy pandas scikit-learn pyyaml

# 涉及 torch 的部分（训练/推理）
pip install torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install torch-cluster -f https://data.pyg.org/whl/torch-2.8.0+cu128.html
pip install einops torch_redstone h5py nltk
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

实测硬件：单张 RTX 4090 / 4090D（24 GB）足够全部实验；单次训练显存峰值 3.8–5.5 GB。

## 4. Data & Reproduction

> **仓库不含任何 ScanNet 数据，也不含由其派生的几何。** 完整政策见
> `docs/data_release_scope.md`：ScanNet Terms of Use 第 1 条限制非商业研究用途，
> 第 3 条把"由 Database 派生的 3D 模型副本"纳入研究者责任，第 4 条允许向
> **先同意同一条款**的同事提供访问。

### 4.1 需要自备的数据

| 数据 | 来源 | 用途 |
| --- | --- | --- |
| ScanNet v2（`.sens`、`_vh_clean_2.ply`、segs、aggregation、官方 splits） | 官方获取流程 <http://www.scan-net.org/>（需签署 Terms of Use） | 真实轨迹与几何 |
| SceneDepict-3D2T（`3D_Text_Retrv_*_final_sorted.json`、`3D_Text_Retrv_grid_*.npy`、`*_pos_*.npy`） | RoMa 作者的 Google Drive（见其 README） | 描述文本与预提取特征 |
| RoMa 官方代码 | <https://github.com/Yangl1nFeng/RoMa>（**无 license，请自行 clone，勿转发**） | Baseline 1 复现 |
| OpenShape 权重 `openshape-pointbert-vitb32-rgb` | Hugging Face `OpenShape/openshape-pointbert-vitb32-rgb` | 学生编码器初始化 |

放置约定（`configs/data_paths.yaml`）：

```
data/
  scannet/raw/scans/<scene_id>/…        # .sens / _vh_clean_2.ply / .txt / .aggregation.json / segs
  scenedepict/…                         # 场景描述 JSON 与 grid 特征
  weights/…                             # OpenShape / CLIP 权重
  interim/  processed/                  # 由脚本生成
```

用 `python scripts/check_data.py` 做落地检查（行序对齐、split 隔离、特征形状）。

### 4.2 复现步骤（按顺序）

| 步骤 | 命令 | 预期耗时 |
| --- | --- | --- |
| 0 环境自检 | `python -m unittest discover -s tests` | 秒级 |
| 1 数据检查 | `python scripts/check_data.py` | 1 min |
| 2 **真实 partial 各 stage** | `python scripts/export_partial_stage_clouds.py --workers 3` | 150 场景 ≈ 3 min |
| 3 **因果检查点**（Δ=10 可用帧） | `python scripts/export_causal_checkpoints.py --workers 3` | ≈ 17 min |
| 4 仿真轨迹 partial（可选） | `python scripts/make_synthetic_partials.py --scenes-file configs/synth_scenes.txt --workers 3` | ≈ 5 min |
| 5 对照点云（同覆盖率随机区域 / 同区域干净点） | `python scripts/make_matched_random_region.py --workers 3` | ≈ 0.2 min |
| 6 RoMa baseline 复现 | `python scripts/prepare_roma_data.py --out <run_root>` → 见 `third_party/RoMa_port/PORTING_NOTES.md` 的训练命令 | 3 seed ≈ 1 h（GPU） |
| 7 学生编码器（蒸馏 + 域适配） | `python scripts/train_distill_point_encoder.py …` → `python scripts/train_b_partial_encoder.py …` | 各 ≈ 15–25 min（GPU） |
| 8 评测与 dump | `python scripts/eval_point_encoder_gallery.py …`、`python scripts/build_retrieval_dump.py …` | 各 1–3 min |
| 9 分析与统计 | `python scripts/analyze_observation_curve.py`、`scripts/ablation_stats_bootstrap.py`、`scripts/error_taxonomy.py`、`scripts/rq2_error_explained.py` | 各 <5 min（CPU） |

**确定性**：步骤 2/3 的导出是**位一致可复现**的（同一场景两次运行内容 SHA-256 相同），
随机下采样使用由 scene_id 派生的固定种子；采样步长、体素、覆盖率目标全部读自
`configs/partial_pipeline.yaml`。

### 4.3 论文表格 ↔ 脚本对应

| 论文元素 | 产出脚本 | 结果文件 |
| --- | --- | --- |
| 数据统计表 | `scripts/check_data.py`、`scripts/run_query_audit.py` | `outputs/tables/query_mapping_audit_public.csv` |
| 观测曲线（4 条件 × stage） | `scripts/build_retrieval_dump.py` + `scripts/analyze_observation_curve.py` | `outputs/tables/*_observation_curve.csv` |
| 连续可见性曲线（140 点，Δ=2；Δ=10 版本作复现对照） | `scripts/export_causal_checkpoints.py --interval 2` + `scripts/tarc_causal_pretest.py` | `outputs/distill/tarc_pretest_bp_v3b_d2.json`、`outputs/distill/tarc_pretest_*.json` |
| 主对照的显著性 | `scripts/ablation_stats_bootstrap.py` | `outputs/tables/*_bootstrap_stats.json` |
| 错误 taxonomy | `scripts/error_taxonomy.py` | `outputs/tables/*_error_taxonomy.json` |
| RQ2（长度受控回归） | `scripts/rq2_error_explained.py` | `outputs/tables/rq2_error_explained_*.json` |
| 基线表 | `scripts/eval_*.py`、`scripts/baseline_text_only_clip.py`、`scripts/baseline_grid_mean.py` | `outputs/tables/baseline_*.json` |
| 数据发布合规 | `scripts/make_public_audits.py`、`scripts/check_release_safety.py` | `outputs/tables/*_public.csv` |
| **论文主图 Fig.1–7** | `scripts/make_paper_figures.py` | `paper/figures/*.{pdf,png}` |
| **论文主表 Table 1–6** | `scripts/make_paper_tables.py` | `paper/tables/table*_*.{tex,csv}` |

两个出图/出表脚本都直接从 `outputs/` 的 dump 与 JSON 重算数字（不手工转录），
且不需要 GPU；`paper/tables/_combined_check.tex` 可一键做 LaTeX 语法自检。

## 5. 引用

（投稿后补充本工作；复现的 baseline 请引用）

```bibtex
@article{feng2025pointcloud,
  title={Pointcloud-text matching: Benchmark dataset and baseline},
  author={Feng, Yanglin and Qin, Yang and Peng, Dezhong and Zhu, Hongyuan and Peng, Xi and Hu, Peng},
  journal={IEEE Transactions on Multimedia}, year={2025}}
```

## 6. License 与数据条款

* **代码**：Apache-2.0（见 `LICENSE`），版权归 Wu Diwen / 北京理工大学。
* **派生的表格与文档**（`outputs/tables/*`、`docs/*`）：CC BY 4.0。
* **第三方**：见 `NOTICE`。其中 RoMa 上游**无 license**，因此本项目的公开版本
  **不包含** `third_party/RoMa/` 与 `third_party/RoMa_port/`，只提供获取与移植说明。
* **ScanNet 数据**：不随仓库发布；使用受其 Terms of Use 约束（非商业研究/教育用途）。
  由 `.sens`/mesh 派生的 partial 点云同样不发布，可由脚本在获得 ScanNet 访问后复现。
* **SceneDepict-3D2T**：文本与预提取特征从其原始发布获取；我们的审计表已去掉描述原文。
