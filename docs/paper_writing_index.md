# 正文写作入口索引（写作前工作总收尾）

用途：写作时不必翻 JSON——每个论文元素都在这里指向**唯一来源**。
本文件同时是**数字冻结声明**：B0 之后的数字冻结在统一评测 dump
`outputs/distill/dump_unified_{v3b,bpartial_a}.npz`（每模型固定编码器种子的一次评测）
`208ec5d`+本次提交上，不再变动；若因新增实验需要改动，必须同步更新对应来源文件与本表，
并重跑 `scripts/check_paper_numbers.py`。

## 0. 论文定位与标题候选

定位：**benchmark / diagnostic**（评测协议 + 失败分析），不是新方法论文。

**目标期刊（2026-10-11 定）：Multimedia Tools and Applications（Springer，CCF-C）**

* 格式：Springer Nature LaTeX 模板（`sn-jnl.cls`，单栏 10 pt）+ 编号制参考文献
  （`sn-mathphys-num.bst`，正文方括号 `[1]`，条目带 DOI 链接）；
* 投稿要求：**单个 .tex 文件**（不能拆多个 `\input`）→ 由
  `scripts/build_submission.py` 生成 `paper/submission/mtap_manuscript.tex`；
* 无页数上限；标题最多三级、十进制编号；必须包含 Statements and Declarations；
* 结构：正文 6 图 5 表（Fig. 1–6 / Table 1–5），支撑材料进三个附录
  （A 旧分解案例；B 支撑统计 Table B1–B8 + Fig. B1；C 失败探索 Table C1）。

标题候选：
1. **当前采用**：*Beyond Random Dropout: Evaluating Text-to-3D Scene Retrieval
   under Real Scan Trajectories*（scope 型标题，由剂量-反应数据支撑）
2. *It Is Which Part You See, Not How Much: Diagnosing Partial-Observation
   Text-to-3D Scene Retrieval*（结论型，保留为备选）
3. *Coverage Saturates Early: A Trajectory-Derived Protocol and Failure Analysis
   for Text-to-3D Scene Retrieval*
4. *What the Trajectory Misses: Diagnosing Partial-Observation Text-to-3D Scene Retrieval*

> ⚠️ 原标题候选 *"Coverage Is Not the Bottleneck"* / *"Seeing More Does Not Help"*
> **已被 Δ=2 的连续曲线否证**（9%→35% 覆盖率时 R@1 从 2.5 涨到 5.4），
> 不再可用。当前准确的说法是"覆盖率的收益在前 ~40% 吃完"。

## 1. 章节 → 来源映射

| 章节 | 内容要点 | 来源文档 | 图表 |
| --- | --- | --- | --- |
| §1 Introduction | gap：partial 检索从不控制"观测过程"；RQ1–RQ3；running example（同 2048 点、不同观测方式） | `docs/observation_curve_and_risk.md` §2、`docs/stats_taxonomy_baselines.md` §3 | **Fig.1** running example；**Table 1** 与 ≥5 个 benchmark 的对比 |
| §2 Task & Design goals | 任务定义、G1 可审计 / G2 隔离 / G3 因果 / G4 可控对照 | `研究计划…v4_final` §任务定义、`docs/datasheet.md` | — |
| §3 Protocol & Construction | 数据链、gallery 选择、query 审计、stage 冻结、**泄漏发现与修复**、因果检查点 | `docs/pipeline_notes.md`、`docs/gallery_split_alignment.md`、`docs/stage_definition_freeze.md`、`docs/datasheet.md` | **Fig.2** 流水线；**Table 2** 数据统计 |
| §4 Models & references | RoMa 复现、学生编码器、岭回归探针、文本基线（含协议差异） | `docs/roma_reproduction.md`、`docs/distill_point_encoder_verdict.md`、`docs/stats_taxonomy_baselines.md` §3 | **Table 3** 完整基线表 |
| §5 Diagnosis（RQ1/RQ2） | 四条件曲线 + 连续曲线 + 噪声/区域分解 + 显著性 + RQ2 回归 | `docs/observation_curve_and_risk.md`、`docs/rq2_analysis.md`、`docs/stats_taxonomy_baselines.md` §1 | **Fig.3** 曲线；**Fig.4** 分解；**Fig.5** 连续曲线；**Table 4** 显著性；**Table 5** RQ2 |
| §8 Can reliability be recovered? | 条件风险（正文）+ 两个可靠性家族失败的摘要；细节进附录 C | `docs/qes_no_go_decision.md`、`docs/tarc_pretest_result.md`、`docs/stats_taxonomy_baselines.md` §2 | **Fig. 6** risk-coverage；**Table C1**（附录 C）探针与 TARC |
| 附录 A | 被推翻的旧分解（未匹配对照）作为"未匹配对照会误导"的案例 | `docs/revision_plan_round3.md` §1.2 | **Fig. A1** |
| 附录 B | 支撑统计：多重比较 / 可靠性参照 / V_q / RQ2 稳健性 / 区域与深度对照 / 标签上界 / 区域对照核查 | 见 §2 各行来源 | **Table B1–B8**、**Fig. B1** |
| 附录 C | 失败探索的完整结果（Probe A/B/C、TARC、oracle 泄漏） | `docs/qes_no_go_decision.md`、`docs/tarc_pretest_result.md` | **Table C1** |
| §7 Discussion & limitations | 覆盖率不是瓶颈；标注缺口主导；文本侧可恢复性；弱骨干的可解读范围 | `docs/datasheet.md` §2.6、`docs/tarc_review.md` P1 | — |
| Related work | T3SR、partial 3D retrieval、noisy correspondence、selective prediction | `研究计划…v4_final` §相关工作 | Table 1 可放此处 |

## 2. 数字冻结表（写正文时照抄）

### 2.1 协议与数据

| 数字 | 值 | 来源 |
| --- | --- | --- |
| gallery / query / usable | 150 / 1500 / **367 (24.5%)** | `outputs/tables/query_mapping_audit_public.csv` |
| $\lvert C_{\rm ann}\rvert$ 中位 / $\ge2$ 条数 | 2 / **202–211** | 同上 |
| MapRate | **99.9%** | `docs/pipeline_notes.md` §7.3 |
| near-miss 占比 | **44.9%** | `docs/manual_audit_200.md` |
| 因果检查点 | **1229**（每场景 2–28，Δ=10 可用帧） | `data/processed/causal_ckpts/`、`outputs/distill/tarc_pretest_*.json` |
| 泄漏影响（未修复时） | seen **98.9%** vs unseen **15.6%** | `docs/gallery_split_alignment.md` §1.1 |
| 修复后训练集 | **444** 场景 | 同上 §3 |

### 2.2 基线（150-gallery，full-scene R@1）

| 方法 | R@1 | 来源 |
| --- | ---: | --- |
| Random | 0.67 | 解析 |
| grid 均值 + 教师文本（零训练） | 0.67 | `outputs/tables/baseline_grid_mean.json` |
| 学生 joint / distill / v3b / bpartial_a / v2a | 9.7 / 8.0 / **10.7** / **11.4** / 11.9 | `docs/distill_point_encoder_verdict.md`、`outputs/distill/dump_unified_*.npz` |
| 岭回归探针（冻结 OpenShape） | 11.5 | `outputs/distill/probe_openshape.json` |
| 纯文本 CLIP（单条参考 / 留一法） | 16.7 / **46.0** | `outputs/tables/baseline_text_only.json` |
| **RoMa 复现** | **23.4** | `docs/roma_reproduction.md`、`outputs/distill/tarc_pretest_*.json` |
| RoMa 在 141-val 上复现 | T2P **30.8 ± 1.3**（论文 29.3） | `docs/roma_reproduction.md` §2 |

### 2.3 主结论

| 数字 | 值 | 来源 |
| --- | --- | --- |
| 四条件曲线（stage/clean/scat/full） | 4.7–7.5 / 6.3–11.5 / **9.9–11.3** / **10.7–11.4** | `outputs/tables/*_observation_curve.csv` |
| **C1 stage20 vs scat20** | **−5.55 [−8.23, −3.00]**（v3b）/ −4.19 [−7.55, −1.00]（bpa） | `outputs/tables/*_bootstrap_stats.json` |
| **C2 stage80 vs clean80（噪声，未匹配采样流程）** | **−5.57 [−9.31, −1.90]** / −4.20 [−7.86, −0.84] | 同上 |
| **C2（匹配采样流程）** | −0.6~+2.3（v3b）/ −0.2~+2.1（bpa），**0/10 显著** | `outputs/tables/region_variants_*.json`、Table 12 |
| **C4 stage20 vs full（部分观测）** | **−6.07 [−9.20, −3.40]**（v3b）/ −5.73 [−9.67, −2.00]（bpa），两模型都显著 | `outputs/tables/*_bootstrap_stats.json` |
| **C5 clean60 vs full（点数）** | −1.40（**不显著**）/ −2.07（不显著） | 同上 |
| **连续曲线（主，Fig.5）** | Δ=2、140 检查点、覆盖率 0.091→0.853；R@1 2.53（9%）→ 5.38（35%）→ 饱和 5.9–6.5（45–85%） | `outputs/distill/tarc_pretest_bp_v3b_d2.json` |
| 连续曲线（复现对照） | Δ=10、28 点、0.243→0.838，R@1 5.1→5.7；与主曲线在重叠区一致（24% 处 5.07 vs 4.87） | `outputs/distill/tarc_pretest_bp_v3b.json` |
| 退化率 | **76–84%**（全部，v3b 76.4–80.7 / bpa 78.4–83.6）/ **67.4–83.3%**（usable 子集），均显著 | `outputs/tables/*_bootstrap_stats.json` |
| Risk@50 | full 86.0 → stage20 **94.5** | 同上 |
| Taxonomy（stage60，v3b） | L1 **70.5%** / L4 19.9% / L3 2.1% / confident_error 27.6% | `outputs/tables/v3b_stage60_error_taxonomy.json` |
| RQ2 Δpseudo-$R^2$（良构子集） | 长度 5.85% / 可见性 **0.40%**（ΔR² CI 下界 >0，但**覆盖率系数不显著**）/ 歧义 **1.47%**（总系数显著；99.2% 校正后 v3b 只剩 c_ann，bpa 两项都在） | `outputs/tables/rq2_error_explained_*.json` |
| Probe A / B / C | 0.607–0.611 / ρ≈0 / 0.486–0.541（随机） | `docs/qes_no_go_decision.md` |
| TARC ΔAURC | **+0.0022 ~ +0.0046（CI 跨 0）** | `docs/tarc_pretest_result.md` §3 |
| 多重比较（Bonferroni 99.6%） | C4@20% 两模型都存活；此外 v3b：C1@20/40/80、C2@80；bpa：C1@40/60/end、C4@60（表注由脚本从区间自动生成） | `outputs/tables/*_bootstrap_stats_bonf.json`、`paper/tables/table7_multiplicity.tex` |
| 正文数字回归检查 | **145 条全部通过**（126 条 needle + 19 条禁词规则，禁词同时扫源码与编译后的 PDF） | `scripts/check_paper_numbers.py` |
| **区域对照核查（B1.4）** | 覆盖率与轨迹**逐位相等**（最大偏差 0）；连续区域 96–99% 单连通（均 1.01–1.05 分量）；跨度（到自身质心中位距离，场景半径=1）traj/contig/scat = 0.34/0.28/0.57（20%）→ 0.59/0.54/0.57（end）；触及实例 16/10/32（20%，场景中位 32）→ 32/29/32（end） | `outputs/tables/region_control_stats.json`、Table 14、Fig. 8 |
| **对照的混杂（必须写进 limitation）** | contig−scat 的损失与"跨度差"相关 r=−0.99，但与"触及实例数差"同样相关 r=−0.99，两个协变量彼此 r=1.00（都随覆盖率收缩）→ 只能说"局部观测输给铺开观测"，不能分离"铺开"与"碰到的物体更多" | 同上 + `docs/paper_writing_index.md` 本节 |
| 可靠性参照（随机/理想） | gap closed **2.0–33%**；AUROC 0.54–0.75 | `outputs/tables/reliability_references_*.json`、`paper/tables/table8_reliability.tex` |
| 双向错误转移 | 退化 76.4–83.6%，恢复 2.9–5.8%（60% 档：127 变错 / 78 变对，四格 34 留对、1261 留错） | `outputs/tables/error_transition_*.json` |
| 查询证据覆盖率 $V_q$ | **假设否证**：同覆盖率下证据越可见越差 | `outputs/tables/query_evidence_coverage.json`、`paper/tables/table9_query_evidence.tex` |
| 80% 共同子集复核 | 通过（partial−full −4.05~−6.11） | 本文件同目录 `revision_plan_external_review.md` §8 |
| **空间形态（主结果）** | 同点数同覆盖率：连续 4.8–9.8% vs 散点 9.9–11.3%（**差 1.2–5.6 点，10/10 显著**）；20–60% 档轨迹与同覆盖率连续区域**无差异**（v3b −0.15/−0.55/−0.15；bpa +1.43/−0.63/−1.60），80%/end 才显著变差 | `outputs/tables/region_variants_*.json`、`paper/tables/table11_region_variants.tex` |
| RQ2 稳健性（顺序/二次项/分段） | 可见性块 0.26–0.78%（三个规格里最小，bpa 反序时略大于长度块）；**高覆盖半区 A>V 两模型一致**，低覆盖半区只有 v3b 是 V>A（bpa 2.04 vs 2.57 为 A>V） | `outputs/tables/rq2_robustness_*.json`、`paper/tables/table10_rq2_robustness.tex` |
| **深度来源（1.2，匹配采样流程）** | 同射线只换深度来源：−0.6~+2.3 点（v3b）/−0.2~+2.1（bpa）、**0/10 显著**（原 C2 的 −5.57/−4.20 是采样差异）；无噪声布局差距 2.6–4.9（v3b）/2.4–5.0（bpa）、**10/10 显著** | `outputs/tables/region_variants_*.json`、`paper/tables/table12_depth_source.tex` |
| **标签上界（1.4）** | 不用点云的标签匹配器：stage20 20.1%、end 48.2%（usable 51.2%），而学生只有 4.7–7.5% → **headroom 在表示侧** | `outputs/tables/label_upper_bound.json`、`paper/tables/table13_label_upper_bound.tex` |

## 3. 写作前 checklist（本文件完成即视为就绪）

- [x] 代码可运行、18 个单测通过
- [x] 数据发布范围与合规方案（`docs/data_release_scope.md`）
- [x] README 的 Data & Reproduction 一节 + `LICENSE`(Apache-2.0) + `NOTICE`
- [x] Datasheet（`docs/datasheet.md`）
- [x] 去文本版审计表（`*_public.csv`）+ 发布前安全门脚本
- [x] 统计显著性、错误 taxonomy、基线覆盖（≥10 系统）
- [x] RQ2 正式分析
- [x] 所有数字有唯一来源（本文件 §2）
- [x] **图与表**：正文 6 图（Fig. 1–6）5 表（Table 1–5）、附录 A1 + B1–B8 + C1
      → `paper/figures/`、`paper/tables/`
      （由 `scripts/make_paper_figures.py`、`scripts/make_paper_tables.py` 生成；
      `paper/tables/_combined_check.tex` 通过 pdflatex 语法自检，无 overfull）
- [x] **正文初稿**：`paper/main.tex` + `sections/sec1..sec10` + 三个附录
  （Springer Nature `sn-jnl` 模板，MTAP 单栏 10 pt，见本文件 §0），
      `pdflatex + bibtex` 编译通过：38 页（含附录与参考文献）、0 error、0 overfull、
      引用全部解析；投稿单文件版由 `scripts/build_submission.py` 生成并同样编译通过）
- [x] **整体核验与优化（第 1 轮）**：`docs/paper_review_round1.md`
      （CRITICAL 0；MAJOR 7 全修；MINOR 3 全修；评分 8/10）。
      主要修正：Probe C 统计量名称、多重比较（新增 Table 7）、两处数字错误
      （74%→73%、15.6%→15.7%）、TARC 报五次区间、摘要 324→247 词、
      em-dash 19→0、引用 `~` 32 处、Fig.5 分箱与正文一致。
      核验后：13 页、0 error、0 warning、0 overfull、数字回归 60/60。
- [x] **投稿模板替换 + 附录重排（B2）**：Springer Nature 模板（MTAP）、支撑统计进附录 B、
  旧分解案例进附录 A、失败探索细节进附录 C、投稿包平铺成单个 .tex
- [ ] 待补：正文可读性再压一轮（目前 38 页，MTAP 无页数上限，但审稿人偏好更紧）
- [x] **Batch 0（外部评价的七项修改）**：见 `docs/revision_plan_external_review.md` §8。
      三项新分析（可靠性参照 / 双向转移 / $V_q$）+ 四项写作口径修改 + 标题改 scope 型。
      校验：数字回归 **82/82**，编译 15 页 0 overfull。
      **唯一未完成**：评价建议的 5 条相关工作（本环境无法在线核实元数据，未写入 refs.bib）。

## 4. 仍缺的实验（可选，不阻塞写作）

1. ~~把 Δ 降到 2–5 重跑一次因果检查点，补齐 **24% 覆盖率以下**的连续曲线~~ **已完成（Δ=2，6485 个检查点，本地导出 4.0 min + 实例预检验数分钟）**：早期段并非平坦，见 `docs/tarc_pretest_result.md` §4.2；
2. 提升仿真 partial 的早期覆盖保真度（可选）；
3. 补 3–5 个随机种子，使"主结论"的误差棒更窄（每 seed 约 15–25 min GPU）；
4. 若要冲更硬的 venue：加 1–2 个更强的室内预训练骨干做对照（路径 2 的延伸）。
