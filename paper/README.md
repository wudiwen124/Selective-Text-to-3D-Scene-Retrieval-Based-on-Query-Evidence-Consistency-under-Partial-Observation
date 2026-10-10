# 论文正文（`paper/`）

形态：**benchmark + failure analysis**（不新提方法；两条方法线 QES / TARC 均已 No-Go，
判决见 `docs/qes_no_go_decision.md`、`docs/tarc_pretest_result.md`）。

## 编译

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

模板：`IEEEtran`（journal 选项）。换目标期刊/会议模板时只需替换 preamble，
正文与图表内容与模板无关（宽表用 `table*`，正文图用 `\columnwidth`）。

## 文件

| 文件 | 内容 |
| --- | --- |
| `main.tex` | preamble、标题、摘要、`\input` 章节与六张表、数据可用性、参考文献 |
| `sections/sec1_intro.tex` | §1 Introduction（6 段式：背景与 running example → 已有评测局限 → RQ1–RQ3 → 设计目标 G1–G4 → 方案与发现预告 → 贡献） |
| `sections/sec2_related.tex` | §2 Related Work（按主题分组，5 小节） |
| `sections/sec3_task.tex` | §3 Task and Design Goals |
| `sections/sec4_protocol.tex` | §4 Protocol Construction（数据链、审计、stage、检查点、泄漏修复、统计） |
| `sections/sec5_models.tex` | §5 Models and Reference Systems |
| `sections/sec6_diagnosis.tex` | §6 Diagnosis I（RQ1：四条件、分解、连续曲线） |
| `sections/sec7_explain.tex` | §7 Diagnosis II（RQ2：退化率、taxonomy、长度受控回归） |
| `sections/sec8_reliability.tex` | §8 Diagnosis III（RQ3：risk–coverage、Probe A/B/C、轨迹特征、oracle 泄漏） |
| `sections/sec9_discussion.tex` | §9 Discussion 与 Limitations |
| `sections/sec10_conclusion.tex` | §10 Conclusion |
| `figures/` | Fig.1–7（`scripts/make_paper_figures.py` 生成，勿手改） |
| `tables/` | Table 1–6（`scripts/make_paper_tables.py` 生成，勿手改） |
| `refs.bib` | 参考文献库（21 条，复制自研究计划，使本目录自包含） |

## 图表 ↔ 文件对应（数字即正文顺序）

| 正文 | 文件 |
| --- | --- |
| Fig.1 running example | `figures/fig1_running_example.*` |
| Fig.2 protocol | `figures/fig2_protocol.*` |
| Fig.3 four-condition curve | `figures/fig3_observation_curve.*` |
| Fig.4 noise vs. region | `figures/fig4_decomposition.*` |
| Fig.5 continuous curve | `figures/fig5_continuous_curve.*` |
| Fig.6 error taxonomy | `figures/fig6_taxonomy.*` |
| Fig.7 risk–coverage | `figures/fig7_risk_coverage.*` |
| Table 1 benchmark comparison | `tables/table1_benchmark_comparison.*` |
| Table 2 dataset statistics | `tables/table2_dataset_stats.*` |
| Table 3 baselines | `tables/table3_baselines.*` |
| Table 4 significance | `tables/table4_significance.*` |
| Table 5 RQ2 regression | `tables/table5_rq2.*` |
| Table 6 probes + TARC | `tables/table6_probes_tarc.*` |

## 写作纪律（改稿时遵守）

1. **数字只有一个来源**：`docs/paper_writing_index.md` §2 的冻结表；查不到就先补来源，不要估。
2. 所有对比都要有 **CI 与显著性标记**；"不显著"不要写成"无差别"。
3. 退化/可靠性类结论一律标注为**该模型**（学生编码器完整 R@1 10.7–11.4，RoMa 23.4），
   不得推广到 T3SR 整体。
4. 已否证的说法不要再出现："覆盖率不是瓶颈"（改为"收益在前 ~40% 吃完"）、
   "seeing more does not help"、以及任何"首次"表述（对象级 partial 检索早有工作）。
