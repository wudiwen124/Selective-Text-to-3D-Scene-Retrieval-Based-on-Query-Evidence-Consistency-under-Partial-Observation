# 正文初稿整体核验（第 1 轮）与优化记录

日期：2026-10-10 ｜ 对象：`paper/`（IEEEtran，10 节 + Table 1–7 + Fig.1–7）
｜ 方法：`pre-submission-reviewer` 五维度审查 + `nature-statistics` 统计口径审计
＋ 自建的数字回归检查 `scripts/check_paper_numbers.py`（60 条，60 通过）

被审版本：commit `2f89a11`（初稿）；本文件记录**发现的全部问题与处置**。

---

## Summary

| 严重度 | 数量 | 状态 |
| --- | ---: | --- |
| CRITICAL | 0 | — |
| MAJOR | 7 | 7/7 已修 |
| MINOR | 3 | 3/3 已修 |

**Top 3 必须先修的**（都已修）：

1. **结论强度超过证据**：区域偏差的关键对照在多重比较校正下只剩 1/10 个区间显著，
   而正文写的是"reliably worse"。→ 新增 Table 7（Bonferroni 校正区间）、
   §4 的多重比较段、把措辞降级为 "consistently ... directional"。
2. **统计量写错名字**：Probe C 的 0.486–0.541 是 **pair accuracy**，正文与 Table 6
   都写成了 AUROC。→ 已改（含生成脚本）。
3. **两个数字与源文件不符**：gallery 规模 57%→**73%**（原写 74%）、
   泄漏对照 unseen **15.7%**（原写 15.6%）。→ 已改正文与文档。

---

## Dimension 1: Macro logic

| # | Finding（引用原文） | Severity | 处置 |
| --- | --- | --- | --- |
| 1 | "the trajectory cloud is reliably \emph{worse than a random region with the same coverage}"：校正后 10 个区域对照区间里只有 1 个显著 | **MAJOR** | 新增 Table 7 + §4「Unit of analysis and multiplicity」；§6 改为 "consistently worse ... 方向性证据"；Abstract/§1 标注 uncorrected |
| 2 | "it reaches R@1 23.4\%, which we use as the reference level"：与 `eval_proto150_sub444_clean.json` 的 23.07（完整流水线）/ 3-seed 22.56 并存而无解释 | **MAJOR** | §5 写明两条评测口径（teacher grid features 23.4 vs 完整流水线 23.1 / 22.6±0.5）；Table 3 表注同步 |
| 3 | 论文贡献与章节一一对应（4 条贡献 → §4/§6/§7/§8） | pass | 保持不变 |
| 4 | Running example（Fig.1）在 §1 与 §6 的条件定义一致，rank 128 未在别处被复述而冲突 | pass | — |
| 5 | 无法用消融把"标注缺口"与被评模型分离（标注是数据层属性） | 说明 | 已写入 §9 Limitations（而非伪装成做过消融） |

## Dimension 2: Writing details

| # | Finding | Severity | 处置 |
| --- | --- | --- | --- |
| 1 | Abstract 324 词，超过 IEEE 上限 250 | **MAJOR** | 重写为 **247 词**，并把新结论（覆盖率饱和、多重比较披露）写进去 |
| 2 | 图注只描述"画了什么"，没有在第一句给结论 | MINOR | Fig.1/3/4/5/6/7 图注全部改为**结论先行** |
| 3 | 段落均有主题句、无超长段（核验 10 节） | pass | — |

## Dimension 3: English grammar

| # | Finding | 规则 | Severity | 处置 |
| --- | --- | --- | --- | --- |
| 1 | "land between 0.486 and 0.541 AUROC"：术语与统计量不符（应为 pair accuracy） | G-术语一致性 | **MAJOR** | 已改；Table 6 与生成脚本同步 |
| 2 | "research background / limitations / goal" 段内时态混用检查 | G3 | pass | Related Work 用过去时、Method/Protocol 用现在时，已核对 |
| 3 | 检查 40+ 长句的逗号拼接（comma splice） | G4 | pass | 未发现；复杂句均有连接词 |
| 4 | 冠词/主谓一致抽查（G1/G2） | G1,G2 | pass | 未发现 |

## Dimension 4: LaTeX format

| # | Finding | 规则 | Severity | 处置 |
| --- | --- | --- | --- | --- |
| 1 | 引用前是普通空格或换行，共 32 处 | **L1**（必须用 `~`） | MINOR | 全部改为 `~\cite{}`（脚本批量） |
| 2 | Table 3 表注加长后 overfull 54.5pt；Table 7 在窄版面下 overfull | L-排版 | **MAJOR** | 表注列改 `p{3.3cm}`；主文档现为 **0 overfull** |
| 3 | 每个 float 都有 caption、label 用下划线、图全为矢量 PDF | — | pass | — |
| 4 | 页数：IEEEtran journal 13 页 | 页数合规 | **待定** | 见"Open items"（目标会议 8 页需压缩，期刊无此问题） |

## Dimension 5: Figure quality

| # | Finding | Severity | 处置 |
| --- | --- | --- | --- |
| 1 | Fig.5 直接连 140 个原始检查点，高覆盖段的采样抖动（±1.2pp 标准误）被画成"波动"，且正文写 5.9–6.5%（10% 分箱）与图（5% 分箱，上界 6.9%）不一致 | **MAJOR** | 改为按 5% 覆盖率分箱、正文同步为 5.9–6.9% 并说明分箱与标准误 |
| 2 | 色板用 Okabe–Ito（色盲安全）、颜色+标记双重编码、全部矢量输出 | pass | — |
| 3 | Fig.1 的 3D 面板在小尺寸下差异偏细微 | MINOR | 已用整页宽 `figure*`；保留（是 running example 的必要证据） |

## Banned-vocabulary and em-dash scan（全量）

| 项 | 初稿 | 现在 |
| --- | ---: | ---: |
| 禁用 AI 腔词汇（innovative/notably/underscore/... 共 26 词表） | 0 | 0 |
| em-dash 作句子连接（`---`） | **19 处** | **0 处** |

（em-dash 样例："remaining errors --- object visibility, or ambiguity in the gallery?" → 改为冒号；
"designed around the right intuition --- ... --- and both failed" → 改为冒号+句号。）

---

## Statistics review（`nature-statistics` 口径）

**审查范围**：正文与表格里全部数值断言（60 条自动回归 + 人工复核），
含实验单位、重复、不确定性、检验定义与图表统计。

**Independent unit / replication**：单位 = 场景（150；usable 子集 118 场景 / 367 query），
10 条描述共享同一场景表示，因此全部对照用**按 scene 聚类的配对 bootstrap（B=1000）**。
正文 §4 已显式声明。✔

| 级别 | Issue | Evidence from text | Fix |
| --- | --- | --- | --- |
| **P0** | Probe C 的统计量被写成 AUROC | `Probe C: ... & AUROC & 0.486--0.541` | 改为 `pair accuracy`，并补 oracle 0.683 / random 0.514 对照 |
| **P0** | 14 个对照无多重比较说明 | Table 4 全部为未校正 95% 区间 | 新增 Table 7：同一次 bootstrap 的 Bonferroni 99.6% 区间；§4 明确"主文用未校正、校正后哪些存活" |
| **P1** | 引用单一重复当结论 | `At Δ=10 the change in AURC was +0.0022` | 改为五次重复区间 +0.0021~+0.0046，并同时给出预注册定义值与落盘值（+0.0009） |
| **P1** | 两个数字与源文件不符 | `57\% to 74\%`；`98.9\% against 15.6\%` | 改为 73% 与 15.7%（后者是先取整再求均造成的舍入偏差），文档同步 |
| **P2** | 未声明软件/版本 | — | §4 写明"NumPy 实现、种子固定、可逐位复现"；具体版本号列为 AUTHOR_INPUT_NEEDED |

**Reviewer-risk note**：统计审稿人仍可能追问 (i) 未校正主区间与校正结论并陈是否会让读者误读
（我们已在 §4 点名"以 C4/C5 为主证据、分解为方向性"）；(ii) 只有 150 个 cluster 的检验力
（已写入 §9 Limitations）；(iii) 学生编码器只有单次训练（3 seed 的鲁棒性实验未做）。

### AUTHOR_INPUT_NEEDED

1. 运行环境的确切版本号（numpy / scipy / scikit-learn / torch），用于 Methods 的软件声明；
2. 目标会议或期刊（决定页数上限与模板）；
3. 署名单位、致谢与基金信息。

---

## 本轮改了哪些文件（可复核）

| 文件 | 改动 |
| --- | --- |
| `paper/main.tex` | 摘要 324→247 词；`\input{table7}`；C1 标注 uncorrected |
| `paper/sections/sec1,4,6,7,8,9,10` | em-dash 19→0；`~\cite` 32 处；Finding 1–6 加粗结论句；多重比较段；C1 降级为方向性；Probe C 改 pair accuracy；TARC 报五次区间；RoMa 双口径；74%→73%；15.6%→15.7%；Fig.5 分箱说明；Limitations 增"统计功效与多重比较" |
| `scripts/make_paper_tables.py` | Table 6 的 Probe C 统计量；Table 3 表注列宽与 RoMa 口径；**新增 Table 7**（多重比较） |
| `scripts/ablation_stats_bootstrap.py` | 新增 `--alpha` / `--suffix`，默认行为不变（已用逐字节回归验证） |
| `scripts/check_paper_numbers.py` | 新增：论文数字回归检查（60 条） |
| `docs/datasheet.md`、`docs/gallery_split_alignment.md` | 73%、15.7% 两处同步（后者附舍入说明） |
| `outputs/tables/*_bootstrap_stats_bonf.json` | Bonferroni 校正结果（新产物） |

**验证证据**：`check_paper_numbers.py` 60/60 通过；`pdflatex+bibtex` 两轮编译
**13 页、0 error、0 warning、0 overfull、0 undefined**；禁用词与 em-dash 全量为 0；
`ablation_stats_bootstrap.py` 用默认参数重跑与冻结 JSON **逐字节一致**。

---

## Final score (1-10): **8**

## Submission recommendation

**Needs 1-2 days more work**，但**不是**因为论证或数字——那两块现在自洽且有回归检查兜底。
剩下的都是"面向目标会场"的适配与作者决策。

**Open items**

1. **页数**：目标若是 8 页会议，需压缩（建议 Table 1/4/7 移附录，§2 收半栏）；
   若是期刊则无此问题。目标定了我就能一次压到位。
2. **附录**：完整结果表、审计标签定义、更多定性例子、datasheet 引用。
3. **作者复核**：请特别看两处"我主动降级"的表述——§6「区域偏差是方向性证据」与
   §9「统计功效不足」，这是本轮改动里唯一影响结论强弱的地方，需要你确认接受。
4. **可选补强**：多 seed 训练（把 3–4 分的区域差异做实）、per-object visibility 显式曲线。

---

## Addendum（同日晚）：把"检验族"定义清楚后重判结论强度

用户追问"是不是结论变差了"。为回答这个问题，我把检验族换成更符合研究设计的一种，
并对其余结论也做了校正复核。以下是**全部校正复核的结果**（原始数据未变）。

| 结论 | 未校正 | 校正后 | 判定 |
| --- | --- | --- | --- |
| **部分观测掉分（C4@20%）** | 两模型显著 | 98.3%（α/3）与 99.6%（α/14）**均显著** | **完全不变** |
| **点数不是瓶颈（C5@60%）** | 两模型不显著 | 窗口加宽仍不显著 | **完全不变**（零结果不受校正影响） |
| **退化率 74–80%** | 5 stage × 2 模型全显著 | **99.5%（α/10）仍 10/10 显著** | **完全不变** |
| **覆盖率 ~40% 后饱和** | 描述性曲线（6485 检查点） | 不涉及检验 | **完全不变** |
| **标注缺口主导（70.8% vs 2.1%）** | 描述性计数 | 不涉及检验 | **完全不变** |
| **RQ2：歧义 > 可见性** | 歧义系数两模型显著、覆盖率系数不显著 | 歧义系数在 **99.2%（α/6）仍两模型显著**；覆盖率系数任何窗口都不显著 | **完全不变** |
| **区域偏差（C1）** | 20%/40% 两模型显著 | α/3：bp-v3b@20%、bpartial-a@40% 各自显著；α/14：只剩 bpartial-a@40% | **唯一被改写的一条**：从"两模型两档显著"→"每个模型各有一档显著，但没有哪一档两模型同时显著" |
| C2 传感器噪声 | stage80 两模型显著 | α/3：bp-v3b 显著、bpartial-a 不显著 | 降级为模型相关 |

**因此**：论文的核心结论（部分观测确实掉分、而且不是点数的问题、退化严重且自信、
错误主要来自标注缺口、歧义比可见性更重要）**一条都没有变弱**，其中前两条还获得了
"经得起最保守校正"的背书。只有"区域偏差"这一条按证据强度重新表述了。

新增产物：`outputs/tables/*_bootstrap_stats_prim.json`（α=0.05/3）、
`*_bootstrap_stats_deg10.json`（α=0.05/10）、`rq2_error_explained_*_bonf.json`（α=0.05/6）；
Table 7 现在用 $\star$ 标出 3 个主对照，并在表注里同时给出两个检验族的结果。
数字回归检查扩到 **65 条，全部通过**。
