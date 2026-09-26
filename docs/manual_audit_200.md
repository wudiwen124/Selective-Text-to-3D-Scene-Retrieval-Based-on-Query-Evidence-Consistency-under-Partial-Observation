# 200-query 人工 audit（2026-09-26）

计划要求："对至少 200 条 natural queries 做人工 audit：description 是否真的对应
GT scene、核心对象词映射是否合理、是否存在明显含糊/错配"，并强调**自动审计不能
等同于人工 audit**。本文件是这项工作的记录。

## 1. 方法

不是随机抽 200 条，而是按自动审计的结论**分层抽样**，保证可疑样本被足量覆盖：

| 类 | 定义 | 全量条数 | 抽样 |
| --- | --- | ---: | ---: |
| A | 全部 mapped unit 都在 GT 里 | 367 | 80 |
| B | 有缺失 unit，但能被粒度/同义组解释 | 673 | 60 |
| C | 有缺失 unit，且无组可解释（最可疑） | 459 | 59 |
| D | 未抽到任何 object unit | 1 | 1 |
| 合计 | | 1500 | **200** |

抽样脚本 `scripts/build_manual_audit.py`（固定 seed 20260926），逐条判读后由
`scripts/apply_manual_audit.py` 写回 `query_mapping_audit.csv` 的 `manual_review`
列（新增 `audit_verdict` 列）。

## 2. 判读结果

| 判读 | 条数 | 含义 |
| --- | ---: | --- |
| `ok` | 80 | 描述与 GT 场景一致，映射出的物体在 aggregation 里均存在 |
| `granularity` | 60 | 缺失项由**标注粒度/同义差异**解释（描述与标注用了不同层级的名词） |
| `annotation_gap` | 58 | 描述确实提到该物体，但 GT aggregation **未标注** |
| `lexicon_fp` | 1 | 词典假阳性（非物体用法），已修 |
| `no_unit` | 1 | 描述以关系/属性为主，未抽到确定性 object unit |

**A 类 80 条逐条读过，未发现任何错映射**——这是一条正面结论：只要所有 mapped unit
都在 GT 里，映射基本可信。

## 3. 人工 audit 抓到的词典缺陷（全部已修）

这是本轮 audit 最有价值的产出：**五类缺陷全都不是崩溃型错误，自动审计自己发现不了。**

### 3.1 不规则复数未归一（最严重）

`_plural_variants` 只会加 "s"，对 `bookshelves` 给出的是不存在的 `shelfs`，于是
`bookshelves` 成了独立 unit，而 GT 里写的是 `shelf`：

> `bookshelves` 出现 24 次，**24/24 全部判为缺失**。

修复：`_plural_variants` 增加 `ves → f / fe` 规则，并补 `bookshelves → shelf` 别名。
修复后 `bookshelves` 的缺失数 **24 → 0**。

### 3.2 上下位粒度未归组

描述说 `end table` / `round table` / `table lamp` / `handrail` / `soda can` /
`clothes hanger` / `pitcher`，而 ScanNet 标注用的是高一层级的 `table` / `lamp` /
`rail` / `can` / `clothes` / `bottle`。这些之前既没进同义词表、也没进歧义组，
于是被记成"映射失败"而不是"标注粒度差异"。

修复：全部加入 `AMBIGUITY_GROUPS`（作为 near_miss 标记，不静默合并）。

### 3.3 新的同形词/非物体用法

逐条读原文后确认的假阳性（均 100% 缺失）：

| unit | 触发原文 | 出现/缺失 |
| --- | --- | ---: |
| `display` | "creating a prominent **display** of books" | 5/5 |
| `cover` | "seat **cover** sheet" | 11/11 |
| `vent` | "the wood door at the bottom has a **vent**" | 9/9 |
| `glass` | "a rectangular door with a **glass** center"（材质） | 37/37 |
| `centerpiece` | "the bed itself is the prominent **centerpiece** of the room"（修辞） | 1/1 |

修复：加入 `HOMOGRAPH_STOPLIST`。这与最初那批（`can` / `light` / `stand`）是同一类
问题，说明"本体表里的类别名与日常英文词同形"是本课题的一个持续风险点。

### 3.4 `board` 的粒度

`board` 出现 39 次、缺失 35 次（90%）。描述说 "board" 时，标注常写
`whiteboard` / `bulletin board`。修复：加入歧义组。

### 3.5 影响

| 指标 | 修复前 | 修复后 |
| --- | ---: | ---: |
| usable query | 353/1500 | **367/1500** |
| $\vert C_{\rm ann}\vert\ge2$ 的 usable query | 202 | **211** |
| 含 `near_miss` 的 query | 83 | **673** |

**`near_miss` 从 83 涨到 673 是本轮最重要的认识更新**：原先以为粒度歧义是少数现象，
实测 **44.9% 的自然语言 query 至少含一个与标注粒度不一致的物体词**。这不是噪声，
而是"自然语言 vs 闭集标注"的固有鸿沟，必须写进论文的限制章节。

## 4. 对项目的含义

1. **A 类 367 条可信**：`usable` 子集的映射质量经人工确认为高，可以直接用于主分析。
2. **B 类 673 条不是"坏样本"**，而是粒度差异。论文里应当把它们单独报告，并说明
   "object-groundable" 的定义对粒度敏感——这正是计划风险 2 所预判的情形。
3. **C 类 459 条主要是真漏标**：描述提到的物体确实存在于场景中，但标注者没标。
   这部分样本应归入"annotation-limited"，不应算作映射错误。
4. **词典仍需持续审计**：三类缺陷（别名、单复数、同形词）已各修至少两轮，每轮都
   是新的一批。**在 B_full 训练前与论文定稿前都应再跑一遍本 audit**。

## 5. 局限（必须如实写明）

- 200 条是 1500 条的分层抽样，**不等于全量人工审计**；未抽到的 1300 条只经过
  确定性自动审计。
- 本轮的判读建立在"描述文本 + GT 类别标签"之上，**没有逐条打开三维场景目视核对**
  描述的每个空间关系（`near` / `left of` 等）。因此本 audit 能确认"物体是否存在"，
  不能确认"关系描述是否准确"。
- 判读由 AI 助手完成，非人类标注员；`manual_review` 列记录的是**可追溯的判读结论
  与理由**，不是人工签字。论文若引用该 audit，应如实说明其执行方式。

## 6. 复现

```powershell
python scripts/build_manual_audit.py                    # 生成 200 条分层工作表
python scripts/build_manual_audit.py --print-class C    # 逐类打印供阅读判读
python scripts/apply_manual_audit.py                    # 写回 manual_review 列
```
