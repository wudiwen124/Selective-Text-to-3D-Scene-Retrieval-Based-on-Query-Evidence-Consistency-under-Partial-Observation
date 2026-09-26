# Gate 0 pipeline notes

记录 2026-09-25 的 Gate 0 数据链结果。对应研究计划第 1–2 周的交付物；
计划里列的第一周文件名与工程实际产出的对应关系：

> **审计边界说明（2026-09-26 复核）**：1500 条 query 的确定性映射与统计已经完成，
> 也曾针对错误类型做集中诊断，但 `query_mapping_audit.csv` 的 `manual_review` 列
> 尚未形成 200 条逐条可追溯记录。因此当前只能宣称“自动审计完成”；计划要求的
> 200-query 人工 audit 仍需单独补齐，不能用下述自动统计替代。

| 计划要求 | 工程实际产出 |
| --- | --- |
| `data_mapping_audit.csv` | `outputs/tables/query_mapping_audit.csv` |
| `scene_alignment_debug/sceneXXXX_YY.png` | `outputs/figures/gate0_alignment/*.png` 与 `*.svg` |
| `query_discriminability_stats.csv` | `outputs/tables/query_discriminability_stats.csv` |
| `unit_prompt_probe_config.yaml` | `configs/unit_prompt_probe_config.yaml` |
| `pipeline_notes.md` | 本文件 |

## 1. 数据与 gallery

- 标注层：SceneDepict 全部 **705 个场景**（564 train + 141 val）的
  `.aggregation.json` + `.txt` 已下载，5.76 MB，0 失败。
- 几何层：20-scene prototype（14 train + 6 val）的 `.sens` + `_vh_clean_2.ply` +
  segs + aggregation + txt 齐全，16.82 GB，0 体积不符。
- gallery 名单由 `scripts/select_prototype_scenes.py` 以确定性规则生成
  （SceneDepict 候选池 → `.sens` 体积 300–1200 MB → 按 scene_id 等间隔），
  写入 `configs/prototype_scenes.txt`。

## 2. Query mapping 的词典设计

四条约束，`src/t3sr/query_audit.py` 实现：

1. canonical label 一律取自外部本体表 `scannetv2-labels.combined.tsv` 的
   `raw_category`（607 类），不从被评测数据反推，避免循环定义；
2. 单复数等价类：ScanNet 本体里 `cabinet` 与 `cabinets`、`curtain` 与 `curtains`
   是彼此独立的类别，自然语言里只是数差别，因此做并查集闭包，命中任意拼写
   即视为对象存在；
3. 同形词停用表：本体表存在 `can` / `light` / `stand` / `seat` / `wood` /
   `hanging` / `legs` / `furniture` / `frame` / `paper` / `machine` / `seating`
   这 12 个与常用英文非名词同形或纯泛称的类别，直接从描述里匹配会制造大量
   假阳性，故排除；
4. 结构标签排除：`wall` / `floor` / `ceiling` / `doorframe` / `object` 及其复合词
   不构成 query object unit（沿用 30-query pilot 的定义，保证两轮可比）。

上下位／粒度歧义（armchair vs chair、ottoman vs coffee table、bin vs storage bin、
stairs vs staircase、cushion vs pillow、rug vs carpet 等 18 个组）**不静默合并**，
而是记录为 `near_miss_units` 交人工 audit 判定。

## 3. 结果

200 条 query（20 场景 × 10 条描述）：

| 指标 | 数值 |
| --- | --- |
| MapRate（至少提取出一个 object unit） | 200/200 = **100%** |
| usable（全部 mapped unit 都在 GT 标注里） | 57/200 = **28.5%** |
| $M$ 分布 | 中位数 7，范围 1–20 |
| unit 实例总数 / 缺失 | 1380 / 303（22.0%） |
| $\|\mathcal C_{\rm ann}\|$ 中位数 | 1 |
| $D_{\rm abs}$ 中位数 | 1.000 |
| $\|\mathcal C_{\rm ann}\|\ge 2$ 的 usable query | 18/57 = 32% |
| 含 `near_miss` 的 query | 83/200 = **41.5%** |

（对照：30-query 三场景 pilot 的 usable rate 是 73.3%。差异不来自数据，而来自
词典口径 —— pilot 的短语表只用那 3 个场景的标签构建，描述里提到但未被标注的
物体根本不会被提取，因此 usable rate 被系统性高估。）

## 4. 关键发现

### 4.1 严格 usable rate 只有 28.5%，而且主因是标注稀疏而非映射错误

逐条人工核查后，303 个缺失 unit 分三类：

- **词典假阳性**（已修）：`can` 40/40、"light" 23/23、`stand` 20/20 等，来自同形词；
  复数被当成独立类别 60 处。修完 usable 从 11.5% → 23.0% → 28.5%。
- **标注粒度／同义**（41.5% 的 query 命中，记为 near_miss）：描述说 bin，标注写
  storage bin；描述说 stairs，标注只有 staircase / stair rail；描述说 cushion，
  标注只有 pillow。这是真实的数据性质，应该在论文里如实报告。
- **真实漏标**：描述提到 rug / plant / heater 等，GT 场景确实没有对应实例。

### 4.2 $\|\mathcal C_{\rm ann}\|$ 在 20 场景 gallery 下已经饱和，$D_{\rm abs}$ 几乎恒为 1

$M\ge3$ 的 usable query（50/57）有 39 条 $\|\mathcal C_{\rm ann}\|=1$。原因是描述平均
含 7 个对象，其他场景同时满足全部对象集的概率极低。后果：

- $D_{\rm abs}$ 在 $M\ge3$ 层没有区分度，只能靠 $D_{\rm pct}$（同长度分位）承载；
- Probe C 需要 $\|\mathcal C_{\rm ann}\|\ge2$ 的 hard candidates，当前只有 18 条样本，
  不足以做 candidate-internal 统计。

### 4.3 Gallery 规模曲线（固定同一批 57 条 usable query，只改 gallery 大小）

| gallery 场景数 | $\|\mathcal C_{\rm ann}\|$ 中位 | 均值 | max | $\|\mathcal C_{\rm ann}\|\ge2$ 占比 |
| ---: | ---: | ---: | ---: | ---: |
| 20（当前 prototype） | 1 | 2.1 | 10 | 32% |
| 40 | 1 | 3.9 | 22 | 47% |
| 60 | 2 | 5.4 | 33 | 56% |
| 80 | 2 | 7.5 | 46 | 67% |
| 100 | 2 | 8.5 | 55 | 68% |
| 150 | 4 | 12.1 | 83 | 74% |
| 300 | 5 | 24.8 | 172 | 75% |
| 705 | 14 | 57.5 | 390 | 77% |

150 场景之后饱和。固定 20 场景会同时压制 $D_{\rm abs}$ 的变异与 Probe C 的样本量。

### 4.4 5 个 gallery 场景的标注过于稀疏，不宜留在 benchmark 里

| 场景 | 类别数 | 实例数 |
| --- | ---: | ---: |
| scene0192_00 | 5 | 8 |
| scene0123_00 | 5 | 26 |
| scene0466_00 | 5 | 59 |
| scene0330_00 | 7 | 18 |
| scene0611_00 | 9 | 20 |

对比其余 15 个场景是 11–40 类。当前选场景规则只用了 `.sens` 体积，没有约束标注
丰富度。建议加一条最小类别数门槛并重出名单（补下替代场景约 3 GB）。

### 4.5 冻结的 $D_{\rm pct}$ 查表样本量不足

`configs/d_pct_cdf_train.csv` 由 52 条 train usable query 估计，分层样本量为
$M=1$: 3、$M=2$: 4、$M\ge3$: 45。前两层几乎没有统计意义，需要扩大 gallery 后重冻结。

## 5. 复现命令

```powershell
# 数据自检
python scripts/check_data.py
# 选场景名单（确定性规则）
python scripts/select_prototype_scenes.py
# 下载
python scripts/download_scannet_files.py --splits train val --types aggregation txt
python scripts/download_scannet_files.py --scenes-file configs/prototype_scenes.txt --types sens ply segs aggregation txt
# Gate 0 audit 与全部产出
python scripts/run_query_audit.py
python scripts/analyze_query_audit.py
python scripts/analyze_query_audit.py --inspect bin stairs cushion rug
# 几何 pipeline（三场景 pilot）
python scripts/run_gate0_pilot.py
python -m unittest discover -s tests -v
```

## 6. 当时的待决事项（已由第 7 节及后续产物解决）

1. **gallery 规模**：保持 20 场景，还是扩到 80–150？依据见 4.3、4.4、4.5。
2. **标注稀疏场景**：是否加最小类别数门槛重出名单。
3. **near_miss 的处理**：41.5% 的 query 命中粒度歧义，是记 flag 保留、还是按
   等价类合并后重算 usable rate —— 需要与计划里"映射无明显同义/上下位歧义"
   这一条对齐口径。
4. **Controlled object-query fallback**：当时尚未构造；现已生成 180 条，见
   `outputs/tables/controlled_queries.csv`。

---

## 7. 升级到 150-scene gallery（2026-09-25 当日决策，取代第 3–6 节的 20 场景口径）

### 7.1 决策与依据

第 4.3 节的 gallery 规模曲线显示 150 场景之后判别性饱和，而 20 场景会压制
$D_{\rm abs}$ 变异与 Probe C 样本量。因此把 benchmark gallery 定为 **150 场景
（120 train + 30 val）**，并给选场景规则补上第 4.4 节暴露的缺口：新增
**标注丰富度门槛（distinct instance category 数 >= 12）**。全量 705 场景的类别数
分布是 min 3 / p25 10 / median 14 / p75 20 / max 55，取 12 可筛掉之前那 5 个
5–9 类的稀疏场景，同时保留 65% 的候选池。

其他参数不变：`.sens` 体积 300–1200 MB、按 scene_id 等间隔；已下载且通过新门槛
的场景优先保留，避免重复消耗带宽。

### 7.2 新名单

| 项目 | 数值 |
| --- | --- |
| 场景总数 | 150（train 120 / val 30） |
| `.sens` 合计 | 100.49 GB |
| 需新下载 | 87.03 GB（136 个场景） |
| 沿用已下载 | 14 个（pilot 那 3 个 + 原先 20 场景中达标的 11 个） |
| `.sens` 体积 | min 307 / median 597 / max 3700 MB |
| 标注类别数 | min 11 / median 18 / max 40 |

名单：`configs/prototype_scenes.txt`；待下载子集：`configs/prototype_scenes_fresh.txt`。

### 7.3 150 场景下的 query audit（重跑）

1500 条 query（150 场景 × 10 条描述）：

| 指标 | 20 场景（旧） | 150 场景（新） |
| --- | ---: | ---: |
| MapRate | 100% | 99.9%（1499/1500） |
| usable | 57/200 = 28.5% | 353/1500 = 23.5% |
| $\|\mathcal C_{\rm ann}\|$ 中位数 | 1 | **2** |
| $D_{\rm abs}$ 中位数 | 1.000 | **0.862** |
| $\|\mathcal C_{\rm ann}\|\ge2$ 的 usable query | 18 | **202** |
| 冻结 $D_{\rm pct}$ 的 train 样本量 | 52（分层 3/4/45） | 365（分层 10/15/340） |

扩到 150 场景的直接收益：Probe C 可用的 hard-candidate query 从 18 条涨到
**202 条**，$D_{\rm abs}$ 从恒等于 1 变成有真实变异，$D_{\rm pct}$ 的分层样本量
从个位数涨到 10/15/340。

### 7.4 超出 150 场景后的边际收益

固定这 353 条 usable query，只改 gallery 大小：

| gallery | $\|\mathcal C_{\rm ann}\|$ 中位 | 均值 | $\ge2$ 占比 |
| ---: | ---: | ---: | ---: |
| 150 | 2 | 5.77 | 57% |
| 300 | 3 | 9.60 | 67% |
| 705 | 5 | 20.02 | 74% |

150 → 705 只把 $\ge2$ 占比从 57% 提到 74%，边际收益已经很小，验证了 150 的选择。
