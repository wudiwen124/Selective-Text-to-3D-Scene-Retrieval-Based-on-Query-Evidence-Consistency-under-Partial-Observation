# 数据发布范围与合规方案（ScanNet 条款下，2026-10-10）

目标：在**不违反 ScanNet Terms of Use** 的前提下，把论文能公开的东西尽量公开，
并给审稿人一个可执行的"我能复现"路径。

## 0. 结论速览

| 产物 | 能否公开 | 发布方式 |
| --- | --- | --- |
| 代码（`src/` `scripts/` `configs/` `tests/`） | ✅ | GitHub + 自选 license；README 注明"运行需要自行获取 ScanNet" |
| 150 场景名单（`configs/prototype_scenes.txt`） | ✅ | 直接发（只是公开 split 里选出的 scene_id + 体积/类别数元数据） |
| query 审计标签（usable、$M$、$\lvert C_{\rm ann}\rvert$、$D_{\rm abs}$、$D_{\rm pct}$、near-miss 标记、人工 audit 结论） | ✅（**需去掉描述原文**） | 发 CSV，按 `(scene_id, query_index)` 对齐；用户用官方 JSONL 自行 join |
| 全部派生统计与结果（曲线、bootstrap、taxonomy、基线表、逐 query 相似度 dump） | ✅ | 论文附录 + repo（dump 只含相似度/名次，不含几何与文本） |
| 模型权重（学生/教师/探针） | ⚠️ 低风险，建议发 | 附"权重由 ScanNet 派生数据训练，仅限非商业研究"说明 |
| **partial 点云 / 因果检查点 / 仿真 partial** | ❌ **不能直接公开** | ① 发脚本 + 名单，用户自行位一致复现（**已验证确定性**，见 §4）；② 按需提供（对方须先同意同一 TOS，见 §1 第 4 条） |
| ScanNet 原始 mesh / `.sens` / segs / aggregation | ❌ | 从不由我们转发，一律指向官方获取流程 |
| RoMa 发布的 grid 特征 / SceneDepict 描述 | ❌ 不转发 | 给原发布链接（Google Drive） |

**一句话**：**统计与代码全发；几何与文本不转发；partial 点云用"脚本复现 + 门控按需"两条路**。

### 0.1 第三方代码的许可（本轮新增检查）

| 目录 | 上游许可 | 能否随公开版发布 |
| --- | --- | --- |
| `third_party/openshape/` | OpenShape_code = **Apache-2.0**、OpenShape = **MIT** | ✅ 可以（保留 `third_party/openshape/README.md` 的出处与改动说明，写进 `NOTICE`） |
| `third_party/RoMa/` | **上游仓库没有 LICENSE**（GitHub API 404）→ 默认保留所有权利 | ❌ **不能发布** |
| `third_party/RoMa_port/` | 同上（它是 RoMa 的衍生副本） | ❌ **不能发布**；公开版只提供移植说明与获取链接 |

→ 公开版需要在打包时**排除**这两个目录（已加入 `scripts/check_release_safety.py` 的检查项），
并在 README/NOTICE 中说明"RoMa 上游无 license，请自行获取"。

## 1. 条款依据（ScanNet Terms of Use 原文）

| 条款 | 原文要点 | 对我们的含义 |
| --- | --- | --- |
| 1 | "Researcher shall use the Database only for **non-commercial research and educational purposes**" | 全部产出（含派生数据与权重）只能非商业研究/教育用途 |
| 3 | 研究者对"**any copies of copyrighted 3D models that he or she may create from the Database**"承担全部责任 | 条款**明确承认**会派生出 3D 模型副本，并把这些副本纳入研究者的责任范围 → 派生几何**不能任意转发** |
| **4** | "Researcher may provide research associates and colleagues with access to the Database **provided that they first agree to be bound by these terms and conditions**" | **这是"按需提供"路径的法律依据**：接收方必须先同意同一 TOS |
| 5/6/7 | 官方可随时终止访问；商业雇主同样受约束；新泽西州法律管辖 | 发布页需写明同样的使用限制 |

另外两点事实：

* **RoMa 官方仓库没有 LICENSE 文件**（GitHub API 返回 404），SceneDepict 的描述文本只在
  Google Drive 公开分享、没有明确许可 → 我们**不转发**其文本与 grid 特征，只给原始链接；
* 我们仓库目前是 **private**，所以还没有任何东西被公开发布；下面的方案在"转为公开"时执行。

## 2. 逐文件清单（相对工程根目录）

### 2.1 可直接公开

```
src/t3sr/**                # 全部核心代码
scripts/**                 # 全部脚本（含 partial 流水线、训练、评测、分析）
configs/**                 # 场景名单、stage 定义、数据路径模板
tests/**                   # 18 个单元测试
docs/**                    # 全部分析与决策文档（不含个人信息）
outputs/tables/*.json|csv  # 派生统计（注意 §2.2 的文本列问题）
outputs/distill/*.npz      # 逐 query 相似度/名次 dump（只有数值与索引）
research plan (tex/pdf)    # 研究计划
```

### 2.2 需要改造后再公开

| 文件 | 问题 | 处理 |
| --- | --- | --- |
| `outputs/tables/query_mapping_audit.csv` | 含 `description` 列（SceneDepict 描述原文） | 发布 `query_mapping_audit_public.csv`：**删除 description 列**，加 `query_index`（该场景块内第几条，0–9）供 join |
| `outputs/tables/manual_audit_200.csv` | 同上（还含我们的人工 `audit_note`，那是自有内容，可发） | 同样删 description 列、加 query_index |
| `data/scenedepict/*`（grid 特征 / JSONL / pos） | RoMa 作者发布、无明确许可 | **不打包**，README 指向其 Google Drive |
| `docs/refs/roma_arxiv_*.pdf` | 论文版权属 IEEE/作者 | 可保留（arXiv 版通常允许），或改成正文明文链接 |

### 2.3 不能公开（只在本地/私有存储）

```
data/scannet/raw/scans/**   # mesh(.ply) / .sens / segs / aggregation / 标签
data/scenedepict/*.npy      # RoMa 发布的预提取特征（转发→请给原链接）
data/processed/partial_clouds/**    # 由 .sens 派生的 partial 点云
data/processed/causal_ckpts/**      # 同上（因果检查点）
data/processed/synth_partials*/**   # 由 mesh 派生的仿真 partial（同样是派生几何）
data/interim/**（cloud_cache.npz 等）# 由 mesh 派生的点云缓存
ScanNet_TOS.pdf             # 含个人信息，且已在 .gitignore 中
```

## 3. 三条发布路径（推荐组合）

| 路径 | 做法 | 合规性 | 可用性 |
| --- | --- | --- | --- |
| **A. 脚本复现**（默认） | 发代码 + 场景名单 + 配置（帧步长、体素、覆盖目标）；用户用**自己的 ScanNet 账户**跑 `export_partial_stage_clouds.py` / `export_causal_checkpoints.py` 得到与我们**位一致**的 partial 点云 | ✅ 完全合规（不发生数据转移） | 需要对方有 ScanNet 访问；耗时 150 场景约 15–20 min |
| **B. 门控按需提供**（可选） | partial 点云放"申请后下载"，申请页要求勾选"已按官方流程获得 ScanNet 访问并同意同一 TOS" | ✅ 符合第 4 条 | 对方零成本 |
| **C. 只发特征与统计**（兜底） | 发模型权重 + 逐 query 相似度 dump + 全部统计量，不发任何几何 | ✅ 最保守 | 不能直接跑 partial 评测，但能**完全复现论文所有表格与图** |

**推荐**：**A + C 默认上，B 作为可选项**（审稿人若要求"能直接跑"，再开 B）。

## 4. 复现性证据（支持路径 A）

流水线是**确定性**的：同一场景、同一配置跑两次，导出 npz 的所有数组**逐字节一致**
（实测 `scene0000_00` 两次运行 SHA-256 内容哈希相同：`57f24f2d72b89575`，均为 28 个检查点）。

保证确定性的设计：

* 帧采样/像素采样/体素尺寸全部来自 `configs/partial_pipeline.yaml`（`frame_stride=20`、`pixel_stride=8`、`voxel_size_m=0.05`）；
* 导出时的随机下采样用**场景 id 派生的固定种子**（`default_rng(hash(scene_id) 派生)`），不依赖全局随机状态；
* 唯一的非确定来源是 GPU 浮点（模型推理），但它只影响推理结果、不影响导出的点云。

→ 因此论文可以写"**partial 点云可由公开脚本在获得 ScanNet 访问后位一致复现**"，
这是比"我们发一份派生数据"更干净、也更容易被审稿人接受的承诺。

## 5. 发布前 checklist

- [ ] 加 `LICENSE`（建议 Apache-2.0 或 MIT；**注意**：代码 license 不能覆盖 ScanNet 数据本身）
- [ ] README 增 "Data & Reproduction" 一节：ScanNet 获取流程、我们用了哪些文件、复现命令、预期耗时
- [ ] 生成 `query_mapping_audit_public.csv` / `manual_audit_200_public.csv`（去 description、加 query_index）
- [ ] 生成 **Datasheet / Data Card**：来源、gallery 选择规则（`.sens` 300–1200 MB、类别≥12、按 id 等间隔）、query 审计口径、已知偏差（44.9% near-miss、usable 24.5%）、用途限制（非商业研究）
- [ ] 确认仓库里**没有** ScanNet 几何（当前检查通过：`git ls-files` 无 `.ply/.sens/.npy`）与 TOS PDF
- [ ] 权重发布页标注"由 ScanNet 派生数据训练，仅限非商业研究"
- [ ] 若要开路径 B：写好申请表单与 TOS 确认条款（引用 ScanNet TOS 第 4 条）
- [ ] 论文正文写一段 Data/Code Availability（模板见 §6）

## 6. 论文里怎么写（模板）

> **Data and code availability.** We release the full pipeline: scene lists, stage definitions,
> all query audits (with the original descriptions omitted; queries are keyed by
> `(scene_id, query_index)` and join the public SceneDepict-3D2T release), all derived statistics,
> and every script needed to reproduce the experiments. Because the partial point clouds are
> derived from ScanNet, they are **not redistributed**; instead, `export_partial_stage_clouds.py`
> and `export_causal_checkpoints.py` regenerate them bit-identically (verified by content hashing)
> once the reader obtains ScanNet access under the original terms of use. Researchers who have
> already agreed to those terms may request the derived clouds directly (ScanNet ToU, clause 4).

## 7. 待办（下一步可执行）

1. 生成两个"去文本"版本的审计 CSV（10 分钟）；
2. 写 README 的 Data & Reproduction 一节（含复现命令与耗时）；
3. 起草 datasheet / data card；
4. 选 license（建议 Apache-2.0，并在 NOTICE 里声明数据的使用限制）。
