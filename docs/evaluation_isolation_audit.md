# 评测隔离审查（R3.6）

日期 2026-10-11 ｜ 触发：第四轮外审要求"审查 gallery 是否同时排除于训练、模型选择、早停、
超参选择、词典调试和仿真参数标定"。本文件逐项给证据与结论，**不猜测**：
每一项都指向代码行、配置或产物。

结论先说：**学生侧干净；教师侧不干净（选点 val 含 30 个 gallery 场景）；协议设计本身用了 gallery**。
因此 gallery 应被明确称为 **development / analysis set**，不是 held-out test set；
要认证必须补一个不参与任何决策的确认集（第四轮方案 D1）。

---

## 1. 逐项清单

| # | 环节 | gallery 是否参与 | 证据 | 影响 |
| --- | --- | --- | --- | --- |
| 1 | **学生训练** | **否** | `scripts/train_distill_point_encoder.py` 顶部文档："教师只在 444 个非 gallery 场景上训过"；训练清单 `configs/train_subset_444.txt`（444 条，与 `configs/prototype_scenes.txt` 的 150 条无交集） | 学生没有见过 gallery 场景 |
| 2 | **学生选模型 / 早停** | **否** | 同上脚本第 309 行：`val_scenes = [s for s in entry["val"]["scenes"] if s not in set(gallery)]  # 111 个非 gallery val 场景` | 选点准则也避开了 gallery |
| 3 | **学生超参** | 否（间接） | 训练脚本的超参来自配置与早期 pilot（`configs/`），不在 gallery 上网格搜索 | 无直接泄漏 |
| 4 | **教师（RoMa 复现）训练** | **否** | 教师训练在 444 非 gallery 场景上（同 #1） | 无训练泄漏 |
| 5 | **教师（RoMa 复现）选点** | **是** | `docs/roma_reproduction.md` L43–46："按官方 `model_best.pth` 的选择准则（P2T R@1+R@5+R@10 最大）取 checkpoint；注意：该准则在 val 上选模型，属于乐观估计"。该 val 是 SceneDepict 官方 141 val，而我们的 gallery 含其中 **30** 个（`configs/prototype_scenes.txt` 的 val 行） | **选择阶段污染**：教师的文本塔与 DAP 是按"在含 30 个 gallery 场景的 val 上最好"挑出来的；学生又蒸馏自该教师 → 这 30 个场景（占 gallery 20%）的成绩可能偏乐观 |
| 6 | **教师输入（grid 特征）来源** | 不可核实 | `docs/grid_feature_provenance.md` §2：上游未披露 grid 特征的提取器与训练语料，"无法排除 val 污染" | 已知限制，只能披露 |
| 7 | **仿真参数（voxel size、stage 定义）** | **是** | `docs/stage_definition_freeze.md` 首段："依据：150-scene gallery 全量跑通三种 voxel size 的 partial pipeline…每档 150/150 场景完成"；据此淘汰 3 cm、冻结 5 cm | **协议设计用了 gallery**：voxel/stage 是"在这个 gallery 上好用"的选择，属于开发集用法（对 benchmark 论文是常规做法，但必须披露） |
| 8 | **词典 / 审计规则** | **是** | `docs/manual_audit_200.md` §3：200 条 gallery query 上逐条判读，发现并修了 5 类词典缺陷（不规则复数、歧义词等），修完冻结 | 词典是"在这批 query 上调好的"；`usable` 子集的定义因此也依赖它 |
| 9 | **对照构造规则**（contig/scat 的体素数 m） | 否 | m 直接取 partial JSON 的 `mesh_overlap_voxels`，无自由参数（`scripts/make_region_variants.py`） | 无 |
| 10 | **统计协议**（bootstrap、检验族） | 否 | `scripts/ablation_stats_bootstrap.py` 的对照列表由研究计划预先固定（C1–C5） | 无 |

## 2. 由此产生的三条硬约束（写进论文）

1. **gallery 是 development / analysis set**，不是 held-out test set。论文里凡是出现
   "leak-free""held-out"字样的地方都要限定为"模型侧"；§9 Limitations 已加：
   *"The gallery is a development set, not a held-out test set"*，并分别写清学生干净、教师不干净。
2. **对第 5 项的差别对待**：任何"与上游参照比较"的结论都要带上"它的 checkpoint 是在含 30 个
   gallery 场景的 val 上选的"这一注脚；必要时把 30 个场景**单独分层重算**一次（可在本轮做，成本低）。
3. **要认证必须补确认集**（D1）：不参与协议设计、词典调试、模型训练与选点的场景，
   规模按资源定，报区间与效应量。确认集同时承担独立模型验证。

## 3. 本轮可以立刻做的两件低成本的补救

* **分层重算**：把 150 gallery 场景按"是否在教师选点 val 里"分成 120/30 两组，
  主对照（C1/C4、contig−scat）分组重算，看结论是否由那 30 个场景驱动。
  （数据都在 `dump_unified_*.npz` 里，纯 CPU 几分钟。）
* **论文披露**：把上表的第 5/7/8 项写进 Datasheet 的"已知限制"，
  与 §9 的 Limitations 段交叉引用。

## 4. 不做的事

* 不重训教师（成本高，且不会改变"当前这批数字是在这个教师上得到的"这一事实）；
* 不在没有确认集的情况下声称任何结果是 held-out 认证。
