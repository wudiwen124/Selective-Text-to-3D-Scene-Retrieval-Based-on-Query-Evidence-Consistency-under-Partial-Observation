# Datasheet：trajectory-derived partial-observation T3SR protocol

（结构参考 Gebru et al. *Datasheets for Datasets*；本项目是**评测协议 + 派生审计**，
不是一份新的原始数据集，数据本体来自 ScanNet 与 SceneDepict-3D2T。）

版本：2026-10-10 ｜ 维护者：Wu Diwen（北京理工大学数学与统计学院）

---

## 1. Motivation

**为什么做这个协议？** 具身智能体在室内只能沿轨迹逐步观测；已有 Text-to-3D Scene Retrieval
（T3SR）评测普遍用"完整场景"或"随机删点"近似部分观测，**从不控制观测过程本身**。
本协议用真实 RGB-D 轨迹构造可审计的 partial scenes，用来回答：
（i）部分观测下性能如何变化；（ii）变化由"看得少/看得偏/噪声"中的哪一项造成；
（iii）在部分观测下，哪些可靠性信号还能用来判断"当前答案值不值得信"。

**谁创建、为谁创建？** 作者为个人研究项目创建；面向做 3D 检索、具身检索与选择性预测的研究者。
用途限定为非商业研究与教育（继承 ScanNet Terms of Use）。

## 2. Composition

### 2.1 实例代表什么

两层实例：

* **scene 级**：150 个 ScanNet 场景（见 §2.3 选择规则），每个场景由真实 `.sens` 轨迹构造
  **固定因果间隔的观测前缀**（“检查点”）与 **5 个离线 stage**；
* **query 级**：每个场景 10 条 SceneDepict-3D2T 自然语言描述（共 1500 条），
  每条带一份**审计标签**（可映射物体数 $M$、候选场景数 $\lvert C_{\rm ann}\rvert$、
  绝对判别性 $D_{\rm abs}$、train-frozen 分位 $D_{\rm pct}$、near-miss 标记、usable 标记、
  以及 200 条的人工判读结论）。

### 2.2 规模

| 项 | 数值 |
| --- | --- |
| gallery 场景 | **150**（SceneDepict train 120 / val 30） |
| query（描述） | **1500**（每场景 10 条） |
| 其中 object-groundable（usable） | **367**（24.5%） |
| $\lvert C_{\rm ann}\rvert\ge 2$ 的 usable query | **202–211** |
| 离线 stage | **5**（absolute mesh coverage 20/40/60/80% + 轨迹末端） |
| 因果检查点 | Δ=10：**1229**（每场景 2–28）；**Δ=2：6485**（每场景 15–140，Fig.5 主曲线用） |
| 人工逐条判读 | **200** 条（$M$ 分层抽样） |
| 评测条件（对照设计） | 4 类：完整 / 轨迹 partial / 同区域干净点 / 同覆盖率随机区域 |

### 2.3 选择规则（不是随机采样）

从 SceneDepict 的 705 个场景中筛选：`.sens` 体积 **300–1200 MB**、标注实例类别数 **≥ 12**、
按 scene_id 等间隔取 train 120 / val 30（`scripts/select_prototype_scenes.py`，确定性）。
理由：保证轨迹可解析、标注足够丰富、且 gallery 判别性在 150 场景后饱和
（150→705 只把"至少有 2 个候选"的 query 占比从 57% 提到 73%）。

### 2.4 标签与目标

* **检索目标**：每条形如"这张场景"的 query 对应唯一 gallery 场景（`scene_id`）；
* **审计标签**：由 `scripts/run_query_audit.py` 用 ScanNet 官方类别本体自动生成，
  200 条经人工复核；
* **评测指标**：R@1/5/10、Risk@50/70、AURC、退化率、连续可见性曲线（R@K vs 覆盖率）。

### 2.5 划分

* SceneDepict 官方 train/val（564/141）**原样保留**；
* gallery 的 150 场景（120 train + 30 val）**同时充当评测集**；因此所有模型都
  **从训练集中剔除这 150 个场景**（实际训练用 444 个场景）——此前发现
  "gallery 与训练集重叠 80%"会造成严重泄漏（见过 98.9% vs 未见 15.7%），
  已在协议层修复，见 `docs/gallery_split_alignment.md`。

### 2.6 已知偏差与噪声（重要）

| 偏差 | 量级 | 影响 |
| --- | --- | --- |
| **自然语言 ↔ 闭集标注的粒度鸿沟** | **44.9%** 的 query 至少含一个与 ScanNet 标注粒度不一致的物体词；**70.8%** 的 query 未全部 groundable | 原始错误计数大多来自此，主表必须同时报 usable 子集 |
| $\lvert C_{\rm ann}\rvert$ 与 $M$ 强耦合 | $\lvert C_{\rm ann}\rvert\ge3$ 的 query 反而更易检索（描述更丰富） | 判别性分析必须用 train-frozen $D_{\rm pct}$ 做长度校正 |
| gallery 偏向标注丰富场景 | 类别数 ≥12 的筛选 | 结论不直接推广到稀疏标注场景 |
| **文本侧可恢复性极强** | 纯文本 CLIP 留一法 R@1 **46.0%**（单条参考协议 16.7%） | 3D 数字必须在**正确的文本对照**下解读，否则会被误读 |
| 点云骨干偏弱 | 完整 R@1 10.4–11.9（RoMa 参照 23.4） | 所有"退化率"类结论只应解读为**该模型**的退化 |
| 传感器噪声占比高 | 真实 partial 点云仅 56–64% 精确落在 mesh 体素内 | 这是本协议刻意保留的真实性，不能当数据缺陷处理 |

## 3. Collection process

* **原始数据**：ScanNet v2（`.sens` + mesh + segs + aggregation，官方 Terms of Use 下获取）
  与 SceneDepict-3D2T（RoMa 作者发布的描述与预提取特征）。**本次工作未采集任何新的人类数据**。
* **几何构造**：`src/t3sr/partial_scene.py` 重放 `.sens`：按 `frame_stride=20` 采样帧 →
  反投影深度（`pixel_stride=8`）→ 5 cm 体素累积 → 按 absolute mesh coverage 切 5 个 stage；
  另按 Δ=10 **可用采样帧**导出因果检查点。全部为**确定性**（两次运行内容哈希一致）。
* **文本审计**：自动映射 + 200 条人工逐条判读（判读类别与结论在 `manual_audit_200_public.csv`）。
* **时间跨度**：2026-09-22 → 2026-10-10。
* **伦理**：无人类受试者；使用受 ScanNet ToU 与原始发布条款约束；不含个人信息。

## 4. Preprocessing / cleaning / labeling

* 体素化 5 cm、颜色取体素内 mesh 顶点均值、以完整 mesh 中心/尺度做单位球归一化
  （所有条件共用同一变换，保证 stage 之间可比）；
* stage 定义与 invalid-pose 策略已冻结（`docs/stage_definition_freeze.md`）；
* **未做**任何点云补全、去噪或标注修正——噪声与缺口是协议要测量的对象。

## 5. Uses

**可以用**：部分观测下的跨模态检索评测；观测过程（区域 vs 噪声 vs 覆盖率）的机制分析；
选择性预测/风险校准的评测与对照设计；任何"在线可观测 vs oracle"的因果性检验。

**不应使用**：
* 任何**商业**用途（继承 ScanNet 限制）；
* **在 gallery 场景上训练**后仍把 gallery 结果当未见集（协议已明确要求剔除）；
* 把本文的绝对 R@1 当作"3D 检索的上限"——我们的骨干明显弱于 RoMa（23.4），
  且文本侧本身可达 46%；
* 声称"部分观测只掉几个点"——那是在**本文较弱的骨干 + 本文 gallery** 上的观察。

## 6. Distribution

| 内容 | 方式 | 许可 |
| --- | --- | --- |
| 代码、配置、脚本、测试 | GitHub（公开版**排除** `third_party/RoMa*`） | Apache-2.0 |
| 派生表与文档（审计标签、曲线、统计、dump） | 同上 | CC BY 4.0 |
| **partial 点云 / 因果检查点 / 仿真 partial** | ❌ 不公开发布；提供脚本 + 场景名单，由其自行**位一致复现**；或按需提供（对方须先同意同一 ScanNet ToU） | 受 ScanNet ToU 约束 |
| ScanNet / SceneDepict 原始数据 | 指向官方获取流程 | 各自条款 |

详见 `docs/data_release_scope.md`；发布前用 `scripts/check_release_safety.py` 自检。

## 7. Maintenance

* 维护者：Wu Diwen（项目仓库 issue）。
* 更新策略：协议（stage 定义、gallery 名单）冻结后不再改动；若需扩展 gallery，
  以**新版本号**发布并说明与旧版的差异。
* 退役：无期限；若 ScanNet 访问条款变化，相应调整分发方式。
