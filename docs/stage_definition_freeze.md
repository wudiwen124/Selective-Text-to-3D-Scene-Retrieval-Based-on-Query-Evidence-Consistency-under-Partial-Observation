# Partial-scene stage 定义冻结（2026-09-25）

依据：150-scene gallery 全量跑通三种 voxel size 的 partial pipeline
（`outputs/tables/partial_scene_metrics_*.csv`、`partial_stage_metrics_*.csv`、
`stage_freeze_comparison.csv`），每档 150/150 场景完成、0 失败。

## 1. 三档 voxel size 的实测对比

| tag | voxel | 绝对覆盖 (min/p10/中位/max) | 1 体素容差覆盖 (min/p10/中位) | 达不到 80% 的场景 | 实例体素数中位 | 秒/场景 |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| voxel003 | 3 cm | 0.379 / 0.616 / 0.741 / 0.915 | 0.838 / 0.940 / 0.974 | 111/150 | 690 | 5.9 |
| **main** | **5 cm** | 0.618 / 0.790 / 0.859 / 0.946 | 0.929 / 0.973 / 0.990 | 19/150 | 293 | 4.1 |
| voxel010 | 10 cm | 0.811 / 0.886 / 0.921 / 0.964 | 0.965 / 0.989 / 0.998 | 0/150 | 88 | 2.5 |

stage 可达性（达成场景数 / 150）：

| tag | 20% | 40% | 60% | 80% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 cm | 150 | 149 | 138 | **39** | **0** |
| 5 cm | 150 | 150 | 150 | 131 | **0** |
| 10 cm | 150 | 150 | 150 | 150 | **0** |

## 2. 冻结结论

### 2.1 主设置 voxel size = 5 cm（0.05 m）

- **3 cm 淘汰**：中位最终覆盖率只有 0.741，111/150 场景构造不出 80% stage，
  五级阶梯根本立不起来。
- **10 cm 保留为鲁棒性对照**：它是唯一能让全部 150 个场景都达到 80% 的尺寸，
  但实例体素数中位数掉到 88（1.8% 的实例不足 8 体素），instance visibility 会变糙。
- **5 cm 取中**：实例体素数中位 293、仅 0.1% 不足 8 体素，visibility 可靠；
  131/150（87%）场景可构造 80% stage。这是分辨率与 stage 可达性平衡最好的点。

### 2.2 stage 定义改为「绝对 20/40/60/80% + 轨迹末端」，不再声称 100%

三个尺寸下 100% 精确 mesh 体素覆盖**全部不可达**（max 分别为 0.915 / 0.946 / 0.964）。
即使把观测端膨胀 1 个体素，5 cm 下也只有 2/150 场景达到 0.999、10 cm 下 52/150。
因此计划里 $\cgeo=1.0$ 不能解释为"mesh 体素全部命中"，冻结为：

| stage | 定义 | 备注 |
| --- | --- | --- |
| 1–4 | 最早达到绝对 mesh 覆盖率 0.2 / 0.4 / 0.6 / 0.8 的 frame prefix | 物理含义明确，可直接比较 |
| 5 | **轨迹末端**（最后一帧采样点），不声称 1.0 | 报告其绝对覆盖率作为该场景的可达上限 |

同时每行都记录 `relative_to_final_overlap`（按最终轨迹归一化，恒达 1.0）与
`tolerant_partial_coverage`（观测端 1 体素膨胀），供稳健性分析使用，
但不作为主 stage 定义。

**19 个达不到 80% 的场景处理**：仍参与 20/40/60% 与轨迹末端 stage；
在 80% stage 的聚合统计中标记为缺失，不参与该层的 bootstrap。
这些场景的中位采样帧数是 65（全体 78），说明既有轨迹偏短的原因，
也有 mesh 本身存在未扫描区域的原因，不是流水线 bug。

### 2.3 invalid pose 策略 = 跳过，并逐场景报告比例

150 场景平均无效位姿率 **3.0%**（三档 voxel 一致，因为它由传感器数据决定）。
流水线跳过无效位姿帧。三场景 pilot 里 `scene0001_00` 的 37% 属于极端个例，
不是普遍现象——该场景已不在 150 名单内。

### 2.4 occupancy 缓存

free / occupied / unknown 与 partial fusion 在同一次 `.sens` 遍历里完成并逐 stage 记录
（`free_voxels`、`occupied_voxels`、`unknown_voxels`、`observed_voxels`、
`frontier_voxels`、`grid_cells`）。默认按 5 cm 主设置缓存，方法层需要时直接读表，
不必重新解析 100 GB 的 `.sens`。

## 3. 产出

| 文件 | 内容 |
| --- | --- |
| `outputs/partial/<tag>/<scene>.json` | 逐场景完整结果（可断点续跑） |
| `outputs/tables/partial_scene_metrics_<tag>.csv` | 150 行场景级指标 |
| `outputs/tables/partial_stage_metrics_<tag>.csv` | 场景 × 5 stage 的覆盖率与 occupancy |
| `outputs/tables/partial_instance_visibility_<tag>.csv` | 25,660 行实例级可见性 |
| `outputs/tables/stage_freeze_comparison.csv` | 三档尺寸对比 |
| `outputs/logs/partial_pipeline_<tag>_summary.json` | 运行摘要 |

## 4. 复现

```powershell
python scripts/run_partial_pipeline.py --tag main                     # 5 cm 主设置
python scripts/run_partial_pipeline.py --tag voxel003 --voxel-size 0.03
python scripts/run_partial_pipeline.py --tag voxel010 --voxel-size 0.10
python scripts/analyze_partial_pipeline.py
```

注意：三档并行跑会打满 Windows 提交量（commit limit 19.7 GB），出现
`MemoryError: Unable to allocate 2.56 MiB` 这类小分配失败。失败场景会被记录，
串行重跑即可（`resume` 只跳过 `status == "complete"` 的场景）。
