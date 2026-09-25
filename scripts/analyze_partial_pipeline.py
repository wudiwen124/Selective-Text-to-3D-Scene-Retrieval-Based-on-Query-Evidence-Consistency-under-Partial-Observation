"""比较不同 voxel size 下的 partial pipeline 结果，为冻结 stage 定义提供依据。

用法（工程根目录）：
    python scripts/analyze_partial_pipeline.py
    python scripts/analyze_partial_pipeline.py --tags main voxel003 voxel010

读取 outputs/tables/partial_scene_metrics_<tag>.csv 与 partial_stage_metrics_<tag>.csv，
输出：
    outputs/tables/stage_freeze_comparison.csv   逐 tag 的覆盖率 / stage 可达性 / 代价
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def to_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def summarize(tag: str) -> dict | None:
    scenes = read_csv(ROOT / "outputs" / "tables" / f"partial_scene_metrics_{tag}.csv")
    stages = read_csv(ROOT / "outputs" / "tables" / f"partial_stage_metrics_{tag}.csv")
    if not scenes:
        return None

    absolute = [to_float(r["final_absolute_coverage"]) for r in scenes]
    tolerant = [to_float(r["final_tolerant_partial_coverage"]) for r in scenes]
    invalid = [to_float(r["invalid_pose_rate"]) for r in scenes]
    runtime = [to_float(r["elapsed_seconds"]) for r in scenes]

    row: dict = {
        "tag": tag,
        "voxel_size_m": scenes[0].get("voxel_size_m", ""),
        "scenes": len(scenes),
        "final_absolute_mean": round(statistics.mean(absolute), 4),
        "final_absolute_median": round(statistics.median(absolute), 4),
        "final_absolute_min": round(min(absolute), 4),
        "final_tolerant_partial_mean": round(statistics.mean(tolerant), 4),
        "final_tolerant_partial_min": round(min(tolerant), 4),
        "invalid_pose_rate_mean": round(statistics.mean(invalid), 4),
        "invalid_pose_rate_p90": round(sorted(invalid)[int(0.9 * len(invalid)) - 1], 4),
        "scenes_with_invalid_poses": sum(1 for v in invalid if v > 0),
        "mean_seconds_per_scene": round(statistics.mean(runtime), 2),
    }

    for target in (0.2, 0.4, 0.6, 0.8, 1.0):
        rows = [
            r for r in stages if abs(to_float(r["target_absolute_coverage"]) - target) < 1e-9
        ]
        reached = sum(1 for r in rows if r["target_reached"] == "1")
        tvals = [to_float(r["tolerant_partial_coverage"]) for r in rows]
        tvals = [v for v in tvals if v is not None]
        row[f"reach_{int(target * 100)}pct"] = reached
        row[f"reach_{int(target * 100)}pct_ratio"] = round(reached / len(rows), 3) if rows else ""
        row[f"tolerant_at_{int(target * 100)}pct"] = (
            round(statistics.mean(tvals), 4) if tvals else ""
        )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tags", nargs="+", default=["main", "voxel003", "voxel010"])
    args = parser.parse_args()

    rows = [row for row in (summarize(tag) for tag in args.tags) if row]
    if not rows:
        print("没有找到任何结果表，先跑 scripts/run_partial_pipeline.py", file=sys.stderr)
        return 1

    out = ROOT / "outputs" / "tables" / "stage_freeze_comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    header = f"{'tag':<10}{'voxel':>7}{'场景':>6}{'绝对覆盖':>10}{'容差覆盖':>10}"
    header += f"{'无效位姿':>10}{'秒/场景':>9}"
    print(header)
    for row in rows:
        print(
            f"{row['tag']:<10}{row['voxel_size_m']:>7}{row['scenes']:>6}"
            f"{row['final_absolute_mean']:>10.3f}{row['final_tolerant_partial_mean']:>10.3f}"
            f"{row['invalid_pose_rate_mean']:>10.3f}{row['mean_seconds_per_scene']:>9.2f}"
        )

    print("\nstage 可达性（达成场景数 / 总场景数）：")
    labels = ["20%", "40%", "60%", "80%", "100%"]
    print(f"{'tag':<10}" + "".join(f"{label:>10}" for label in labels))
    for row in rows:
        cells = "".join(
            f"{row[f'reach_{int(t * 100)}pct']}/{row['scenes']:>0}".rjust(10)
            for t in (0.2, 0.4, 0.6, 0.8, 1.0)
        )
        print(f"{row['tag']:<10}{cells}")

    print("\n各 stage 下的容差口径（观测端 1 体素膨胀）：")
    for row in rows:
        values = "  ".join(
            f"{int(t * 100)}%:{row[f'tolerant_at_{int(t * 100)}pct']}"
            for t in (0.2, 0.4, 0.6, 0.8, 1.0)
        )
        print(f"  {row['tag']:<10}{values}")

    print(f"\n对比表已写入 {out}")

    # ---- 冻结决策所需的尾部信息 ----
    print("\n最终绝对覆盖率的分布（判断哪些场景构造不出高 stage）：")
    for tag in args.tags:
        scenes = read_csv(ROOT / "outputs" / "tables" / f"partial_scene_metrics_{tag}.csv")
        if not scenes:
            continue
        values = sorted(to_float(r["final_absolute_coverage"]) for r in scenes)
        tolerant = sorted(to_float(r["final_tolerant_partial_coverage"]) for r in scenes)
        print(
            f"  {tag:<10} 绝对: min {values[0]:.3f} p10 {values[len(values)//10]:.3f}"
            f" 中位 {statistics.median(values):.3f} max {values[-1]:.3f} | "
            f"容差: min {tolerant[0]:.3f} p10 {tolerant[len(tolerant)//10]:.3f}"
            f" 中位 {statistics.median(tolerant):.3f}"
        )
        for threshold in (0.6, 0.7, 0.8, 0.9):
            below = [r for r in scenes if to_float(r["final_absolute_coverage"]) < threshold]
            if below:
                frames = sorted(int(r["sampled_frames"]) for r in below)
                print(
                    f"      达不到 {int(threshold*100)}% 的场景 {len(below)} 个，"
                    f"其中位采样帧数 {statistics.median(frames):.0f}"
                    f"（全体中位 {statistics.median([int(r['sampled_frames']) for r in scenes]):.0f}）"
                )
        two_voxel = sum(
            1 for v in tolerant if v >= 0.999
        )
        print(f"      1 体素容差下覆盖 >= 0.999 的场景：{two_voxel}/{len(scenes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
