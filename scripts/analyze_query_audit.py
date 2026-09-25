"""诊断 query audit 的结果：为什么 usable rate 低、缺口集中在哪些 unit。

用法（工程根目录）：
    python scripts/analyze_query_audit.py
"""

from __future__ import annotations

import collections
import csv
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.query_audit import load_scene_labels, normalize_text  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


def split_units(value: str) -> list[str]:
    return [u for u in value.split("|") if u]


def inspect(units: list[str], rows: list[dict]) -> None:
    """人工 audit 用：打印指定 unit 被判缺失的 query 原文与该场景的 GT 标签。"""
    scenes = sorted({r["scene_id"] for r in rows})
    labels = load_scene_labels(
        ROOT / "data" / "scannet" / "raw" / "scans", scenes
    )
    for unit in units:
        hits = [r for r in rows if unit in split_units(r["missing_units"])]
        print(f"\n===== unit 「{unit}」被判缺失 {len(hits)} 条 =====")
        for row in hits[:4]:
            words = normalize_text(row["description"]).split()
            position = words.index(unit) if unit in words else -1
            context = " ".join(words[max(0, position - 12): position + 9])
            print(f"-- {row['scene_id']}  M={row['M']}  上下文: ...{context}...")
            print(f"   该场景 GT 标签({len(labels[row['scene_id']])}): "
                  f"{', '.join(sorted(labels[row['scene_id']]))}")


def main() -> int:
    path = ROOT / "outputs" / "tables" / "query_mapping_audit.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if len(sys.argv) > 2 and sys.argv[1] == "--inspect":
        inspect(sys.argv[2:], rows)
        return 0
    total = len(rows)
    print(f"query 总数 {total}")

    unit_counts = [int(r["M"]) for r in rows]
    print(
        f"M 分布：min {min(unit_counts)} / median {statistics.median(unit_counts)}"
        f" / max {max(unit_counts)}"
    )
    buckets = collections.Counter(
        "M=1"
        if m == 1
        else "M=2"
        if m == 2
        else "M=3-5"
        if m <= 5
        else "M=6-10"
        if m <= 10
        else "M>10"
        for m in unit_counts
    )
    print("M 分桶：", dict(sorted(buckets.items())))

    missing_counts = [len(split_units(r["missing_units"])) for r in rows]
    print(
        f"每 query 缺失 unit 数：median {statistics.median(missing_counts)}"
        f" / max {max(missing_counts)}；零缺失的 query {sum(1 for m in missing_counts if m == 0)}"
    )

    total_units = sum(unit_counts)
    total_missing = sum(missing_counts)
    print(
        f"unit 实例总数 {total_units}，其中缺失 {total_missing}"
        f"（{total_missing / total_units:.1%}）"
    )

    mention = collections.Counter()
    missing = collections.Counter()
    for row in rows:
        for unit in split_units(row["mapped_units"]):
            mention[unit] += 1
        for unit in split_units(row["missing_units"]):
            missing[unit] += 1

    print("\n最常缺失的 unit（缺失次数 / 被提及次数 / 缺失率）：")
    for unit, count in missing.most_common(30):
        rate = count / mention[unit]
        print(f"  {unit:30s} {count:>4} / {mention[unit]:>4}  {rate:6.1%}")

    once = [u for u, v in missing.items() if v == 1]
    print(
        f"\n只缺失 1 次的 unit：{len(once)} 种，共 {sum(v for v in missing.values() if v == 1)} 次"
    )
    print(
        "缺失率 >= 50% 的 unit："
        f"{sum(1 for u in missing if missing[u] / mention[u] >= 0.5)} 种"
    )
    print(
        "缺失率 < 20% 的 unit："
        f"{sum(1 for u in missing if missing[u] / mention[u] < 0.2)} 种"
    )

    # 假设只保留"在 gallery 标注里出现过的类别"作为可映射 unit，usable rate 会变成多少
    gallery_labels: set[str] = set()
    for row in rows:
        for unit in split_units(row["mapped_units"]):
            if unit not in split_units(row["missing_units"]):
                gallery_labels.add(unit)
    relaxed = 0
    for row in rows:
        units = split_units(row["mapped_units"])
        kept = [u for u in units if u in gallery_labels]
        if kept and all(u not in split_units(row["missing_units"]) for u in kept):
            relaxed += 1
    print(
        f"\n诊断：若只保留出现在 gallery 标注里的 unit，usable {relaxed}/{total}"
        f" = {relaxed / total:.1%}（对比当前的 11.5%）"
    )

    print("\n无任何缺失 unit 的 query：")
    for row in rows:
        if not split_units(row["missing_units"]):
            print(
                f"  {row['scene_id']} M={row['M']:>2} |C_ann|={row['candidate_count_20']:>2}"
                f" units={'|'.join(split_units(row['mapped_units']))[:110]}"
            )

    # gallery 规模对判别性的影响：20 场景 vs 705 场景（只用同一批 usable query 比较）
    usable = [r for r in rows if r["all_mapped_units_present_in_gt"] == "1"]
    c20 = [int(r["candidate_count_20"]) for r in usable]
    cref = [int(r["candidate_count_ref"]) for r in usable if r["candidate_count_ref"] not in ("", "0")]
    print(f"\nusable query {len(usable)} 条")
    for name, values in (("gallery=20", c20), ("gallery=705", cref)):
        if not values:
            continue
        ge2 = sum(1 for v in values if v >= 2)
        print(
            f"  {name:>11}: |C_ann| 中位 {statistics.median(values):>5} / 均值"
            f" {statistics.mean(values):>6.1f} / max {max(values):>4}；"
            f"|C_ann|>=2 的 query {ge2} 条（{ge2 / len(values):.0%}）"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
