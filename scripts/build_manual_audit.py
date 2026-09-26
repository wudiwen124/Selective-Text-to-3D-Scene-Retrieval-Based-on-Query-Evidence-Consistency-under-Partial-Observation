"""生成 200-query 人工 audit 的工作表（分层抽样，不是随机抽）。

计划要求"对至少 200 条 natural queries 做人工 audit：description 是否真的对应
GT scene、核心对象词映射是否合理、是否存在明显含糊/错配"。自动审计（确定性词典
映射）不能等同于人工 audit，因此单独产出这份逐条工作表。

分层按自动审计的结论分四类，保证可疑样本被足量覆盖：

  A 全部 mapped unit 都在 GT 里（要确认"真的都对吗"）
  B 有缺失 unit，但缺失项能被 near_miss（粒度/同义）解释
  C 有缺失 unit，且没有 near_miss 解释（最可疑：可能是映射错误或真漏标）
  D 没抽到任何 object unit（M=0，检查是否漏掉描述里的对象）

用法：
    python scripts/build_manual_audit.py
    python scripts/build_manual_audit.py --print-class C --limit 50
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random
import sys


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "outputs" / "tables" / "query_mapping_audit.csv"
SCAN_ROOT = ROOT / "data" / "scannet" / "raw" / "scans"
OUT = ROOT / "outputs" / "tables" / "manual_audit_200.csv"

# 每类的抽样配额（合计 200）。D 类全量只有 1 条，多出的名额给最可疑的 C 类。
QUOTA = {"A": 80, "B": 60, "C": 59, "D": 1}
SEED = 20260926


def split_units(value: str) -> list[str]:
    return [u for u in value.split("|") if u]


def classify(row: dict) -> str:
    units = split_units(row["mapped_units"])
    missing = split_units(row["missing_units"])
    near = split_units(row["near_miss_units"])
    if not units:
        return "D"
    if not missing:
        return "A"
    return "B" if near else "C"


def gt_labels(scene_id: str) -> str:
    import json

    payload = json.loads(
        (SCAN_ROOT / scene_id / f"{scene_id}.aggregation.json").read_text(encoding="utf-8")
    )
    labels = sorted({g["label"].strip().lower() for g in payload["segGroups"]})
    return f"{len(labels)}: " + ", ".join(labels)


def shorten(text: str, width: int = 240) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width] + " …"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--print-class", choices=list(QUOTA))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--full-text", action="store_true", help="打印完整描述")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = list(csv.DictReader(AUDIT.open(encoding="utf-8")))
    for row in rows:
        row["audit_class"] = classify(row)

    rng = random.Random(SEED)
    sampled: list[dict] = []
    for klass, quota in QUOTA.items():
        pool = sorted(
            [r for r in rows if r["audit_class"] == klass], key=lambda r: int(r["query_id"])
        )
        if len(pool) <= quota:
            sampled.extend(pool)
        else:
            sampled.extend(rng.sample(pool, quota))
    sampled.sort(key=lambda r: int(r["query_id"]))

    if args.print_class:
        subset = [r for r in sampled if r["audit_class"] == args.print_class][: args.limit]
        for row in subset:
            width = 4000 if args.full_text else 260
            print(
                f"#{row['query_id']} [{row['audit_class']}] {row['scene_id']} M={row['M']}\n"
                f"  描述: {shorten(row['description'], width)}\n"
                f"  mapped: {row['mapped_units'] or '(无)'}\n"
                f"  缺失: {row['missing_units'] or '(无)'}"
                f"  near_miss: {row['near_miss_units'] or '(无)'}\n"
            )
        return 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "query_id", "audit_class", "scene_id", "split", "M", "mapped_units",
        "missing_units", "near_miss_units", "candidate_count_20", "gt_label_count",
        "description", "audit_verdict", "audit_note",
    ]
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in sampled:
            writer.writerow(
                {
                    **row,
                    "gt_label_count": len(gt_labels(row["scene_id"]).split(", ")),
                    "audit_verdict": "",
                    "audit_note": "",
                }
            )
    counts = {k: sum(1 for r in sampled if r["audit_class"] == k) for k in QUOTA}
    print(f"共抽 {len(sampled)} 条：{counts}")
    print(f"工作表 -> {OUT}")
    print(f"（全量分类分布：" + ", ".join(
        f"{k}={sum(1 for r in rows if r['audit_class'] == k)}" for k in QUOTA) + "）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
