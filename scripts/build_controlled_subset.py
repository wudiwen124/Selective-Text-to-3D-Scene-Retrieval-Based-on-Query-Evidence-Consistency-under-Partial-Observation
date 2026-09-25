"""构造计划里的 controlled object-query fallback 子集。

用途：作为机制验证与保底 benchmark。query 由 ScanNet 标注对象组合 + 固定模板
生成，因此 100% 可映射、100% 在 GT 场景中存在，且 candidate count 被精确控制到
指定档位，可直接用于 Probe C 的 annotation-matched hard candidate 分析。

用法（工程根目录）：
    python scripts/build_controlled_subset.py
    python scripts/build_controlled_subset.py --per-bin 80 --bins 2 5 10 20
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.query_audit import (  # noqa: E402
    Lexicon,
    build_controlled_queries,
    build_unit_masks,
    load_ontology,
    load_scene_labels,
)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


SCAN_ROOT = ROOT / "data" / "scannet" / "raw" / "scans"
LABEL_TSV = ROOT / "data" / "scannet" / "raw" / "scannetv2-labels.combined.tsv"
SCENE_LIST = ROOT / "configs" / "prototype_scenes.txt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-bin", type=int, default=60)
    parser.add_argument("--bins", nargs="+", type=int, default=[2, 5, 10])
    parser.add_argument("--seed", type=int, default=20260925)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "tables" / "controlled_queries.csv",
    )
    args = parser.parse_args()

    gallery = [
        line.split()[0]
        for line in SCENE_LIST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    print(f"gallery {len(gallery)} 个场景，目标 |C_ann| 档位 {args.bins}，每档 {args.per_bin} 条")

    ontology = load_ontology(LABEL_TSV)
    lexicon = Lexicon.build(ontology)
    scene_labels = load_scene_labels(SCAN_ROOT, gallery)
    masks = build_unit_masks(scene_labels, lexicon)

    rows = build_controlled_queries(
        scene_labels,
        lexicon,
        masks,
        per_bin=args.per_bin,
        bins=tuple(args.bins),
        seed=args.seed,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "query_id", "scene_id", "template_M", "target_candidate_count",
        "candidate_count", "D_abs", "mapped_units", "candidate_scenes",
        "description", "source",
    ]
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    by_bin: dict[int, int] = {}
    for row in rows:
        by_bin[row["target_candidate_count"]] = by_bin.get(row["target_candidate_count"], 0) + 1
    print(f"\n共生成 {len(rows)} 条 controlled query：{by_bin}")
    print(f"已写入 {args.out}")

    # 与 natural subset 的对照摘要
    natural = ROOT / "outputs" / "tables" / "query_mapping_audit.csv"
    if natural.exists():
        natural_rows = list(csv.DictReader(natural.open(encoding="utf-8")))
        usable = [r for r in natural_rows if r["all_mapped_units_present_in_gt"] == "1"]
        print(
            f"对照：natural full {len(natural_rows)} 条 / usable {len(usable)} 条；"
            f"controlled {len(rows)} 条，map_rate 与 usable_rate 均为 100%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
