"""跑 Gate-0 的 object-groundable query audit 并产出正式交付物。

输入：configs/prototype_scenes.txt（150-scene gallery）、SceneDepict 文本、
ScanNet 标签本体表、各场景 .aggregation.json

产出：
    outputs/tables/query_mapping_audit.csv        逐条 query 的映射与判别性（1500 条）
    outputs/tables/gate0_data_health.csv          计划要求的 Data Health Table
    outputs/tables/query_discriminability_stats.csv  按 M 分层的统计
    configs/d_pct_cdf_train.csv                   用 train split 冻结的 D_pct 查表
    configs/unit_prompt_probe_config.yaml         固定的 4 个 object prompt 与 probe 配置

用法（工程根目录）：
    python scripts/run_query_audit.py
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.query_audit import (  # noqa: E402
    Lexicon,
    audit_queries,
    build_unit_masks,
    candidate_count,
    d_pct,
    freeze_d_pct,
    load_ontology,
    load_scene_labels,
)


try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


SCAN_ROOT = ROOT / "data" / "scannet" / "raw" / "scans"
LABEL_TSV = ROOT / "data" / "scannet" / "raw" / "scannetv2-labels.combined.tsv"
DESCRIPTIONS = {
    "train": ROOT / "data" / "scenedepict" / "3D_Text_Retrv_train_final_sorted.json",
    "val": ROOT / "data" / "scenedepict" / "3D_Text_Retrv_val_final_sorted.json",
}
SCENE_LIST = ROOT / "configs" / "prototype_scenes.txt"


def read_scene_list(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        entries.append((parts[0], parts[1] if len(parts) > 1 else ""))
    return entries


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    gallery_entries = read_scene_list(SCENE_LIST)
    gallery = [scene for scene, _ in gallery_entries]
    split_of = dict(gallery_entries)
    train_scenes = {s for s in gallery if split_of[s] == "train"}

    print(f"gallery: {len(gallery)} 场景（train {len(train_scenes)} / val {len(gallery) - len(train_scenes)}）")

    ontology = load_ontology(LABEL_TSV)
    gallery_labels = load_scene_labels(SCAN_ROOT, gallery)
    print(f"标签本体 {len(ontology)} 类；gallery 内出现的标签 {len(set().union(*gallery_labels.values()))} 类")

    # 诊断对照：用全部 705 个已下标注的场景作 reference gallery
    reference_scenes = sorted(
        p.name for p in SCAN_ROOT.iterdir() if (p / f"{p.name}.aggregation.json").exists()
    )
    reference_labels = load_scene_labels(SCAN_ROOT, reference_scenes)
    print(f"reference gallery（仅诊断用）: {len(reference_scenes)} 场景")

    lexicon = Lexicon.build(ontology)
    gallery_masks = build_unit_masks(gallery_labels, lexicon)
    reference_masks = build_unit_masks(reference_labels, lexicon)
    print(
        f"词典短语数 {len(lexicon.phrase_map)}；单复数等价类 {len(lexicon.equivalence)}；"
        f"剔除同形词 {len(lexicon.dropped_homographs)} 个"
    )

    records: list[dict] = []
    for split, path in DESCRIPTIONS.items():
        wanted = {s for s in gallery if split_of[s] == split}
        for item in json.loads(path.read_text(encoding="utf-8")):
            if item["scene_id"] in wanted:
                records.append(item)
    print(f"待审 query {len(records)} 条")

    rows = audit_queries(
        records,
        gallery_labels,
        lexicon,
        gallery_masks,
        reference_masks=reference_masks,
        reference_size=len(reference_scenes),
    )
    usable_records = [
        records[index]
        for index, row in enumerate(rows)
        if row["all_mapped_units_present_in_gt"]
    ]

    # 冻结 train-referenced D_pct 并逐条查表
    cdf = freeze_d_pct(rows, train_scenes)
    for row in rows:
        key = "M=1" if row["M"] == 1 else "M=2" if row["M"] == 2 else "M>=3"
        row["D_pct_train"] = d_pct(row["D_abs_20"], cdf[key])
        row["split"] = split_of[row["scene_id"]]

    rows.sort(key=lambda r: (r["scene_id"], r["query_id"]))
    for index, row in enumerate(rows):
        row["query_id"] = index

    fields = [
        "query_id", "scene_id", "split", "M", "mapped_units",
        "all_mapped_units_present_in_gt", "missing_units", "near_miss_units",
        "candidate_count_20", "D_abs_20", "D_pct_train",
        "candidate_count_ref", "D_abs_ref", "candidate_scenes_20",
        "description", "manual_review",
    ]
    write_csv(ROOT / "outputs" / "tables" / "query_mapping_audit.csv", rows, fields)

    # ---- Data Health Table ----
    total = len(rows)
    mapped_rows = [r for r in rows if r["M"] > 0]
    usable = [r for r in rows if r["all_mapped_units_present_in_gt"]]
    d20 = [float(r["D_abs_20"]) for r in usable if r["D_abs_20"] != ""]
    cand20 = [int(r["candidate_count_20"]) for r in usable]
    controlled_path = ROOT / "outputs" / "tables" / "controlled_queries.csv"
    controlled_rows = []
    if controlled_path.exists():
        with controlled_path.open(encoding="utf-8", newline="") as handle:
            controlled_rows = list(csv.DictReader(handle))
    controlled_candidates = [
        int(r["candidate_count"]) for r in controlled_rows if r.get("candidate_count")
    ]
    controlled_d = [
        float(r["D_abs"]) for r in controlled_rows if r.get("D_abs")
    ]

    health = [
        {
            "subset": f"Full natural queries ({len(gallery)}-scene gallery)",
            "scenes": len(gallery),
            "queries": total,
            "map_rate": round(len(mapped_rows) / total, 4),
            "usable_rate": round(len(usable) / total, 4),
            "median_abs_candidate_count": statistics.median(cand20),
            "median_D_abs": round(statistics.median(d20), 4),
            "status": "gate0_audit",
        },
        {
            "subset": "Object-groundable natural subset",
            "scenes": len(gallery),
            "queries": len(usable),
            "map_rate": round(len(usable) / total, 4),
            "usable_rate": 1.0,
            "median_abs_candidate_count": statistics.median(cand20),
            "median_D_abs": round(statistics.median(d20), 4),
            "status": "gate0_audit",
        },
        {
            "subset": "Controlled object queries (fallback)",
            "scenes": len(gallery),
            "queries": len(controlled_rows),
            "map_rate": 1.0 if controlled_rows else "",
            "usable_rate": 1.0 if controlled_rows else "",
            "median_abs_candidate_count": (
                statistics.median(controlled_candidates) if controlled_candidates else ""
            ),
            "median_D_abs": (
                round(statistics.median(controlled_d), 4) if controlled_d else ""
            ),
            "status": "built" if controlled_rows else "not_built_yet",
        },
    ]
    write_csv(ROOT / "outputs" / "tables" / "gate0_data_health.csv", health)

    # ---- 按 M 分层的判别性统计 ----
    stats_rows = []
    for key, values in (
        ("M=1", [r for r in usable if r["M"] == 1]),
        ("M=2", [r for r in usable if r["M"] == 2]),
        ("M>=3", [r for r in usable if r["M"] >= 3]),
        ("ALL", usable),
    ):
        dvals = [float(r["D_abs_20"]) for r in values if r["D_abs_20"] != ""]
        cvals = [int(r["candidate_count_20"]) for r in values]
        stats_rows.append(
            {
                "stratum": key,
                "queries": len(values),
                "median_M": statistics.median([r["M"] for r in values]) if values else "",
                "candidate_count_eq1": sum(1 for c in cvals if c == 1),
                "candidate_count_geq2": sum(1 for c in cvals if c >= 2),
                "candidate_count_median": statistics.median(cvals) if cvals else "",
                "D_abs_min": round(min(dvals), 4) if dvals else "",
                "D_abs_median": round(statistics.median(dvals), 4) if dvals else "",
                "D_abs_max": round(max(dvals), 4) if dvals else "",
            }
        )
    write_csv(ROOT / "outputs" / "tables" / "query_discriminability_stats.csv", stats_rows)

    # ---- gallery 规模 -> 判别性曲线 ----
    # usable 集合只取决于 query 自己所在场景的标注是否齐全，与 gallery 规模无关，
    # 所以可以固定同一批 usable query，只改 gallery 大小，直接看 |C_ann| 怎么长。
    curve_rows = []
    pool = [s for s in reference_scenes if s not in gallery]
    for size in (20, 40, 60, 80, 100, 150, 200, 300, 500, len(reference_scenes)):
        if size < len(gallery) or size > len(reference_scenes):
            continue
        subset = list(gallery) + pool[: size - len(gallery)]
        if len(subset) != size:
            continue
        subset_masks = build_unit_masks({s: reference_labels[s] for s in subset}, lexicon)
        counts = [
            candidate_count(lexicon.extract(record["description"]), subset_masks, size)
            for record in usable_records
        ]
        curve_rows.append(
            {
                "gallery_size": size,
                "usable_queries": len(counts),
                "C_ann_median": statistics.median(counts),
                "C_ann_mean": round(statistics.mean(counts), 2),
                "C_ann_max": max(counts),
                "queries_with_C_ann_ge2": sum(1 for c in counts if c >= 2),
                "fraction_ge2": round(sum(1 for c in counts if c >= 2) / len(counts), 4),
            }
        )
    write_csv(ROOT / "outputs" / "tables" / "gallery_size_curve.csv", curve_rows)

    # ---- 冻结 D_pct 查表 ----
    cdf_rows = []
    for stratum, values in cdf.items():
        for rank, value in enumerate(values, start=1):
            cdf_rows.append(
                {
                    "stratum": stratum,
                    "rank": rank,
                    "n_train": len(values),
                    "D_abs_value": round(value, 6),
                    "empirical_cdf": round(rank / len(values), 6),
                }
            )
    write_csv(ROOT / "configs" / "d_pct_cdf_train.csv", cdf_rows)

    # ---- unit prompt probe 配置骨架 ----
    probe_config = f"""# Unit-Semantic Probe 配置（Gate 0 产出，第 2–3 周用 B_zero 预跑，第 4 周用 B_full 正式跑）
# 模板集合与选择规则必须在本文件里冻结；validation/test 不再改。

prompt_templates:
  T1: "{{object}}"
  T2: "a {{object}}"
  T3: "a room containing a {{object}}"
  T4: "there is a {{object}} in the room"

prompt_selection:
  rule: "先剔除 Probe A/B 明显无效的模板，再在剩余模板中选 Probe C candidate-internal signal 最稳定者"
  frozen_split: train
  frozen_after: "B_full checkpoint 完成时（第 4 周）"

probe_a:
  metric: [AUROC, AP]
  aggregation: per-object 与 macro average
  label: "y_i^(o) = I[o in O(P_i^full)]"

probe_b:
  metric: "Spearman(delta_a, r_o^(t)) per scene/object"
  negative_controls: "每场景从完整标注里采 K 个确实不存在的对象"
  K: 5
  bootstrap: paired scene-cluster

probe_c:
  eligible: "|C_ann(q)| >= 2 的 train/validation query"
  metric: "PairAcc_unit = P[a_bar(i*) > a_bar(j)]"

gate0_audit:
  gallery_scenes: {len(gallery)}
  queries: {total}
  map_rate: {round(len(mapped_rows) / total, 4)}
  usable_rate: {round(len(usable) / total, 4)}
  frozen_D_pct_source: configs/d_pct_cdf_train.csv
"""
    (ROOT / "configs" / "unit_prompt_probe_config.yaml").write_text(
        probe_config, encoding="utf-8"
    )

    print(f"\nMapRate {len(mapped_rows)}/{total} = {len(mapped_rows) / total:.1%}")
    print(f"usable  {len(usable)}/{total} = {len(usable) / total:.1%}")
    print(f"|C_ann| 中位数 {statistics.median(cand20)}，D_abs 中位数 {statistics.median(d20):.3f}")
    print(f"其中 |C_ann| >= 2 的 usable query：{sum(1 for c in cand20 if c >= 2)} 条")
    print("\n按 M 分层：")
    for row in stats_rows:
        print(
            f"  {row['stratum']:>5}: n={row['queries']:>3}  |C_ann|中位={row['candidate_count_median']}"
            f"  D_abs中位={row['D_abs_median']}"
        )
    print("\n产出：")
    for rel in (
        "outputs/tables/query_mapping_audit.csv",
        "outputs/tables/gate0_data_health.csv",
        "outputs/tables/query_discriminability_stats.csv",
        "configs/d_pct_cdf_train.csv",
        "configs/unit_prompt_probe_config.yaml",
    ):
        print(f"  {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
