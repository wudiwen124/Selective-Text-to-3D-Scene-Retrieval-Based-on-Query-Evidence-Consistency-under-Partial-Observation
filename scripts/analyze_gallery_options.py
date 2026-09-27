"""比较不同 gallery 方案的「标注判别性」，用于决定怎么修训练/评测重叠问题。

背景：现在的 150-scene gallery 里有 120 个是 SceneDepict train 场景，模型训练时见过
→ 评测泄漏（见 `docs/gallery_split_alignment.md`）。两个修法各有代价：

* 方案 A：把 120 个 gallery 场景从训练集剔除（564 → 444），gallery 保持 150 不变；
* 方案 B：**只从 val split 里选 gallery**（训练集一点不动），gallery 规模会变小。

方案 B 到底能有多大？本脚本用 ScanNet 官方索引（`.sens` 体积）+ 标注丰富度
（`aggregation.json` 的 distinct instance category 数）枚举可选规模，
再用与 Gate-0 完全相同的词典与度量（`src/t3sr/query_audit.py`）算出每个候选
gallery 的判别性，避免"拍脑袋说 64 够用"。

用法：
    python scripts/analyze_gallery_options.py                # 列出所有候选规模并评测
    python scripts/analyze_gallery_options.py --sizes 30 64 80
"""

from __future__ import annotations

import argparse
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
    load_ontology,
    load_scene_labels,
)

SCAN_ROOT = ROOT / "data" / "scannet" / "raw" / "scans"
LABEL_TSV = ROOT / "data" / "scannet" / "raw" / "scannetv2-labels.combined.tsv"
SIZE_PROBE = ROOT / "outputs" / "tables" / "scannet_sens_size_probe.csv"
DESCRIPTIONS = {
    "train": ROOT / "data" / "scenedepict" / "3D_Text_Retrv_train_final_sorted.json",
    "val": ROOT / "data" / "scenedepict" / "3D_Text_Retrv_val_final_sorted.json",
}
CURRENT_GALLERY = ROOT / "configs" / "prototype_scenes.txt"
CAPTIONS_PER_SCENE = 10


def scenes_of(split: str) -> list[str]:
    data = json.loads(DESCRIPTIONS[split].read_text(encoding="utf-8"))
    out: list[str] = []
    for i in range(0, len(data), CAPTIONS_PER_SCENE):
        sid = data[i]["scene_id"]
        if not out or out[-1] != sid:
            out.append(sid)
    return out


def sens_mb() -> dict[str, float]:
    rows = csv.DictReader(SIZE_PROBE.open(encoding="utf-8"))
    return {r["scene_id"]: int(r["bytes"]) / 1e6 for r in rows if r.get("bytes")}


def richness(scene: str) -> int:
    path = SCAN_ROOT / scene / f"{scene}.aggregation.json"
    if not path.exists():
        return 0
    return len({g["label"] for g in json.loads(path.read_text(encoding="utf-8"))["segGroups"]})


def val_only_candidates(min_categories: int, max_mb: float | None) -> list[str]:
    sizes = sens_mb()
    out = []
    for scene in scenes_of("val"):
        mb = sizes.get(scene)
        if mb is None or mb < 300 or (max_mb is not None and mb > max_mb):
            continue
        if richness(scene) < min_categories:
            continue
        out.append(scene)
    return out


def evaluate(gallery: list[str], lexicon: Lexicon, ontology_size: int) -> dict:
    labels = load_scene_labels(SCAN_ROOT, gallery)
    masks = build_unit_masks(labels, lexicon)
    wanted = set(gallery)
    records = []
    for split in ("train", "val"):
        for item in json.loads(DESCRIPTIONS[split].read_text(encoding="utf-8")):
            if item["scene_id"] in wanted:
                records.append(item)
    rows = audit_queries(records, labels, lexicon, masks)
    mapped = [r for r in rows if r["M"] > 0]
    usable = [r for r in rows if r["all_mapped_units_present_in_gt"]]
    counts = [r["candidate_count_20"] for r in usable]
    dabs = [float(r["D_abs_20"]) for r in usable if r["D_abs_20"] != ""]
    return {
        "n_scenes": len(gallery),
        "n_train_scenes": sum(1 for s in gallery if s in set(scenes_of("train"))),
        "n_queries": len(rows),
        "map_rate": len(mapped) / max(len(rows), 1),
        "usable": len(usable),
        "usable_rate": len(usable) / max(len(rows), 1),
        "cand_median": statistics.median(counts) if counts else 0,
        "cand_mean": statistics.fmean(counts) if counts else 0,
        "cand_ge2": sum(1 for c in counts if c >= 2),
        "cand_ge2_share": sum(1 for c in counts if c >= 2) / max(len(counts), 1),
        "dabs_median": statistics.median(dabs) if dabs else float("nan"),
        "value_per_scene": (sum(1 for c in counts if c >= 2)) / len(gallery),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="*", type=int, default=None,
                    help="只评测这些规模的纯 val gallery")
    ap.add_argument("--min-categories", type=int, default=12)
    ap.add_argument("--sweep", action="store_true",
                    help="扫「保留全部 30 个 val + 只保留 N 个 train 场景」的折中方案，"
                         "N 从 0 到 120；用来在「训练数据损失」与「主分析样本量」之间选工作点")
    args = ap.parse_args()

    lexicon = Lexicon.build(load_ontology(LABEL_TSV))
    print(f"词典短语 {len(lexicon.phrase_map)}；单复数等价类 {len(lexicon.equivalence)}")

    current = [(l.split("\t")[0], l.split("\t")[1]) for l in
               CURRENT_GALLERY.read_text(encoding="utf-8").splitlines()
               if l.strip() and not l.startswith("#")]
    plans: list[tuple[str, list[str]]] = [("现状 150（120 train + 30 val，**有泄漏**）",
                                          [s for s, _ in current])]

    sizes = sens_mb()
    for cap, label in ((1200, "≤1200MB"), (None, "不限体积")):
        pool = val_only_candidates(args.min_categories, cap)
        n = len(pool)
        if args.sizes and n not in args.sizes:
            continue
        new = [s for s in pool if s not in {x for x, _ in current}]
        gb = sum(sizes[s] for s in new) / 1000
        plans.append((f"纯 val {n} 个（{label}，干净；还需下载 {len(new)} 个 / {gb:.1f} GB）", pool))

    if args.sweep:
        train_part = [s for s, sp in current if sp == "train"]
        val_part = [s for s, sp in current if sp == "val"]
        for n in (0, 30, 60, 90, 120):
            # 取冻结名单里等间隔的 N 个 train 场景，避免只取到 id 靠前的
            if n == 0:
                subset = []
            elif n >= len(train_part):
                subset = list(train_part)
            else:
                step = (len(train_part) - 1) / (n - 1)
                subset = [train_part[round(i * step)] for i in range(n)]
            gallery = val_part + subset
            plans.append((f"折中：30 val + {len(subset)} train（训练集只需让出 {len(subset)} 个）", gallery))

    print()
    head = f"{'方案':52s} {'场景':>4s} {'query':>6s} {'MapRate':>8s} {'usable':>7s} " \
           f"{'|C|中位':>8s} {'|C|≥2':>7s} {'D_abs中位':>10s} {'≥2/场景':>8s}"
    print(head)
    print("-" * len(head.encode("gbk", "ignore").decode("gbk")))
    results = []
    for label, gallery in plans:
        m = evaluate(gallery, lexicon, 0)
        results.append((label, m))
        name = label if len(label) <= 52 else label[:50] + ".."
        print(f"{name:52s} {m['n_scenes']:>4d} {m['n_queries']:>6d} "
              f"{m['map_rate']:>8.1%} {m['usable']:>7d} {m['cand_median']:>8.1f} "
              f"{m['cand_ge2']:>7d} {m['dabs_median']:>10.3f} {m['value_per_scene']:>8.2f}")

    if args.sweep:
        print("\n折中方案明细（训练集 = 564 减去让出的 train 场景数）：")
        for label, m in results:
            if "折中" in label:
                held = int(label.split("+ ")[1].split(" train")[0])
                print(f"  gallery {m['n_scenes']:>3d}（训练集 {564 - held}）→ usable {m['usable']:>3d}, "
                      f"|C|≥2 {m['cand_ge2']:>3d}, |C|中位 {m['cand_median']:.1f}, D_abs中位 {m['dabs_median']:.3f}")


if __name__ == "__main__":
    main()
