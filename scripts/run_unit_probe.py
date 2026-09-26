"""跑 Unit-Semantic Probe（先做 Probe A / C 的冒烟，Probe B 待 B_full）。

用法（工程根目录，需先用 dl 环境跑过 extract_text_embeddings.py）：
    python scripts/run_unit_probe.py --prompt T2

产出：
    outputs/tables/unit_probe_a_<backbone>.csv    逐 unit 的 AUROC/AP
    outputs/tables/unit_probe_summary.csv         各 backbone 的 macro 指标
    outputs/logs/unit_probe_summary.json

**关于 B_zero 的诚实说明**：计划里的 B_zero 是 OpenShape PointBERT + CLIP。
实测两个障碍：(1) 官方发布的 OpenShape_code 仓库里只有 pointnet / dgcnn /
pointmlp / pointnext，不含 PointBERT 实现；(2) 我们的 PLY reader 只读 xyz，
而该 checkpoint 是 rgb 版本，需要颜色与单位球归一化。因此这里先用三个
可控 backbone 把 probe 代码路径跑通（正对照 / 真实文本基线 / 负对照），
正式 Probe A/B/C 仍按计划用 B_full 执行。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.query_audit import Lexicon, load_ontology, load_scene_labels  # noqa: E402
from t3sr.unit_probe import (  # noqa: E402
    EmbeddingBackbone,
    OracleEmbeddingBackbone,
    RandomScoreBackbone,
    probe_a,
    probe_c,
)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


SCAN_ROOT = ROOT / "data" / "scannet" / "raw" / "scans"
EMBEDDINGS = ROOT / "data" / "interim" / "clip_text_embeddings.npz"
CONTROLLED = ROOT / "outputs" / "tables" / "controlled_queries.csv"
SCENE_LIST = ROOT / "configs" / "prototype_scenes.txt"


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompt", default="T2", help="使用哪个固定模板（T1..T4）")
    parser.add_argument("--min-positives", type=int, default=5)
    args = parser.parse_args()

    gallery = [
        line.split()[0]
        for line in SCENE_LIST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    payload = np.load(EMBEDDINGS, allow_pickle=True)
    scene_ids = [str(s) for s in payload["scene_ids"]]
    units = [str(u) for u in payload["units"]]
    prompt_names = [str(p) for p in payload["prompt_names"]]
    if args.prompt not in prompt_names:
        print(f"模板必须是 {prompt_names} 之一", file=sys.stderr)
        return 1
    unit_embeddings = payload["unit_embeddings"][prompt_names.index(args.prompt)]
    scene_embeddings = payload["scene_embeddings"]
    scene_labels = load_scene_labels(SCAN_ROOT, gallery)
    lexicon = Lexicon.build(load_ontology(ROOT / 'data' / 'scannet' / 'raw' / 'scannetv2-labels.combined.tsv'))
    print(f"gallery {len(scene_ids)} 场景，object unit {len(units)} 个，模板 {args.prompt}")
    print(f"  模板文本示例：{args.prompt}('{units[0]}')")

    backbones = {
        "oracle": OracleEmbeddingBackbone(scene_labels, units, lexicon=lexicon),
        "desc-clip": EmbeddingBackbone(scene_ids, scene_embeddings, units, unit_embeddings),
        "random": RandomScoreBackbone(scene_ids, units, seed=20260925),
    }

    summary_rows: list[dict] = []
    for name, backbone in backbones.items():
        rows, macro = probe_a(
        backbone, units, scene_ids, scene_labels,
        min_positives=args.min_positives, lexicon=lexicon,
    )
        write_csv(
            ROOT / "outputs" / "tables" / f"unit_probe_a_{name}.csv",
            rows,
            ["unit", "positives", "auroc", "average_precision", "status"],
        )
        summary_rows.append({"backbone": name, "probe": "A", **macro})
        print(
            f"  Probe A [{name}]: 评分 {macro['units_scored']} 个 unit，"
            f"macro AUROC {macro['macro_auroc']}，macro AP {macro['macro_ap']}"
        )

    # ---- Probe C：用 controlled 子集（annotation-matched hard candidates）----
    if CONTROLLED.exists():
        controlled = list(csv.DictReader(CONTROLLED.open(encoding="utf-8")))
        queries = []
        for row in controlled:
            units_in_query = [u for u in row["mapped_units"].split("|") if u in units]
            if len(units_in_query) != int(row["template_M"]):
                continue  # 该 query 的某个 unit 不在文本特征表里
            queries.append(
                {
                    "query_id": row["query_id"],
                    "scene_id": row["scene_id"],
                    "units": units_in_query,
                    "candidates": [s for s in row["candidate_scenes"].split("|") if s],
                }
            )
        print(f"\nProbe C：{len(queries)}/{len(controlled)} 条 controlled query 可用")
        for name in ("oracle", "desc-clip", "random"):
            result = probe_c(backbones[name], queries, scene_ids)
            summary_rows.append(
                {
                    "backbone": name,
                    "probe": "C",
                    "units_scored": result["queries_used"],
                    "macro_auroc": result["pair_accuracy"],
                    "macro_ap": "",
                    "median_auroc": "",
                }
            )
            print(
                f"  Probe C [{name}]: query {result['queries_used']}，"
                f"pair 比较 {result['pair_comparisons']}，"
                f"PairAcc {result['pair_accuracy']}（随机水平 0.5）"
            )

    fields = ["backbone", "probe", "units_scored", "units_skipped", "macro_auroc", "macro_ap", "median_auroc"]
    write_csv(ROOT / "outputs" / "tables" / "unit_probe_summary.csv", summary_rows, fields)
    log = ROOT / "outputs" / "logs"
    log.mkdir(parents=True, exist_ok=True)
    (log / "unit_probe_summary.json").write_text(
        json.dumps({"prompt": args.prompt, "rows": summary_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n汇总表：outputs/tables/unit_probe_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
