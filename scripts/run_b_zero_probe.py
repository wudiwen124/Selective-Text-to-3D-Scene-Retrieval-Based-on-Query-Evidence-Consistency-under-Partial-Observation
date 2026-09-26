"""用真正的 B_zero（OpenShape PointBERT）跑 Probe A / C。

这是计划里第 2–3 周允许的工程冒烟测试：B_zero 不进论文主表，只用来验证
probe 代码路径、淘汰明显无效的 prompt 模板、并提前看 object-presence 语义。

用法（dl 环境）：
    dl\\python.exe scripts\\run_b_zero_probe.py --prompt T2

产出：
    data/interim/b_zero_scene_features.npz      150 个 gallery 场景的 512 维特征
    outputs/tables/unit_probe_a_b_zero.csv
    outputs/logs/b_zero_probe.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.b_zero import encode_point_clouds, load_b_zero  # noqa: E402
from t3sr.query_audit import Lexicon, load_ontology, load_scene_labels  # noqa: E402
from t3sr.scannet_io import read_ply_vertices_rgb  # noqa: E402
from t3sr.unit_probe import EmbeddingBackbone, probe_a, probe_c  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


SCAN_ROOT = ROOT / "data" / "scannet" / "raw" / "scans"
SCENE_LIST = ROOT / "configs" / "prototype_scenes.txt"
UNIT_FEATURES = ROOT / "data" / "interim" / "clip_text_embeddings.npz"
SCENE_FEATURES = ROOT / "data" / "interim" / "b_zero_scene_features.npz"
CONTROLLED = ROOT / "outputs" / "tables" / "controlled_queries.csv"
POINTS = 4096


def scene_features(gallery: list[str], rng: np.random.Generator) -> np.ndarray:
    if SCENE_FEATURES.exists():
        payload = np.load(SCENE_FEATURES, allow_pickle=True)
        cached = {str(s): v for s, v in zip(payload["scene_ids"], payload["features"])}
        if all(scene in cached for scene in gallery):
            print(f"复用缓存的场景特征：{SCENE_FEATURES.name}")
            return np.stack([cached[scene] for scene in gallery])

    model, report = load_b_zero()
    print(
        f"B_zero 加载：{report['parameters_millions']}M 参数，"
        f"逐键匹配 {report['exact_match']}"
    )
    clouds, colors = [], []
    for index, scene in enumerate(gallery, start=1):
        xyz, rgb = read_ply_vertices_rgb(
            SCAN_ROOT / scene / f"{scene}_vh_clean_2.ply"
        )
        pick = rng.choice(len(xyz), POINTS, replace=len(xyz) < POINTS)
        points = xyz[pick].astype(np.float32)
        points = points - points.mean(axis=0, keepdims=True)
        points = points / max(float(np.linalg.norm(points, axis=1).max()), 1e-8)
        clouds.append(points)
        colors.append(rgb[pick].astype(np.float32))
        if index % 25 == 0 or index == len(gallery):
            print(f"  已读取 {index}/{len(gallery)} 个场景", flush=True)

    features = encode_point_clouds(
        model, np.stack(clouds), np.stack(colors), batch_size=4
    )
    SCENE_FEATURES.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SCENE_FEATURES, scene_ids=np.array(gallery), features=features
    )
    return features


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompt", default="T2")
    parser.add_argument("--min-positives", type=int, default=5)
    args = parser.parse_args()

    gallery = [
        line.split()[0]
        for line in SCENE_LIST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    rng = np.random.default_rng(20260926)
    started = time.perf_counter()
    scenes = scene_features(gallery, rng)

    payload = np.load(UNIT_FEATURES, allow_pickle=True)
    units = [str(u) for u in payload["units"]]
    prompt_names = [str(p) for p in payload["prompt_names"]]
    unit_matrix = payload["unit_embeddings"][prompt_names.index(args.prompt)]
    print(f"场景特征 {scenes.shape}，unit 文本特征 {unit_matrix.shape}（模板 {args.prompt}）")

    scene_labels = load_scene_labels(SCAN_ROOT, gallery)
    backbone = EmbeddingBackbone(gallery, scenes, units, unit_matrix)
    lexicon = Lexicon.build(
        load_ontology(ROOT / "data" / "scannet" / "raw" / "scannetv2-labels.combined.tsv")
    )
    rows, macro = probe_a(
        backbone, units, gallery, scene_labels,
        min_positives=args.min_positives, lexicon=lexicon,
    )
    print(
        f"\nProbe A [B_zero]: 评分 {macro['units_scored']} 个 unit，"
        f"macro AUROC {macro['macro_auroc']}，macro AP {macro['macro_ap']}，"
        f"中位 AUROC {macro['median_auroc']}"
    )
    table = ROOT / "outputs" / "tables" / "unit_probe_a_b_zero.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["unit", "positives", "auroc", "average_precision", "status"]
        )
        writer.writeheader()
        writer.writerows(rows)

    result = None
    if CONTROLLED.exists():
        controlled = list(csv.DictReader(CONTROLLED.open(encoding="utf-8")))
        queries = []
        for row in controlled:
            picked = [u for u in row["mapped_units"].split("|") if u in units]
            if len(picked) == int(row["template_M"]):
                queries.append(
                    {
                        "query_id": row["query_id"],
                        "scene_id": row["scene_id"],
                        "units": picked,
                        "candidates": [s for s in row["candidate_scenes"].split("|") if s],
                    }
                )
        result = probe_c(backbone, queries, gallery)
        print(
            f"Probe C [B_zero]: query {result['queries_used']}，"
            f"pair 比较 {result['pair_comparisons']}，"
            f"PairAcc {result['pair_accuracy']}（随机 0.5）"
        )

    log = ROOT / "outputs" / "logs"
    log.mkdir(parents=True, exist_ok=True)
    (log / "b_zero_probe.json").write_text(
        json.dumps(
            {
                "prompt": args.prompt,
                "scenes": len(gallery),
                "probe_a": macro,
                "probe_c": {k: v for k, v in (result or {}).items() if k != "per_query"},
                "elapsed_seconds": round(time.perf_counter() - started, 1),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n逐 unit 结果 -> {table}\n总耗时 {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
