"""用已训练的文本投影 + 真实 grid 特征跑 Probe A（比 desc-clip 更有意义）。

desc-clip 基线用的是"场景描述文本"，没有 3D 信息。这里把场景侧换成真实的
SceneDepict grid 特征（RoMa 的点云侧特征），文本侧走训练好的投影头，于是
Probe A 真正测的是"3D 场景特征能不能承载物体存在语义"。

用法（dl 环境）：
    dl\\python.exe scripts\\probe_with_reference.py --checkpoint data/processed/b_full_reference_long.pt
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.dual_encoder import TextProjection  # noqa: E402
from t3sr.query_audit import Lexicon, load_ontology, load_scene_labels  # noqa: E402
from t3sr.unit_probe import EmbeddingBackbone, probe_a, probe_c  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


SCAN_ROOT = ROOT / "data" / "scannet" / "raw" / "scans"
UNIT_FEATURES = ROOT / "data" / "interim" / "clip_text_embeddings.npz"
GRID = ROOT / "data" / "scenedepict" / "3D_Text_Retrv_grid_train.npy"
GRID_VAL = ROOT / "data" / "scenedepict" / "3D_Text_Retrv_grid_val.npy"
CAPTION_SCENES = ROOT / "data" / "interim" / "caption_features.npz"
CONTROLLED = ROOT / "outputs" / "tables" / "controlled_queries.csv"
SCENE_LIST = ROOT / "configs" / "prototype_scenes.txt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default="T2")
    parser.add_argument("--min-positives", type=int, default=5)
    parser.add_argument("--tag", default="reference")
    args = parser.parse_args()

    entries = [
        line.split()
        for line in SCENE_LIST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    gallery = [e[0] for e in entries]
    split_of = {e[0]: e[1] for e in entries}

    # 场景侧：grid 特征按 split 的升序 id 对齐（与 extract_caption_features 同一规则）
    payload = np.load(CAPTION_SCENES, allow_pickle=True)
    grid_rows: dict[str, np.ndarray] = {}
    for split in ("train", "val"):
        ids = [str(s) for s in payload[f"{split}_scene_ids"]]
        grid = np.load(GRID if split == "train" else GRID_VAL, mmap_mode="r")
        row_of = {scene: i for i, scene in enumerate(ids)}
        wanted = [(s, row_of[s]) for s in gallery if split_of[s] == split]
        pooled = np.stack(
            [np.asarray(grid[r], dtype=np.float32).mean(axis=0) for _, r in wanted]
        )
        for (scene, _), vector in zip(wanted, pooled):
            grid_rows[scene] = vector
    scene_matrix = np.stack([grid_rows[s] for s in gallery])
    scene_matrix /= np.maximum(np.linalg.norm(scene_matrix, axis=1, keepdims=True), 1e-8)

    # 文本侧：CLIP unit prompt 特征经训练好的投影头
    unit_payload = np.load(UNIT_FEATURES, allow_pickle=True)
    units = [str(u) for u in unit_payload["units"]]
    prompt_names = [str(p) for p in unit_payload["prompt_names"]]
    unit_raw = unit_payload["unit_embeddings"][prompt_names.index(args.prompt)]

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state = checkpoint["text_tower"]
    out_dim = state["net.3.weight"].shape[0]
    tower = TextProjection(out_dim=out_dim)
    tower.load_state_dict(state)
    tower.eval()
    with torch.no_grad():
        unit_matrix = tower(torch.tensor(unit_raw, dtype=torch.float32)).numpy()
    print(f"检查点 {args.checkpoint.name}：场景 {scene_matrix.shape}，unit {unit_matrix.shape}")

    scene_labels = load_scene_labels(SCAN_ROOT, gallery)
    backbone = EmbeddingBackbone(gallery, scene_matrix, units, unit_matrix)
    lexicon = Lexicon.build(
        load_ontology(ROOT / "data" / "scannet" / "raw" / "scannetv2-labels.combined.tsv")
    )
    rows, macro = probe_a(
        backbone, units, gallery, scene_labels,
        min_positives=args.min_positives, lexicon=lexicon,
    )
    print(
        f"Probe A [{args.tag}]: 评分 {macro['units_scored']} 个 unit，"
        f"macro AUROC {macro['macro_auroc']}，macro AP {macro['macro_ap']}"
    )

    table = ROOT / "outputs" / "tables" / f"unit_probe_a_{args.tag}.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["unit", "positives", "auroc", "average_precision", "status"]
        )
        writer.writeheader()
        writer.writerows(rows)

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
            f"Probe C [{args.tag}]: query {result['queries_used']}，"
            f"pair 比较 {result['pair_comparisons']}，"
            f"PairAcc {result['pair_accuracy']}（随机 0.5）"
        )
    print(f"逐 unit 结果 -> {table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
