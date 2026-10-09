"""对比「真实 .sens 导出的 partial」与「mesh 仿真 partial」的统计口径，定位域差。

对每个 gallery 场景、每个 stage 计算：
  * `mesh_hit`   : 点落在 mesh 体素内的比例（精确命中）
  * `mesh_near`  : 点落在 mesh 体素 26 邻域内的比例（容差命中；真实流水线里
                   `final_partial_precision` 就是这一类口径）
  * `span`       : 点云包围盒对角线（归一化后）
  * `above_floor`: z 的相对分布（是否像真实扫描那样贴地）

输出一张对比表 + json，用来说明"仿真还差什么"。

用法：python scripts/diagnose_partial_domain_gap.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.partial_scene import NEIGHBOR_OFFSETS_26  # noqa: E402
from t3sr.scannet_io import (  # noqa: E402
    pack_voxels,
    read_axis_alignment,
    read_ply_vertices_rgb,
    transform_points,
    voxel_indices,
)

SCAN_ROOT = ROOT / "data" / "scannet" / "raw" / "scans"
STAGES = ("stage20", "stage40", "stage60", "stage80", "final")
VOXEL = 0.05


def read_list(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split()[0])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-dir", default=str(ROOT / "data" / "processed" / "partial_clouds"))
    ap.add_argument("--synth-dir", default=str(ROOT / "data" / "processed" / "synth_partials"))
    ap.add_argument("--gallery", default=str(ROOT / "configs" / "prototype_scenes.txt"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "distill" / "domain_gap.json"))
    ap.add_argument("--limit", type=int, default=None,
                    help="只用前 N 个 gallery 场景（标定时让真实/仿真在同一批场景上对比）")
    args = ap.parse_args()

    gallery = read_list(Path(args.gallery))
    if args.limit:
        gallery = gallery[: args.limit]
    rows: dict[str, dict[str, list[float]]] = {}
    for scene in gallery:
        scene_dir = SCAN_ROOT / scene
        mesh = transform_points(
            read_ply_vertices_rgb(scene_dir / f"{scene}_vh_clean_2.ply")[0],
            read_axis_alignment(scene_dir / f"{scene}.txt"),
        )
        center = mesh.mean(axis=0, keepdims=True)
        scale = float(np.linalg.norm(mesh - center, axis=1).max()) or 1.0
        codes = pack_voxels(voxel_indices(mesh, VOXEL))
        idx_all = np.column_stack([
            (codes >> np.uint64(42)) & np.uint64((1 << 21) - 1),
            (codes >> np.uint64(21)) & np.uint64((1 << 21) - 1),
            codes & np.uint64((1 << 21) - 1),
        ]).astype(np.int64) - (1 << 20)
        neighborhoods = []
        for off in NEIGHBOR_OFFSETS_26:
            shifted = idx_all + np.asarray(off, dtype=np.int64)
            shifted = shifted + (1 << 20)
            packed = ((shifted[:, 0].astype(np.uint64) << np.uint64(42))
                      | (shifted[:, 1].astype(np.uint64) << np.uint64(21))
                      | shifted[:, 2].astype(np.uint64))
            neighborhoods.append(np.unique(packed))
        near_codes = np.unique(np.concatenate(neighborhoods))

        for stage in STAGES:
            for tag, base in (("real", Path(args.real_dir)), ("synth", Path(args.synth_dir))):
                p = base / f"{scene}.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                key = f"{stage}_xyz"
                if key not in z:
                    continue
                xyz = z[key].astype(np.float64)
                # 还原到世界坐标（两边都用完整 mesh 的中心/尺度归一化）
                xyz = xyz * scale + center
                pc = pack_voxels(voxel_indices(xyz, VOXEL))
                hit = float(np.isin(pc, codes).mean()) if pc.size else 0.0
                near_hit = float(np.isin(pc, near_codes).mean()) if pc.size else 0.0
                span = float(np.linalg.norm(xyz.max(0) - xyz.min(0)))
                zmin = float((xyz[:, 2] - mesh[:, 2].min()).mean())
                bucket = rows.setdefault(f"{tag}:{stage}", {k: [] for k in
                                                            ("mesh_hit", "mesh_near", "span", "mean_height")})
                bucket["mesh_hit"].append(hit)
                bucket["mesh_near"].append(near_hit)
                bucket["span"].append(span)
                bucket["mean_height"].append(zmin)
        print(f"  {scene} done", flush=True)

    print(f"\n{'条件':16s} {'mesh_hit':>9s} {'mesh_near':>10s} {'span':>7s} {'mean_height':>12s}")
    summary = {}
    for key in sorted(rows, key=lambda k: (k.split(":")[1], k.split(":")[0])):
        v = rows[key]
        summary[key] = {k: float(np.mean(vals)) for k, vals in v.items()}
        print(f"{key:16s} {summary[key]['mesh_hit']:9.3f} {summary[key]['mesh_near']:10.3f} "
              f"{summary[key]['span']:7.2f} {summary[key]['mean_height']:12.2f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写入 {args.out}")


if __name__ == "__main__":
    main()
