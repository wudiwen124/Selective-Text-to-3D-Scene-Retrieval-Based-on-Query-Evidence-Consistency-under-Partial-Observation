"""修 `make_mesh_depth_clouds_v2.py` 的取色 bug（原地重写 mdepth*_rgb，不动 xyz）。

bug：取色用的 KD-tree 建在**原始 PLY 顶点**上，而查询点已经是**轴对齐后**的世界坐标
（`transform_points`），最近邻距离中位 5.7 m → 颜色等于随机取色，编码器 R@1 从 ~5% 掉到 0.4%。

为什么可以原地修而不重渲染：x/y/z 是对的，2048 个采样点本身**不依赖颜色**
（体素去重与随机抽样只用坐标与种子），而"最近顶点颜色"是点的属性、与在哪一帧累加无关。
因此对每个已落盘的点重算最近顶点颜色，与修好后重跑的结果一致。

用法：python scripts/fix_mdepth_v2_colors.py [--dir data/processed/mesh_depth_v2]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.mesh_raster import read_ply_mesh  # noqa: E402
from t3sr.scannet_io import read_axis_alignment, transform_points  # noqa: E402

STAGES = ("20", "40", "60", "80", "final")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "processed" / "mesh_depth_v2"))
    ap.add_argument("--scan-root", default=str(ROOT / "data" / "scannet" / "raw" / "scans"))
    args = ap.parse_args()
    out_dir = Path(args.dir)
    scan_root = Path(args.scan_root)
    files = sorted(out_dir.glob("*.npz"))
    print(f"{len(files)} 个文件，重算最近顶点颜色")
    fixed = 0
    for i, path in enumerate(files, 1):
        scene = path.stem
        mesh_pts, mesh_cols, _ = read_ply_mesh(
            scan_root / scene / f"{scene}_vh_clean_2.ply")
        axis = read_axis_alignment(scan_root / scene / f"{scene}.txt")
        verts = transform_points(mesh_pts, axis)
        tree = cKDTree(verts)                      # ← 正确：轴对齐顶点
        z = dict(np.load(path, allow_pickle=True))
        center = z["center"]
        scale = float(z["scale"])
        changed = False
        for st in STAGES:
            key = f"mdepth{st}_xyz"
            if key not in z:
                continue
            pts = z[key].astype(np.float64) * scale + center
            z[f"mdepth{st}_rgb"] = mesh_cols[tree.query(pts, k=1)[1]].astype(np.float32)
            changed = True
        if changed:
            np.savez_compressed(path, **z)
            fixed += 1
        if i % 25 == 0 or i == len(files):
            print(f"  [{i}/{len(files)}] {scene}", flush=True)
    print(f"修复 {fixed} 个文件")


if __name__ == "__main__":
    main()
