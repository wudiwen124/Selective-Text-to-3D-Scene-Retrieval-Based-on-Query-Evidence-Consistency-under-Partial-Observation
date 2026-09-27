"""把 mesh 预采样成点云缓存，供云端训练直接读取。

为什么需要这个：705 个场景的 full mesh 有 **4.19 GB**，而从家里上传带宽有限；
预采样成点云后只有 **~140 MB**（4 个变体），小 30 倍，且免去云端读 mesh 的
CPU 开销。代价是失去"每 epoch 从 mesh 重新采样"的增广——用多存几个变体替代。

产出 `data/interim/cloud_cache.npz`：
    train_xyz (n_train, V, N, 3) float32     已单位球归一化
    train_rgb (n_train, V, N, 3) float32     [0,1]
    val_xyz / val_rgb  同上
    train_scenes / val_scenes              场景 id

用法：
    python scripts/build_cloud_cache.py --variants 4 --points 2048
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.scannet_io import (  # noqa: E402
    read_axis_alignment,
    read_ply_vertices_rgb,
    transform_points,
)

SCAN_ROOT = ROOT / "data" / "scannet" / "raw" / "scans"
CAPTION_FEATURES = ROOT / "data" / "interim" / "caption_features.npz"
OUT = ROOT / "data" / "interim" / "cloud_cache.npz"


def sample_scene(scene: str, points: int, variants: int, rng: np.random.Generator):
    scene_dir = SCAN_ROOT / scene
    vertices, colors = read_ply_vertices_rgb(scene_dir / f"{scene}_vh_clean_2.ply")
    vertices = transform_points(
        vertices, read_axis_alignment(scene_dir / f"{scene}.txt")
    )
    xyz_out = np.zeros((variants, points, 3), dtype=np.float32)
    rgb_out = np.zeros((variants, points, 3), dtype=np.float32)
    for index in range(variants):
        replace = vertices.shape[0] < points
        pick = rng.choice(vertices.shape[0], points, replace=replace)
        chosen = vertices[pick].astype(np.float32)
        # 单位球归一化（与 B_zero 的预处理保持一致）
        center = chosen.mean(axis=0, keepdims=True)
        scale = float(np.linalg.norm(chosen - center, axis=1).max())
        xyz_out[index] = (chosen - center) / (scale if scale > 0 else 1.0)
        rgb_out[index] = colors[pick].astype(np.float32)
    return xyz_out, rgb_out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--points", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260927)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    payload = np.load(CAPTION_FEATURES, allow_pickle=True)
    splits = {
        split: [str(s) for s in payload[f"{split}_scene_ids"]]
        for split in ("train", "val")
    }
    rng = np.random.default_rng(args.seed)
    arrays: dict[str, np.ndarray] = {}
    started = time.perf_counter()
    for split, scenes in splits.items():
        xyz = np.zeros((len(scenes), args.variants, args.points, 3), dtype=np.float32)
        rgb = np.zeros_like(xyz)
        for index, scene in enumerate(scenes, start=1):
            xyz[index - 1], rgb[index - 1] = sample_scene(
                scene, args.points, args.variants, rng
            )
            if index % 100 == 0 or index == len(scenes):
                print(f"  {split}: {index}/{len(scenes)}", flush=True)
        arrays[f"{split}_xyz"] = xyz
        arrays[f"{split}_rgb"] = rgb
        arrays[f"{split}_scenes"] = np.array(scenes)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    size = args.out.stat().st_size / 1e6
    print(
        f"\n已写入 {args.out}（{size:.1f} MB）\n"
        f"train {arrays['train_xyz'].shape}  val {arrays['val_xyz'].shape}\n"
        f"耗时 {time.perf_counter() - started:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
