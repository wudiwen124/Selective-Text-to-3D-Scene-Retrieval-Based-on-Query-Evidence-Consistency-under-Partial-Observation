"""生成「同覆盖率随机区域」对照点云（本地跑，需要 mesh）。

对每个 gallery 场景、每个 stage：
  1. 从真实 partial 的 npz 反推它**观测到的 mesh 体素数** m
     （把 partial 点云还原到世界坐标 → 5 cm 体素化 → 与 mesh 体素求交）；
  2. 从 mesh 体素里**随机抽 m 个**（区域随机选，但大小与真实观测一致）；
  3. 在这些体素对应的 mesh 顶点里随机采 2048 点，颜色一并取；
  4. 用**完整 mesh 的中心/尺度**归一化（与 partial_clouds / cloud_cache 同口径）。

产出 `<out>/<scene>.npz`，字段 `rand20_xyz/rgb` … `randfinal_xyz/rgb`
（`build_retrieval_dump.py --rand-dir` 直接读它）。

用法：python scripts/make_matched_random_region.py --workers 3
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.scannet_io import (  # noqa: E402
    pack_voxels,
    read_axis_alignment,
    read_ply_vertices_rgb,
    transform_points,
    voxel_indices,
)

SCAN_ROOT = ROOT / "data" / "scannet" / "raw" / "scans"
STAGES = ("20", "40", "60", "80", "final")
VOXEL = 0.05
POINTS = 2048


def read_list(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split()[0])
    return out


def process(scene: str, partial_dir: Path, out_dir: Path, seed: int) -> str:
    target = out_dir / f"{scene}.npz"
    if target.exists():
        return "skipped"
    scene_dir = SCAN_ROOT / scene
    pts, cols = read_ply_vertices_rgb(scene_dir / f"{scene}_vh_clean_2.ply")
    pts = transform_points(pts, read_axis_alignment(scene_dir / f"{scene}.txt"))
    center = pts.mean(axis=0, keepdims=True)
    scale = float(np.linalg.norm(pts - center, axis=1).max()) or 1.0
    idx_all = voxel_indices(pts, VOXEL).astype(np.int64) + (1 << 20)
    vtx_codes = ((idx_all[:, 0].astype(np.uint64) << np.uint64(42))
                 | (idx_all[:, 1].astype(np.uint64) << np.uint64(21))
                 | idx_all[:, 2].astype(np.uint64))           # 每个顶点所属体素（不去重）
    all_codes = np.unique(vtx_codes)                          # 场景的全部体素（已排序）
    rng = np.random.default_rng(seed)
    payload: dict[str, np.ndarray] = {"center": center.astype(np.float32),
                                      "scale": np.float32(scale)}
    z = np.load(partial_dir / f"{scene}.npz")
    for st in STAGES:
        key = f"stage{st}_xyz" if st != "final" else "final_xyz"
        if key not in z:
            continue
        world = z[key].astype(np.float64) * float(z["scale"]) + z["center"].reshape(3)
        observed = pack_voxels(voxel_indices(world, VOXEL))
        # ---- (a) 轨迹观测区域 + **干净 mesh 点**：与真实 partial 同区域、同点数，但无传感器噪声
        obs_chosen = np.intersect1d(observed, all_codes, assume_unique=False)
        if obs_chosen.size:
            cv = np.flatnonzero(np.isin(vtx_codes, obs_chosen))
            csel = rng.choice(cv, POINTS, replace=cv.size < POINTS)
            payload[f"clean{st}_xyz"] = ((pts[csel] - center) / scale).astype(np.float32)
            payload[f"clean{st}_rgb"] = cols[csel].astype(np.float32)
        # ---- (b) 随机区域（同覆盖率）+ 干净 mesh 点
        m = int(np.intersect1d(observed, all_codes, assume_unique=False).size)
        m = max(8, min(m, all_codes.size))
        pick = np.sort(rng.choice(all_codes.size, m, replace=False))
        chosen = all_codes[pick]
        vidx = np.flatnonzero(np.isin(vtx_codes, chosen))
        if vidx.size == 0:
            vidx = np.arange(pts.shape[0])
        sel = rng.choice(vidx, POINTS, replace=vidx.size < POINTS)
        payload[f"rand{st}_xyz"] = ((pts[sel] - center) / scale).astype(np.float32)
        payload[f"rand{st}_rgb"] = cols[sel].astype(np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **payload)
    return "ok"


def _worker(args):
    scene, partial_dir, out_dir, seed = args
    try:
        return scene, process(scene, partial_dir, out_dir, seed)
    except Exception as exc:                       # noqa: BLE001
        return scene, f"error {type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial-dir", default=str(ROOT / "data" / "processed" / "partial_clouds"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "rand_region"))
    ap.add_argument("--gallery", default=str(ROOT / "configs" / "prototype_scenes.txt"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261009)
    args = ap.parse_args()

    scenes = read_list(Path(args.gallery))
    print(f"为 {len(scenes)} 个 gallery 场景生成同覆盖率随机区域对照 → {args.out}")
    started = time.perf_counter()
    tasks = [(s, Path(args.partial_dir), Path(args.out), args.seed + i)
             for i, s in enumerate(scenes)]
    with mp.Pool(args.workers) as pool:
        for i, (scene, status) in enumerate(pool.imap_unordered(_worker, tasks), 1):
            if i % 25 == 0 or i == len(tasks) or not status.startswith(("ok", "skipped")):
                print(f"  [{i}/{len(tasks)}] {scene}: {status}", flush=True)
    print(f"完成，用时 {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
