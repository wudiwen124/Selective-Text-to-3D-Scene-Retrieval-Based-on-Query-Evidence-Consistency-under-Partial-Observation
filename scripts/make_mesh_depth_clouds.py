"""Batch-1 分析（1.2）：**重投影网格深度**条件——同位姿、同像素栅格、同体素/采样，只换深度来源。

为什么需要：现有的"同区域干净点"（`rand_region/clean*`）是把真实 partial 的点云
**还原到体素、与 mesh 体素求交**再采点——它匹配的是"区域"，但**采样流程不同**，
所以"clean − stage"混合了"深度来源"与"采样方式"两个差异。

本脚本生成第三种对照：对**每一帧、每一个采样像素**，用与 `SensReader.aligned_points`
完全相同的位姿、内参、像素栅格，只把深度值换成 **mesh 射线深度**：

  1. 把 mesh 顶点变换到相机系（`inv(axis @ pose)`）；
  2. 投影到 depth 图的像素栅格，按像素做 **z-buffer**（每像素保留最近顶点的深度与颜色）；
  3. 按同一个 `pixel_stride` 抽样该深度图，用同一个 `intrinsic_depth` 反投影回世界系。

于是：
  * `mdepth − stage` = **只变深度来源**（传感器/重建误差），位姿、射线、栅格、体素、采样全同；
  * `mdepth − clean` = 只变采样流程（射线反投影 vs 体素求交后采点）。

用法：python scripts/make_mesh_depth_clouds.py --workers 4
产出：data/processed/mesh_depth/<scene>.npz（mdepth20_xyz/rgb … mdepthfinal_xyz/rgb）
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.scannet_io import (  # noqa: E402
    SensReader,
    pack_voxels,
    read_axis_alignment,
    read_ply_vertices_rgb,
    transform_points,
    voxel_indices,
)

STAGE_TAGS = ("20", "40", "60", "80", "final")
POINTS = 2048

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def read_scenes(path: Path) -> list[str]:
    return [l.split()[0] for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def frame_mesh_points(verts: np.ndarray, cols: np.ndarray, transform: np.ndarray,
                      intrinsic: np.ndarray, shape: tuple[int, int], pixel_stride: int,
                      min_depth: float, max_depth: float) -> tuple[np.ndarray, np.ndarray]:
    """把 mesh 顶点投影到该帧的 depth 栅格（z-buffer），再按 pixel_stride 反投影成世界点。"""
    h, w = shape
    homo = np.concatenate([verts, np.ones((len(verts), 1), dtype=verts.dtype)], -1)
    cam = (np.linalg.inv(transform) @ homo.T).T[:, :3]
    z = cam[:, 2]
    keep = (z >= min_depth) & (z <= max_depth) & np.isfinite(z)
    if not keep.any():
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
    cam, z, idx = cam[keep], z[keep], np.flatnonzero(keep)
    u = intrinsic[0, 0] * cam[:, 0] / z + intrinsic[0, 2]
    v = intrinsic[1, 1] * cam[:, 1] / z + intrinsic[1, 2]
    ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
    inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    if not inside.any():
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
    lin = (vi[inside] * w + ui[inside])
    zz = z[inside]
    order = np.argsort(zz)                      # 由近到远
    lin_sorted, z_sorted = lin[order], zz[order]
    vtx_sorted = idx[inside][order]
    _, first = np.unique(lin_sorted, return_index=True)   # 每像素最近的那个顶点
    depth_map = np.full(h * w, np.inf, np.float64)
    col_map = np.zeros((h * w, 3), np.float32)
    depth_map[lin_sorted[first]] = z_sorted[first]
    col_map[lin_sorted[first]] = cols[vtx_sorted[first]]
    depth_map = depth_map.reshape(h, w)[::pixel_stride, ::pixel_stride]
    col_map = col_map.reshape(h, w, 3)[::pixel_stride, ::pixel_stride]
    valid = np.isfinite(depth_map)
    if not valid.any():
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
    vv, uu = np.indices(depth_map.shape, dtype=np.float64)
    uu *= pixel_stride
    vv *= pixel_stride
    d = depth_map[valid]
    x = (uu[valid] - intrinsic[0, 2]) * d / intrinsic[0, 0]
    y = (vv[valid] - intrinsic[1, 2]) * d / intrinsic[1, 1]
    camera = np.column_stack([x, y, d, np.ones_like(d)])
    world = (transform @ camera.T).T[:, :3]
    return world.astype(np.float32), col_map[valid].astype(np.float32)


def process(scene: str, cfg: dict, partial_json_dir: Path, out_dir: Path) -> str:
    target = out_dir / f"{scene}.npz"
    if target.exists():
        return "skipped"
    scan_root = (ROOT / cfg["scan_root"]).resolve()
    scene_dir = scan_root / scene
    axis = read_axis_alignment(scene_dir / f"{scene}.txt")
    mesh_pts, mesh_cols = read_ply_vertices_rgb(scene_dir / f"{scene}_vh_clean_2.ply")
    verts = transform_points(mesh_pts, axis)
    reader = SensReader(scene_dir / f"{scene}.sens")
    intrinsic = reader.intrinsic_depth
    shape = (int(reader.depth_height), int(reader.depth_width))
    stride = int(cfg["frame_stride"])
    pixel_stride = int(cfg["pixel_stride"])
    min_d, max_d = float(cfg["min_depth_m"]), float(cfg["max_depth_m"])
    voxel = float(cfg["voxel_size_m"])
    sampled = list(range(0, len(reader.frames), stride))
    if sampled[-1] != len(reader.frames) - 1:
        sampled.append(len(reader.frames) - 1)
    stages = json.loads((partial_json_dir / f"{scene}.json").read_text(encoding="utf-8"))["stages"]
    stage_frame = {f"stage{int(round(s['target_absolute_coverage'] * 100))}": float(s["source_frame_index"])
                   for s in stages}
    stage_frame["final"] = float(stages[-1]["source_frame_index"])

    center = mesh_pts.mean(axis=0, keepdims=True)
    scale = float(np.linalg.norm(mesh_pts - center, axis=1).max()) or 1.0
    payload: dict[str, np.ndarray] = {"center": center.astype(np.float32),
                                      "scale": np.float32(scale)}
    acc_pts: list[np.ndarray] = []
    acc_cols: list[np.ndarray] = []
    frame_iter = iter(sampled)
    nxt = next(frame_iter, None)
    rng = np.random.default_rng(int(scene.split("_")[0][5:]) * 7919 + 17)
    for tag in STAGE_TAGS:
        limit = stage_frame.get("final" if tag == "final" else f"stage{tag}")
        if limit is None:
            continue
        while nxt is not None and nxt <= limit:
            pose = reader.frames[nxt].camera_to_world
            if np.isfinite(pose).all() and not np.allclose(pose, 0):
                p, c = frame_mesh_points(verts, mesh_cols, axis @ pose, intrinsic, shape,
                                         pixel_stride, min_d, max_d)
                if len(p):
                    acc_pts.append(p)
                    acc_cols.append(c)
            nxt = next(frame_iter, None)
        if not acc_pts:
            continue
        pts = np.concatenate(acc_pts, 0)
        cols = np.concatenate(acc_cols, 0)
        codes = pack_voxels(voxel_indices(pts, voxel))
        # 每个体素取一个代表点（首次出现的那个），再从中随机采 2048 点
        _, rep = np.unique(codes, return_index=True)
        sel = rng.choice(rep, POINTS, replace=rep.size < POINTS)
        payload[f"mdepth{tag}_xyz"] = ((pts[sel] - center) / scale).astype(np.float32)
        payload[f"mdepth{tag}_rgb"] = cols[sel].astype(np.float32)
    if not payload:
        return "empty"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **payload)
    return "ok"


def _worker(args):
    scene, cfg, partial_json_dir, out_dir = args
    try:
        return scene, process(scene, cfg, partial_json_dir, out_dir)
    except Exception as exc:                       # noqa: BLE001
        return scene, f"error {type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "partial_pipeline.yaml"))
    ap.add_argument("--partial-json-dir", default=str(ROOT / "outputs" / "partial" / "main"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "mesh_depth"))
    ap.add_argument("--gallery", default=str(ROOT / "configs" / "prototype_scenes.txt"))
    ap.add_argument("--scenes-file", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    scenes = read_scenes(Path(args.scenes_file or args.gallery))
    out_dir = Path(args.out)
    started = time.perf_counter()
    tasks = [(s, cfg, Path(args.partial_json_dir), out_dir) for s in scenes]
    with mp.Pool(args.workers) as pool:
        for i, (scene, status) in enumerate(pool.imap_unordered(_worker, tasks), 1):
            if i % 10 == 0 or i == len(tasks) or not status.startswith(("ok", "skipped")):
                print(f"  [{i}/{len(tasks)}] {scene}: {status}", flush=True)
    print(f"完成，用时 {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
