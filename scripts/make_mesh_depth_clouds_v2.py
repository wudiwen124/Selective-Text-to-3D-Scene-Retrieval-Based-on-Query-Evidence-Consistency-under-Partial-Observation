"""R2：用**三角形面片渲染**重建 mesh-depth 对照（替换顶点投影版本）。

为什么要重做：`scripts/check_mesh_depth_control.py`（先用 5 个场景核查）实测旧口径
在真实帧上
  * 每帧漏掉 107–191 个有效像素（= 三角形渲染能命中、顶点投影命中不到的"孔"），
  * 同时多出 112–165 个"顶点膨胀"像素（顶点被四舍五入进某像素，但该射线其实没打到面片），
  * 共同像素上的深度中位差 1.1–1.5 cm、p95 达 10–28 cm、最大 1.4 m。
即"只换深度来源"并不成立：有效像素集合与深度值都变了。因此按外审建议**直接改用正确版本**，
不再为旧版本辩护。

与 v1 的差别只在深度图：
  1. 三角形重心坐标判定像素覆盖 + 透视正确插值 1/z + z-buffer 消隐（`src/t3sr/mesh_raster.py`）；
  2. 颜色取**离重建点最近的 mesh 顶点**颜色（KD-tree，scene 级构建一次）；
  3. 其余（位姿、内参、像素步长、深度范围、体素去重、2048 点采样与种子）与 v1 完全一致，
     保证与 `stage`/`clean`/`scat` 条件同口径。

用法：python scripts/make_mesh_depth_clouds_v2.py --workers 4 [--scenes-file ...]
产出：data/processed/mesh_depth_v2/<scene>.npz（mdepth<tag>_xyz / _rgb）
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
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.mesh_raster import read_ply_mesh, render_depth_at_stride  # noqa: E402
from t3sr.scannet_io import (  # noqa: E402
    SensReader,
    pack_voxels,
    read_axis_alignment,
    transform_points,
    voxel_indices,
)

STAGE_TAGS = ("20", "40", "60", "80", "final")
POINTS = 2048


def read_scenes(path: Path) -> list[str]:
    return [l.split()[0] for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def process(scene: str, cfg: dict, partial_json_dir: Path, out_dir: Path) -> str:
    target = out_dir / f"{scene}.npz"
    if target.exists():
        return "skipped"
    scan_root = (ROOT / cfg["scan_root"]).resolve()
    scene_dir = scan_root / scene
    axis = read_axis_alignment(scene_dir / f"{scene}.txt")
    mesh_pts, mesh_cols, faces = read_ply_mesh(scene_dir / f"{scene}_vh_clean_2.ply")
    verts = transform_points(mesh_pts, axis)
    colors = cKDTree(mesh_pts)                        # 取色用（原始 mesh 坐标）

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
    stages = json.loads((partial_json_dir / f"{scene}.json")
                        .read_text(encoding="utf-8"))["stages"]
    stage_frame = {f"stage{int(round(s['target_absolute_coverage'] * 100))}":
                   float(s["source_frame_index"]) for s in stages}
    stage_frame["final"] = float(stages[-1]["source_frame_index"])

    center = mesh_pts.mean(axis=0, keepdims=True)
    scale = float(np.linalg.norm(mesh_pts - center, axis=1).max()) or 1.0
    payload: dict[str, np.ndarray] = {"center": center.astype(np.float32),
                                      "scale": np.float32(scale)}
    acc_pts: list[np.ndarray] = []
    acc_cols: list[np.ndarray] = []
    gu = (np.arange(0, shape[1], pixel_stride))[None, :].repeat(
        len(range(0, shape[0], pixel_stride)), 0).astype(np.float64)
    gv = (np.arange(0, shape[0], pixel_stride))[:, None].repeat(
        len(range(0, shape[1], pixel_stride)), 1).astype(np.float64)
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
                T = axis @ pose
                cam = (np.linalg.inv(T)
                       @ np.concatenate([verts, np.ones((len(verts), 1))], -1).T).T[:, :3]
                depth, _ = render_depth_at_stride(cam, faces, intrinsic, shape, pixel_stride)
                valid = np.isfinite(depth) & (depth >= min_d) & (depth <= max_d)
                if valid.any():
                    d = depth[valid]
                    uu, vv = gu[valid], gv[valid]
                    x = (uu - intrinsic[0, 2]) * d / intrinsic[0, 0]
                    y = (vv - intrinsic[1, 2]) * d / intrinsic[1, 1]
                    camera = np.column_stack([x, y, d, np.ones_like(d)])
                    world = (T @ camera.T).T[:, :3]
                    acc_pts.append(world.astype(np.float32))
                    acc_cols.append(mesh_cols[colors.query(world, k=1)[1]].astype(np.float32))
            nxt = next(frame_iter, None)
        if not acc_pts:
            continue
        pts = np.concatenate(acc_pts, 0)
        cols = np.concatenate(acc_cols, 0)
        codes = pack_voxels(voxel_indices(pts, voxel))
        _, rep = np.unique(codes, return_index=True)
        sel = rng.choice(rep, POINTS, replace=rep.size < POINTS)
        payload[f"mdepth{tag}_xyz"] = ((pts[sel] - center) / scale).astype(np.float32)
        payload[f"mdepth{tag}_rgb"] = cols[sel].astype(np.float32)
    if len(payload) <= 2:
        return "empty"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **payload)
    return "ok"


def _worker(args):
    scene, cfg, partial_json_dir, out_dir = args
    try:
        t0 = time.perf_counter()
        status = process(scene, cfg, partial_json_dir, out_dir)
        return scene, status, time.perf_counter() - t0
    except Exception as exc:                        # noqa: BLE001
        return scene, f"error {type(exc).__name__}: {exc}", 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "partial_pipeline.yaml"))
    ap.add_argument("--partial-json-dir", default=str(ROOT / "outputs" / "partial" / "main"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "mesh_depth_v2"))
    ap.add_argument("--gallery", default=str(ROOT / "configs" / "prototype_scenes.txt"))
    ap.add_argument("--scenes-file", default=None)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个场景（计时用）")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    scenes = read_scenes(Path(args.scenes_file or args.gallery))
    if args.limit:
        scenes = scenes[: args.limit]
    out_dir = Path(args.out)
    started = time.perf_counter()
    times: list[float] = []
    with mp.Pool(args.workers) as pool:
        tasks = [(s, cfg, Path(args.partial_json_dir), out_dir) for s in scenes]
        for i, (scene, status, dt) in enumerate(pool.imap_unordered(_worker, tasks), 1):
            if dt:
                times.append(dt)
            if i % 10 == 0 or i == len(tasks) or not status.startswith(("ok", "skipped")):
                mean = (sum(times) / len(times)) if times else 0.0
                print(f"  [{i}/{len(tasks)}] {scene}: {status}  "
                      f"（均 {mean:.1f} s/场景）", flush=True)
    print(f"完成：{len(scenes)} 个场景，用时 {(time.perf_counter() - started) / 60:.1f} min"
          f"（{args.workers} workers）")
    print(f"产出 {out_dir}")


if __name__ == "__main__":
    main()
