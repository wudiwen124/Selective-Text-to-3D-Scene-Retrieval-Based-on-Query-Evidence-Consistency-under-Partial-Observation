"""R2：**共同有效射线**上的深度来源对照（外审明确要求的那一项）。

问题：`make_mesh_depth_clouds_v2.py` 只换深度来源，但**有效像素集合会变**——
实测"网格渲染有效像素数 / 真实深度有效像素数"在 0.64–1.10 之间波动
（清过的 mesh 会缺面片；传感器也会在网格完整处缺口）。
于是 `mdepth vs stage` 的差异里混进了"有效覆盖率 / 点池大小"。

做法：逐帧同时取**真实深度图**与**网格渲染深度图**，只保留**两者都有效**的像素，
在同一批像素上分别反投影出两朵云：

    scommon<tag>：共同像素上的**真实深度**（传感器侧）
    mcommon<tag>：共同像素上的**网格深度**（渲染侧）

两者位姿、内参、像素集合、体素去重与 2048 点采样规则完全一致，唯一差别是深度值来源。
颜色两侧都用最近的 mesh 顶点色，避免"颜色来源"再引入一个变量。

用法：python scripts/make_mesh_depth_common_rays.py --workers 2
产出：data/processed/mesh_depth_common/<scene>.npz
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
    tree = cKDTree(verts)

    reader = SensReader(scene_dir / f"{scene}.sens")
    kmat = reader.intrinsic_depth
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
    gu = np.arange(0, shape[1], pixel_stride)[None, :].repeat(
        len(range(0, shape[0], pixel_stride)), 0).astype(np.float64)
    gv = np.arange(0, shape[0], pixel_stride)[:, None].repeat(
        len(range(0, shape[1], pixel_stride)), 1).astype(np.float64)
    acc = {k: [[], []] for k in ("scommon", "mcommon")}
    payload: dict[str, np.ndarray] = {"center": center.astype(np.float32),
                                      "scale": np.float32(scale)}
    stats = {"n_common": 0, "n_real": 0, "n_mesh": 0}
    rng = np.random.default_rng(int(scene.split("_")[0][5:]) * 7919 + 23)
    frame_iter = iter(sampled)
    nxt = next(frame_iter, None)
    for tag in STAGE_TAGS:
        limit = stage_frame.get("final" if tag == "final" else f"stage{tag}")
        if limit is None:
            continue
        while nxt is not None and nxt <= limit:
            pose = reader.frames[nxt].camera_to_world
            if np.isfinite(pose).all() and not np.allclose(pose, 0):
                real = reader.read_depth(nxt)[::pixel_stride, ::pixel_stride].astype(np.float64)
                real /= float(reader.depth_shift)
                ok_real = (real >= min_d) & (real <= max_d) & np.isfinite(real)
                transform = axis @ pose
                cam = (np.linalg.inv(transform)
                       @ np.concatenate([verts, np.ones((len(verts), 1))], -1).T).T[:, :3]
                mesh_depth, _ = render_depth_at_stride(cam, faces, kmat, shape, pixel_stride)
                ok_mesh = (np.isfinite(mesh_depth) & (mesh_depth >= min_d)
                           & (mesh_depth <= max_d))
                common = ok_real & ok_mesh
                stats["n_real"] += int(ok_real.sum())
                stats["n_mesh"] += int(ok_mesh.sum())
                stats["n_common"] += int(common.sum())
                if common.any():
                    for key, depth in (("scommon", real), ("mcommon", mesh_depth)):
                        d = depth[common]
                        uu_c, vv_c = gu[common], gv[common]
                        x = (uu_c - kmat[0, 2]) * d / kmat[0, 0]
                        y = (vv_c - kmat[1, 2]) * d / kmat[1, 1]
                        world = (transform
                                 @ np.column_stack([x, y, d, np.ones_like(d)]).T).T[:, :3]
                        acc[key][0].append(world.astype(np.float32))
                        acc[key][1].append(
                            mesh_cols[tree.query(world, k=1)[1]].astype(np.float32))
            nxt = next(frame_iter, None)
        if not acc["scommon"][0]:
            continue
        for key in ("scommon", "mcommon"):
            pts = np.concatenate(acc[key][0], 0)
            cols = np.concatenate(acc[key][1], 0)
            codes = pack_voxels(voxel_indices(pts, voxel))
            _, rep = np.unique(codes, return_index=True)
            sel = rng.choice(rep, POINTS, replace=rep.size < POINTS)
            payload[f"{key}{tag}_xyz"] = ((pts[sel] - center) / scale).astype(np.float32)
            payload[f"{key}{tag}_rgb"] = cols[sel].astype(np.float32)
    if len(payload) <= 2:
        return "empty"
    payload["common_ray_share"] = np.float32(stats["n_common"] / max(stats["n_real"], 1))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **payload)
    return f"ok (common/real={stats['n_common'] / max(stats['n_real'], 1):.2f})"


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
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "mesh_depth_common"))
    ap.add_argument("--gallery", default=str(ROOT / "configs" / "prototype_scenes.txt"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    scenes = read_scenes(Path(args.gallery))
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
            if i % 10 == 0 or i == len(tasks):
                mean = (sum(times) / len(times)) if times else 0.0
                print(f"  [{i}/{len(tasks)}] {scene}: {status}（均 {mean:.1f} s/场景）",
                      flush=True)
    print(f"完成 {len(scenes)} 场景，用时 {(time.perf_counter() - started) / 60:.1f} min")
    print(f"产出 {out_dir}")


if __name__ == "__main__":
    main()
