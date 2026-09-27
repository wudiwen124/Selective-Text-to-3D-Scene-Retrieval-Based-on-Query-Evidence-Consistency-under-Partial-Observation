"""从 mesh 造**仿真轨迹 partial 点云**，用于点云编码器的域适配（B_partial）。

为什么需要
----------
真实 partial 点云要 `.sens`（只有 150 个 gallery 场景有，而它们是评测集，不能训练）。
实测表明点云编码器在真实 partial 上掉得远比"随机降采样"厉害（11.1 → 3.3–7.2），
根因是**域差**：训练用干净 mesh 采样，推理用噪声深度反投影。本脚本用 mesh 造出
同类分布的部分观测，从而不用下载新的 `.sens` 就能做域适配训练。

仿真流程（尽量贴近 `src/t3sr/partial_scene.py` 的真实流水线）
-----------------------------------------------------------
1. 读 mesh（+RGB）并应用 axisAlignment；z 为竖直方向（ScanNet 对齐后的约定）；
2. 随机游走生成相机轨迹（高度 1.0–1.8 m，步长 1–2 m，保持在房间内）；
3. 每个视点做 **z-buffer 可见性剔除**：投影到 128×96 网格，每格只保留最近点
   （近似遮挡），限制 FOV 与最大深度（5 m）；
4. 逐视点累加观测，按**absolute mesh coverage** 20/40/60/80% + 末端切 stage
   （与冻结的 stage 定义同口径）；
5. 加深度噪声（沿视线 1.5 cm 高斯 + 2% 离群点）并 5 cm 体素化，再随机取 2048 点；
6. 归一化用**完整 mesh 的中心/尺度**（与 `cloud_cache` / 真实 partial 导出口径一致）。

用法：
    python scripts/make_synthetic_partials.py --out data/processed/synth_partials --workers 4
"""

from __future__ import annotations

import argparse
import json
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
SPLITS = ("train", "val")
DESCRIPTIONS = {s: ROOT / "data" / "scenedepict" / f"3D_Text_Retrv_{s}_final_sorted.json"
                for s in SPLITS}
CAPTIONS_PER_SCENE = 10
TARGETS = (0.2, 0.4, 0.6, 0.8, 1.0)


def scenes_of(split: str) -> list[str]:
    data = json.loads(DESCRIPTIONS[split].read_text(encoding="utf-8"))
    out: list[str] = []
    for i in range(0, len(data), CAPTIONS_PER_SCENE):
        sid = data[i]["scene_id"]
        if not out or out[-1] != sid:
            out.append(sid)
    return out


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """世界->相机旋转（列向量为相机轴），返回 R 使 p_cam = R.T @ (p - eye)。"""
    f = target - eye
    n = np.linalg.norm(f)
    if n < 1e-6:
        f = np.array([1.0, 0.0, 0.0])
        n = 1.0
    f = f / n
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(f @ up)) > 0.95:                       # 视线几乎竖直时换参考轴
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(f, up)
    right /= max(np.linalg.norm(right), 1e-9)
    true_up = np.cross(right, f)
    return np.stack([right, true_up, f], axis=1)


def visible_points(points: np.ndarray, colors: np.ndarray, eye: np.ndarray, direction: np.ndarray,
                   fov_deg: float = 75.0, max_depth: float = 5.0, grid=(96, 128),
                   rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z-buffer 可见性剔除，返回 (可见点, 可见色, 深度)。"""
    R = _look_at(eye, eye + direction)
    rel = points - eye
    cam = rel @ R
    depth = cam[:, 2]
    keep = (depth > 0.05) & (depth < max_depth)
    if not np.any(keep):
        return points[:0], colors[:0], depth[:0]
    cam, idx = cam[keep], np.flatnonzero(keep)
    depth = cam[:, 2]
    tan_half = np.tan(np.deg2rad(fov_deg) / 2)
    u = cam[:, 0] / depth
    v = cam[:, 1] / depth
    inside = (np.abs(u) < tan_half) & (np.abs(v) < tan_half)   # 方形 FOV，够用
    if not np.any(inside):
        return points[:0], colors[:0], depth[:0]
    sel = np.flatnonzero(inside)
    uu, vv, dd = u[sel], v[sel], depth[sel]
    # z-buffer：每格保留最近点（阴影/遮挡近似）
    gu = np.clip(((uu / tan_half + 1) * 0.5 * grid[1]).astype(np.int32), 0, grid[1] - 1)
    gv = np.clip(((vv / tan_half + 1) * 0.5 * grid[0]).astype(np.int32), 0, grid[0] - 1)
    cell = gv * grid[1] + gu
    order = np.argsort(dd, kind="stable")
    cell_sorted = cell[order]
    _, first = np.unique(cell_sorted, return_index=True)
    chosen = sel[order[first]]
    world_idx = idx[chosen]
    return points[world_idx], colors[world_idx], depth[chosen]


def make_trajectory(rng: np.random.Generator, lo: np.ndarray, hi: np.ndarray,
                    steps: int = 30) -> np.ndarray:
    """房间内随机游走（z 为竖直），步长 1–2 m，保持在 bbox 内缩 0.5 m 的范围。"""
    x0 = lo[:2] + 0.5 + rng.random(2) * np.maximum(hi[:2] - lo[:2] - 1.0, 0.1)
    walk = [x0]
    for _ in range(steps - 1):
        ang = rng.random() * 2 * np.pi
        step = 1.0 + rng.random()
        nxt = walk[-1] + step * np.array([np.cos(ang), np.sin(ang)])
        nxt = np.clip(nxt, lo[:2] + 0.5, hi[:2] - 0.5)
        walk.append(nxt)
    z = 1.0 + rng.random((steps, 1)) * 0.8
    return np.concatenate([np.stack(walk), z], axis=1)


def process(scene: str, out_dir: Path, seed: int, points: int = 2048,
            voxel: float = 0.05) -> str:
    target = out_dir / f"{scene}.npz"
    if target.exists():
        return "skipped"
    scene_dir = SCAN_ROOT / scene
    mesh, colors = read_ply_vertices_rgb(scene_dir / f"{scene}_vh_clean_2.ply")
    mesh = transform_points(mesh, read_axis_alignment(scene_dir / f"{scene}.txt"))
    center = mesh.mean(axis=0, keepdims=True)
    scale = float(np.linalg.norm(mesh - center, axis=1).max()) or 1.0
    lo, hi = mesh.min(axis=0), mesh.max(axis=0)
    mesh_codes = pack_voxels(voxel_indices(mesh, voxel))
    rng = np.random.default_rng(seed)
    traj = make_trajectory(rng, lo, hi)

    # 累积观测（与真实流水线一致：partial 是**轨迹到目前为止**的累积，不是单帧）
    acc_codes: set[int] = set()
    color_sum: dict[int, np.ndarray] = {}
    color_cnt: dict[int, int] = {}
    snapshot: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    hit: set[float] = set()
    mesh_code_set = set(mesh_codes.tolist())

    def materialize() -> tuple[np.ndarray, np.ndarray]:
        codes = np.fromiter(acc_codes, dtype=np.uint64, count=len(acc_codes))
        idx = np.column_stack([
            (codes >> np.uint64(42)) & np.uint64((1 << 21) - 1),
            (codes >> np.uint64(21)) & np.uint64((1 << 21) - 1),
            codes & np.uint64((1 << 21) - 1),
        ]).astype(np.int64) - (1 << 20)
        pts = (idx + 0.5) * voxel
        cols = np.stack([color_sum[int(c)] / max(color_cnt[int(c)], 1) for c in codes])
        return pts, cols.astype(np.float32)

    for i, eye in enumerate(traj):
        # 视线：朝"前方 4 m 的一个点"看（保留轨迹的方向感，同时视野能扫到较远几何）
        ahead = traj[min(i + 3, len(traj) - 1)]
        forward = ahead - eye
        if np.linalg.norm(forward) < 1e-6:
            forward = np.array([1.0, 0.0, 0.0])
        forward = forward / np.linalg.norm(forward)
        ang = rng.normal(0.0, 0.6)
        side = np.array([-forward[1], forward[0], 0.0])
        direction = forward + np.tan(ang) * side
        direction /= max(np.linalg.norm(direction), 1e-9)
        if np.linalg.norm(direction) < 1e-6:
            direction = np.array([1.0, 0.0, 0.0])
        visible, vcol, depth = visible_points(mesh, colors, eye, direction, rng=rng)
        if visible.shape[0]:
            codes = pack_voxels(voxel_indices(visible, voxel))
            acc_codes.update(codes.tolist())
            for code, col in zip(codes.tolist(), vcol):
                color_sum[code] = color_sum.get(code, np.zeros(3, np.float64)) + col
                color_cnt[code] = color_cnt.get(code, 0) + 1
        coverage = len(acc_codes & mesh_code_set) / max(mesh_codes.size, 1)
        for t in TARGETS:
            if t not in hit and coverage >= t:
                hit.add(t)
                snapshot[f"stage{int(round(t * 100))}"] = materialize()
    final_pts, final_cols = materialize()
    snapshot["final"] = snapshot.get("stage100", (final_pts, final_cols))

    payload: dict[str, np.ndarray] = {"center": center.astype(np.float32),
                                      "scale": np.float32(scale)}
    for name, (pts, cols) in snapshot.items():
        if pts.shape[0] == 0:                       # 该轨迹没看到东西（极少见）
            pts, cols = final_pts, final_cols
        if pts.shape[0] > points:
            sel = rng.choice(pts.shape[0], points, replace=False)
            pts, cols = pts[sel], cols[sel]
        # 传感器噪声：各向同性 1.5 cm 高斯 + 2% 离群点（15 cm）
        pts = pts + rng.normal(0.0, 0.015, size=pts.shape)
        if pts.shape[0] > 50:
            out_idx = rng.choice(pts.shape[0], max(1, int(0.02 * pts.shape[0])), replace=False)
            pts[out_idx] += rng.normal(0.0, 0.15, size=(out_idx.size, 3))
        payload[f"{name}_xyz"] = ((pts - center) / scale).astype(np.float32)
        payload[f"{name}_rgb"] = cols.astype(np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **payload)
    return f"ok stages={sorted(snapshot)}"


def _worker(args):
    scene, out_dir, seed = args
    try:
        return scene, process(scene, out_dir, seed)
    except Exception as exc:                        # noqa: BLE001
        return scene, f"error {type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "synth_partials"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20260927)
    args = ap.parse_args()

    out_dir = Path(args.out)
    scenes = scenes_of("train") + scenes_of("val")
    if args.limit:
        scenes = scenes[: args.limit]
    print(f"为 {len(scenes)} 个场景生成仿真轨迹 partial → {out_dir}")
    started = time.perf_counter()
    tasks = [(s, out_dir, args.seed + i) for i, s in enumerate(scenes)]
    with mp.Pool(args.workers) as pool:
        for i, (scene, status) in enumerate(pool.imap_unordered(_worker, tasks), 1):
            if i % 25 == 0 or i == len(tasks) or not status.startswith(("ok", "skipped")):
                print(f"  [{i}/{len(tasks)}] {scene}: {status}", flush=True)
    print(f"完成，用时 {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
