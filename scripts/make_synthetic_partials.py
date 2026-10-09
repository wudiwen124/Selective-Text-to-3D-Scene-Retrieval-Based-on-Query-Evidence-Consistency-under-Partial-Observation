"""从 mesh 造**仿真轨迹 partial 点云**（按真实 `.sens` 流水线的数据生成过程重写）。

为什么这样写
------------
第一版是"mesh 顶点做 z-buffer 可见性剔除 + 各向同性噪声"，实测**太干净**：
合成点云 88.7% 精确落在 mesh 体素内，而真实 `.sens` 反投影只有 56–64%。
真实点云偏离 mesh 来自四个物理过程，本脚本逐一复现：

1. **相机内参与像素抽样**：真实流水线用 `.sens` 的 `intrinsic_depth`
   （深度图 480×640、fx≈577.6、fy≈578.7）按 `pixel_stride=8` 抽样 → 60×80 深度栅格；
2. **深度噪声**：σ(z) = σ0 + σ1·z²，沿视线加到深度上（近处毫米级、远处厘米级）；
3. **飞点（flying pixels）**：深度不连续处（相邻格深度差 > 阈值）按概率把深度插值到
   两面之间 —— 结构光/双目最典型的离面伪影；
4. **逐帧位姿误差**：mesh 是全局优化的融合结果，单帧反投影相对它有 1–3 cm 残差。

随后按 5 cm 体素累积、按 absolute mesh coverage 20/40/60/80% 切 stage，输出格式与
`export_partial_stage_clouds.py`（真实口径）完全一致，可直接替换与对比。

用法：
    python scripts/make_synthetic_partials.py --calib 10                    # 标定
    python scripts/make_synthetic_partials.py --scenes-file <list> --workers 3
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

# ScanNet 深度相机（结构光）参数：取自 .sens 的 intrinsic_depth / depth 分辨率
DEPTH_W, DEPTH_H = 640, 480
FX, FY, CX, CY = 577.5907, 578.7298, 318.90543, 242.68361
PIXEL_STRIDE = 8
MIN_DEPTH, MAX_DEPTH = 0.1, 5.0


def scenes_of(split: str) -> list[str]:
    data = json.loads(DESCRIPTIONS[split].read_text(encoding="utf-8"))
    out: list[str] = []
    for i in range(0, len(data), CAPTIONS_PER_SCENE):
        sid = data[i]["scene_id"]
        if not out or out[-1] != sid:
            out.append(sid)
    return out


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """世界->相机旋转：列向量为相机轴，p_cam = R.T @ (p - eye)，+z 朝前。"""
    f = target - eye
    n = np.linalg.norm(f)
    if n < 1e-6:
        f, n = np.array([1.0, 0.0, 0.0]), 1.0
    f = f / n
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(f @ up)) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(f, up)
    right /= max(np.linalg.norm(right), 1e-9)
    return np.stack([right, np.cross(right, f), f], axis=1)


def make_trajectory(rng: np.random.Generator, mesh: np.ndarray, steps: int) -> np.ndarray:
    """连续行走轨迹（模拟真人手持扫描）：步长 0.4–0.8 m、方向缓慢变化。

    真实流水线每 20 帧采一帧（≈0.67 s），人以 ~0.5–1 m/s 走 → 相邻采样点相距
    0.3–0.7 m。第一版用 1.5–2.5 m 的随机"瞬移"，会让早期 stage 覆盖到房间的
    离散角落，与真实"连续扫过一片区域"的语义不符（stage20 的 span 实测差 2 m）。
    """
    lo, hi = mesh.min(axis=0), mesh.max(axis=0)
    pos = lo[:2] + 0.6 + rng.random(2) * np.maximum(hi[:2] - lo[:2] - 1.2, 0.1)
    heading = rng.random() * 2 * np.pi
    walk = [pos]
    for _ in range(steps - 1):
        heading += rng.normal(0.0, 0.25)          # 缓慢转向
        step = 0.4 + 0.4 * rng.random()
        nxt = walk[-1] + step * np.array([np.cos(heading), np.sin(heading)])
        # 碰到墙就反弹（真实扫描不会穿墙）
        for d in range(2):
            low, high = lo[d] + 0.6, hi[d] - 0.6
            if nxt[d] < low:
                nxt[d] = low
                heading = -heading if d == 1 else np.pi - heading
            elif nxt[d] > high:
                nxt[d] = high
                heading = -heading if d == 1 else np.pi - heading
        walk.append(nxt)
    z = 1.0 + rng.random((steps, 1)) * 0.8
    return np.concatenate([np.stack(walk), z], axis=1)


def simulate_frame(points: np.ndarray, colors: np.ndarray, eye: np.ndarray,
                   direction: np.ndarray, params: dict, rng: np.random.Generator):
    """按真实相机模型生成一帧深度点云（深度噪声 + 飞点 + 逐帧位姿误差）。"""
    R = _look_at(eye, eye + direction)
    rel = (points - eye) @ R
    z = rel[:, 2]
    keep = (z > MIN_DEPTH) & (z < MAX_DEPTH)
    if not np.any(keep):
        return points[:0], colors[:0]
    rel, z, idx = rel[keep], z[keep], np.flatnonzero(keep)
    u = FX * rel[:, 0] / z + CX
    v = FY * rel[:, 1] / z + CY
    inside = (u >= 0) & (u < DEPTH_W) & (v >= 0) & (v < DEPTH_H)
    if not np.any(inside):
        return points[:0], colors[:0]
    sel = np.flatnonzero(inside)
    u, v, z = u[sel], v[sel], z[sel]
    us = np.round(u / PIXEL_STRIDE) * PIXEL_STRIDE
    vs = np.round(v / PIXEL_STRIDE) * PIXEL_STRIDE
    us = np.clip(us, 0, DEPTH_W - PIXEL_STRIDE)      # 取整后可能落到图像右/下边界外
    vs = np.clip(vs, 0, DEPTH_H - PIXEL_STRIDE)
    gw, gh = DEPTH_W // PIXEL_STRIDE, DEPTH_H // PIXEL_STRIDE
    cell = (vs / PIXEL_STRIDE).astype(np.int32) * gw + (us / PIXEL_STRIDE).astype(np.int32)
    order = np.argsort(z, kind="stable")
    cell_sorted = cell[order]
    _, first = np.unique(cell_sorted, return_index=True)
    chosen = sel[order[first]]
    zf, uf, vf = z[order[first]], us[order[first]], vs[order[first]]
    cellf = cell[order[first]]

    # ① 深度噪声
    sigma = params["noise_base"] + params["noise_quad"] * zf ** 2
    zf = zf + rng.normal(0.0, 1.0, size=zf.shape) * sigma

    # ② 飞点：深度不连续处把深度插值到两面之间
    if params["fly_rate"] > 0 and zf.size:
        dmap = np.full((gh, gw), np.inf)
        dmap.reshape(-1)[cellf] = zf
        diff = np.full_like(dmap, np.inf)
        diff[:, 1:] = np.minimum(diff[:, 1:], np.abs(dmap[:, 1:] - dmap[:, :-1]))
        diff[:, :-1] = np.minimum(diff[:, :-1], np.abs(dmap[:, 1:] - dmap[:, :-1]))
        diff[1:, :] = np.minimum(diff[1:, :], np.abs(dmap[1:, :] - dmap[:-1, :]))
        diff[:-1, :] = np.minimum(diff[:-1, :], np.abs(dmap[1:, :] - dmap[:-1, :]))
        gv, gu = cellf // gw, cellf % gw
        jump = diff[gv, gu]
        pick = np.isfinite(jump) & (jump > params["fly_jump_m"]) & \
            (rng.random(zf.shape) < params["fly_rate"])
        if np.any(pick):
            t = rng.random(int(pick.sum()))
            zf[pick] = zf[pick] + t * jump[pick]

    # ③ 反投影 + 逐帧位姿误差
    x = (uf - CX) * zf / FX
    y = (vf - CY) * zf / FY
    world = (R @ np.column_stack([x, y, zf]).T).T + eye
    if params["pose_sigma"] > 0:
        world = world + rng.normal(0.0, params["pose_sigma"], size=(1, 3))
    # ④ 远离面离群点：真实传感器在玻璃/镜面/深色表面会产生大量"幽灵点"，
    #    实测真实 partial 有 12–18% 的点离 mesh 超过一个体素（合成只有 3%）。
    if params["far_frac"] > 0 and world.shape[0]:
        n_far = int(params["far_frac"] * world.shape[0])
        if n_far:
            which = rng.choice(world.shape[0], n_far, replace=False)
            world[which] += rng.normal(0.0, params["far_sigma"], size=(n_far, 3))
    return world, colors[chosen]


def process(scene: str, out_dir: Path, seed: int, params: dict, points: int = 2048,
            voxel: float = 0.05, steps: int = 50, mesh_subsample: int = 90000) -> str:
    scene_dir = SCAN_ROOT / scene
    mesh_all, colors_all = read_ply_vertices_rgb(scene_dir / f"{scene}_vh_clean_2.ply")
    mesh_all = transform_points(mesh_all, read_axis_alignment(scene_dir / f"{scene}.txt"))
    rng = np.random.default_rng(seed)
    if mesh_all.shape[0] > mesh_subsample:      # 投影用子采样，体素/颜色仍用全量
        pick = rng.choice(mesh_all.shape[0], mesh_subsample, replace=False)
        mesh_proj, colors_proj = mesh_all[pick], colors_all[pick]
    else:
        mesh_proj, colors_proj = mesh_all, colors_all
    center = mesh_all.mean(axis=0, keepdims=True)
    scale = float(np.linalg.norm(mesh_all - center, axis=1).max()) or 1.0
    mesh_codes = pack_voxels(voxel_indices(mesh_all, voxel))
    mesh_code_set = set(mesh_codes.tolist())

    traj = make_trajectory(rng, mesh_all, steps)
    acc_codes: set[int] = set()
    color_sum: dict[int, np.ndarray] = {}
    color_cnt: dict[int, int] = {}
    snapshot: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    hit: set[float] = set()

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
        ahead = traj[min(i + 3, len(traj) - 1)].copy()
        ahead[2] -= 0.35                       # 人手持扫描仪通常略向下看
        forward = ahead - eye
        if np.linalg.norm(forward) < 1e-6:
            forward = np.array([1.0, 0.0, 0.0])
        forward = forward / np.linalg.norm(forward)
        side = np.array([-forward[1], forward[0], 0.0])
        direction = forward + np.tan(rng.normal(0.0, 0.6)) * side
        direction = direction / max(np.linalg.norm(direction), 1e-9)
        pts, cols = simulate_frame(mesh_proj, colors_proj, eye, direction, params, rng)
        if pts.shape[0]:
            codes = pack_voxels(voxel_indices(pts, voxel))
            acc_codes.update(codes.tolist())
            for code, col in zip(codes.tolist(), cols):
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
        if pts.shape[0] == 0:
            pts, cols = final_pts, final_cols
        if pts.shape[0] > points:
            s = rng.choice(pts.shape[0], points, replace=False)
            pts, cols = pts[s], cols[s]
        payload[f"{name}_xyz"] = ((pts - center) / scale).astype(np.float32)
        payload[f"{name}_rgb"] = cols.astype(np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{scene}.npz", **payload)
    return f"ok stages={sorted(snapshot)}"


def _worker(args):
    scene, out_dir, seed, params = args
    try:
        return scene, process(scene, out_dir, seed, params)
    except Exception as exc:                        # noqa: BLE001
        return scene, f"error {type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "synth_partials_v2"))
    ap.add_argument("--scenes-file", default=None, help="只生成清单里的场景（每行一个 scene_id）")
    ap.add_argument("--calib", type=int, default=None, help="只在 N 个 gallery 场景上生成（标定）")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=120, help="轨迹视点数（连续小步，近似真实采样）")
    ap.add_argument("--seed", type=int, default=20261009)
    # 默认值 = 2026-10-09 对 10 个 gallery 场景标定的结果（与真实 .sens 点云的
    # mesh_hit / mesh_near 统计匹配，见 docs/distill_point_encoder_verdict.md §7）
    ap.add_argument("--noise-base", type=float, default=0.003)
    ap.add_argument("--noise-quad", type=float, default=0.0015)
    ap.add_argument("--fly-rate", type=float, default=0.15)
    ap.add_argument("--fly-jump-m", type=float, default=0.10)
    ap.add_argument("--pose-sigma", type=float, default=0.02)
    ap.add_argument("--far-frac", type=float, default=0.05,
                    help="离面离群点比例（玻璃/镜面幽灵点、深度失败点）")
    ap.add_argument("--far-sigma", type=float, default=0.25, help="离群点位移尺度（米）")
    args = ap.parse_args()

    params = {"noise_base": args.noise_base, "noise_quad": args.noise_quad,
              "fly_rate": args.fly_rate, "fly_jump_m": args.fly_jump_m,
              "pose_sigma": args.pose_sigma, "far_frac": args.far_frac,
              "far_sigma": args.far_sigma}
    out_dir = Path(args.out)

    if args.calib:
        gallery = []
        for line in (ROOT / "configs" / "prototype_scenes.txt").read_text(
                encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                gallery.append(line.split()[0])
        scenes = gallery[: args.calib]
    elif args.scenes_file:
        scenes = [l.strip() for l in Path(args.scenes_file).read_text(
            encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    else:
        scenes = scenes_of("train") + scenes_of("val")

    print(f"为 {len(scenes)} 个场景生成仿真 partial → {out_dir}")
    print(f"参数：noise_base={params['noise_base']}, noise_quad={params['noise_quad']}, "
          f"fly_rate={params['fly_rate']}, pose_sigma={params['pose_sigma']}, "
          f"视点 {args.steps}")
    started = time.perf_counter()
    tasks = [(s, out_dir, args.seed + i, params) for i, s in enumerate(scenes)]
    with mp.Pool(args.workers) as pool:
        for i, (scene, status) in enumerate(pool.imap_unordered(_worker, tasks), 1):
            if i % 25 == 0 or i == len(tasks) or not status.startswith("ok"):
                print(f"  [{i}/{len(tasks)}] {scene}: {status}", flush=True)
    print(f"完成，用时 {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
