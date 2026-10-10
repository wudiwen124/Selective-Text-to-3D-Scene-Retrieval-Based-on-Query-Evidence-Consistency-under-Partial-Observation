"""可扩展到 150 场景的 trajectory-derived partial scene 流水线。

与三场景 ``gate0.py`` pilot 的区别（跑 150 场景的硬要求）：

1. **内存有界**：pilot 把每帧点云和每帧体素集合全留在内存里，150 场景会压爆
   16 GB 机器。这里只保留压缩后的 uint64 体素 key，逐场景结束后 `gc.collect()`。
2. **不用 Python set 存体素**：3 cm 体素下单个场景的 partial 可达百万级，
   `set[int]` 每元素约 32 字节。这里统一用排序去重的 uint64 数组 +
   `np.intersect1d(..., assume_unique=True)`。
3. **occupancy 在同一次遍历里缓存**：free / occupied / unknown 用与体素格点对齐的
   稠密布尔栅格，逐帧累加；stage 跨越的那一帧直接快照统计量与 instance visibility。
   对应计划里"和 partial fusion 同一次遍历完成，避免后期重新解析全部 .sens"。
4. **可断点续跑**：每个场景单独落一个 JSON，重跑自动跳过已完成场景。

三种覆盖率口径同时计算，供冻结 stage 定义时比较：

  * ``absolute``          |V_t ∩ V_F| / |V_F|（pilot 口径，100% 通常不可达）
  * ``relative``          |V_t ∩ V_F| / |V_final ∩ V_F|（按最终轨迹归一化）
  * ``tolerant_mesh``     |V_t ∩ N(V_F)| / |N(V_F)|（参考端膨胀：partial 有多少落在
                          mesh 邻域内，偏向 precision）
  * ``tolerant_partial``  |N(V_t) ∩ V_F| / |V_F|（观测端膨胀：mesh 有多少被 "1 体素
                          内看过"，这才是可用于 stage 定义的容差口径，使 100% 可达）
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
from dataclasses import dataclass, field
import gc
import json
import math
from pathlib import Path
import time

import numpy as np

from .scannet_io import (
    SensReader,
    load_instances,
    pack_voxels,
    read_axis_alignment,
    read_ply_vertices,
    read_ply_vertices_rgb,
    transform_points,
    unpack_voxels,
    voxel_indices,
)


NEIGHBOR_OFFSETS_26 = np.array(
    [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx, dy, dz) != (0, 0, 0)
    ],
    dtype=np.int64,
)

_MAX_GRID_CELLS = 400_000_000


def peak_working_set_mb() -> float | None:
    """当前进程的峰值工作集（MB）。

    注意 PROCESS_MEMORY_COUNTERS 必须包含 PrivateUsage 字段，否则结构体大小
    与 Windows 期望的不一致，K32GetProcessMemoryInfo 会直接返回 0（踩过一次）。
    """
    if ctypes is None or not hasattr(ctypes, "WinDLL"):
        return None

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    get_memory = kernel32.K32GetProcessMemoryInfo
    get_memory.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(Counters),
        ctypes.wintypes.DWORD,
    ]
    get_memory.restype = ctypes.wintypes.BOOL
    ok = get_memory(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), ctypes.sizeof(counters)
    )
    return counters.PeakWorkingSetSize / (1024 * 1024) if ok else None


def dilate_codes(codes: np.ndarray, offsets: np.ndarray = NEIGHBOR_OFFSETS_26) -> np.ndarray:
    """体素 key 集合按邻域膨胀，返回排序去重的 key。"""
    if codes.size == 0:
        return codes.astype(np.uint64)
    indices = unpack_voxels(codes)
    expanded = (indices[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    return pack_voxels(expanded)


@dataclass
class OccupancyGrid:
    """与体素格点对齐的稠密 free / occupied 栅格。"""

    origin_index: np.ndarray
    shape: tuple[int, int, int]
    voxel_size: float
    free: np.ndarray = field(repr=False)
    occupied: np.ndarray = field(repr=False)

    @classmethod
    def from_bounds(
        cls,
        bounds_min: np.ndarray,
        bounds_max: np.ndarray,
        voxel_size: float,
        margin_m: float = 1.0,
    ) -> "OccupancyGrid":
        low = np.floor((bounds_min - margin_m) / voxel_size).astype(np.int64)
        high = np.ceil((bounds_max + margin_m) / voxel_size).astype(np.int64)
        shape = tuple(int(v) for v in (high - low + 1))
        cells = int(np.prod(shape))
        if cells > _MAX_GRID_CELLS:
            raise ValueError(
                f"occupancy grid too large: shape={shape} cells={cells}"
            )
        return cls(
            origin_index=low,
            shape=shape,
            voxel_size=voxel_size,
            free=np.zeros(shape, dtype=bool),
            occupied=np.zeros(shape, dtype=bool),
        )

    def indices_of(self, points: np.ndarray) -> np.ndarray:
        if points.size == 0:
            return np.empty((0, 3), dtype=np.int64)
        indices = (
            np.floor(points.astype(np.float64) / self.voxel_size).astype(np.int64)
            - self.origin_index
        )
        shape = np.asarray(self.shape, dtype=np.int64)
        inside = np.all((indices >= 0) & (indices < shape), axis=1)
        return indices[inside]

    def _mark(self, target: np.ndarray, points: np.ndarray) -> None:
        indices = self.indices_of(points)
        if indices.size:
            target[indices[:, 0], indices[:, 1], indices[:, 2]] = True

    def add_occupied(self, points: np.ndarray) -> None:
        self._mark(self.occupied, points)

    def add_free(self, points: np.ndarray) -> None:
        self._mark(self.free, points)

    def resolve(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """端点优先：同时被标为 free 与 occupied 的格点算 occupied。"""
        occupied = self.occupied
        free = self.free & ~occupied
        unknown = ~(free | occupied)
        return free, occupied, unknown

    def frontier_count(self) -> int:
        """free 体中 6 邻域仍存在 unknown 的格点数。"""
        free, _, unknown = self.resolve()
        adjacent = np.zeros_like(unknown)
        for axis, forward in ((0, True), (0, False), (1, True), (1, False), (2, True), (2, False)):
            src = [slice(None)] * 3
            dst = [slice(None)] * 3
            if forward:
                src[axis] = slice(0, -1)
                dst[axis] = slice(1, None)
            else:
                src[axis] = slice(1, None)
                dst[axis] = slice(0, -1)
            adjacent[tuple(dst)] |= unknown[tuple(src)]
        return int((free & adjacent).sum())

    def snapshot(self) -> dict:
        free, occupied, unknown = self.resolve()
        free_count = int(free.sum())
        occupied_count = int(occupied.sum())
        return {
            "free_voxels": free_count,
            "occupied_voxels": occupied_count,
            "unknown_voxels": int(unknown.sum()),
            "observed_voxels": free_count + occupied_count,
            "frontier_voxels": self.frontier_count(),
            "grid_cells": int(np.prod(self.shape)),
        }


def _mesh_geometry(mesh_aligned: np.ndarray, mesh_colors: np.ndarray, voxel_size: float):
    """完整 mesh 的中心/尺度 + 体素→颜色查找（两个导出函数共用，保证口径一致）。"""
    center = mesh_aligned.mean(axis=0, keepdims=True)
    scale = float(np.linalg.norm(mesh_aligned - center, axis=1).max())
    scale = scale if scale > 0 else 1.0
    mesh_codes = pack_voxels(voxel_indices(mesh_aligned, voxel_size))
    order = np.argsort(mesh_codes)
    codes_sorted = mesh_codes[order]
    colors_sorted = np.asarray(mesh_colors, dtype=np.float64)[order]
    uniq, first = np.unique(codes_sorted, return_index=True)
    counts = np.diff(np.append(first, codes_sorted.size))
    sums = np.add.reduceat(colors_sorted, first, axis=0)
    voxel_color = sums / counts[:, None]
    lookup = {int(c): voxel_color[i] for i, c in enumerate(uniq)}
    fallback = np.asarray(mesh_colors, dtype=np.float64).mean(axis=0)
    return center, scale, lookup, fallback


def _codes_to_points(codes: np.ndarray, voxel_size: float, points: int,
                     rng: np.random.Generator, lookup: dict, fallback: np.ndarray):
    idx = unpack_voxels(codes).astype(np.float64)
    pts = (idx + 0.5) * voxel_size
    cols = np.array([lookup.get(int(c), fallback) for c in codes], dtype=np.float32)
    sel = (rng.choice(pts.shape[0], points, replace=False)
           if pts.shape[0] > points else np.arange(pts.shape[0]))
    return pts[sel], cols[sel]


def export_stage_clouds(
    scene_id: str,
    stage_codes: dict[str, np.ndarray],
    mesh_aligned: np.ndarray,
    mesh_colors: np.ndarray,
    voxel_size: float,
    out_dir: Path,
    points: int = 2048,
) -> None:
    """把每个 stage 的**观测到的体素**导出成点云，口径与 `cloud_cache.npz` 一致。

    * 坐标：体素中心 `(idx + 0.5) * voxel_size`（与 `voxel_indices` 的 floor 约定配套）；
    * 颜色：取落在该体素内的 mesh 顶点平均色（缺色时退化为全场景平均色）；
    * 归一化：**用完整 mesh 的中心与尺度**（所有 stage 共用同一套变换），
      这样 stage 之间只差"看到多少"，不掺入逐 stage 重新归一化带来的尺度漂移；
    * 点数为 `points`（默认 2048，与训练时的 `cloud_cache` 对齐），多则随机下采样。
    """
    center, scale, lookup, fallback = _mesh_geometry(mesh_aligned, mesh_colors, voxel_size)
    rng = np.random.default_rng(int(scene_id.split("_")[0][5:]) * 1000 + 7)
    payload: dict[str, np.ndarray] = {
        "center": center.astype(np.float32), "scale": np.float32(scale),
    }
    for name, codes in stage_codes.items():
        pts, cols = _codes_to_points(codes, voxel_size, points, rng, lookup, fallback)
        payload[f"{name}_xyz"] = ((pts - center) / scale).astype(np.float32)
        payload[f"{name}_rgb"] = cols
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{scene_id}.npz", **payload)


def export_checkpoints(
    scene_id: str,
    codes_list: list[np.ndarray],
    records: list[dict],
    mesh_aligned: np.ndarray,
    mesh_colors: np.ndarray,
    voxel_size: float,
    out_dir: Path,
    points: int = 2048,
) -> None:
    """导出**固定因果间隔**的检查点（TARC 与连续可见性曲线共用）。

    与 `export_stage_clouds` 的唯一差别：这里的检查点由"累计可用采样帧数"驱动
    （Δ 固定），而不是由 mesh 覆盖率驱动——离线 stage 不能当时钟（见
    `docs/TARC替代方案.md` §5）。点云与颜色口径完全一致，可直接对比。
    """
    center, scale, lookup, fallback = _mesh_geometry(mesh_aligned, mesh_colors, voxel_size)
    rng = np.random.default_rng(int(scene_id.split("_")[0][5:]) * 7919 + 13)
    payload: dict[str, np.ndarray] = {
        "center": center.astype(np.float32), "scale": np.float32(scale),
        "n_checkpoints": np.int32(len(codes_list)),
    }
    for i, codes in enumerate(codes_list):
        pts, cols = _codes_to_points(codes, voxel_size, points, rng, lookup, fallback)
        payload[f"ckpt{i:03d}_xyz"] = ((pts - center) / scale).astype(np.float32)
        payload[f"ckpt{i:03d}_rgb"] = cols
    for key in ("usable_frames", "source_frame_index", "position", "n_observed_voxels",
                "n_overlap_voxels", "absolute_coverage", "pose_span_m"):
        payload[f"meta_{key}"] = np.array([float(r[key]) for r in records], dtype=np.float64)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{scene_id}.npz", **payload)


def _visibility_rows(
    scene_id: str, target: float, reached: int, partial: np.ndarray, instances: list[dict]
) -> list[dict]:
    rows: list[dict] = []
    for instance in instances:
        codes = instance["voxel_codes"]
        visible = int(np.intersect1d(partial, codes, assume_unique=True).size)
        rows.append(
            {
                "scene_id": scene_id,
                "target_absolute_coverage": target,
                "target_reached": reached,
                "instance_id": instance["instance_id"],
                "label": instance["label"],
                "instance_voxels": int(codes.size),
                "visible_voxels": visible,
                "visibility_ratio": visible / codes.size if codes.size else 0.0,
            }
        )
    return rows


def process_scene(scene_id: str, scene_dir: Path, config: dict) -> dict:
    """处理单个场景，返回可直接落盘的 dict。"""
    voxel_size = float(config["voxel_size_m"])
    frame_stride = int(config["frame_stride"])
    pixel_stride = int(config["pixel_stride"])
    ray_stride = int(config.get("occupancy_pixel_stride", 16))
    targets = [float(v) for v in config["absolute_coverage_targets"]]

    paths = {
        "sens": scene_dir / f"{scene_id}.sens",
        "mesh": scene_dir / f"{scene_id}_vh_clean_2.ply",
        "segs": scene_dir / f"{scene_id}_vh_clean_2.0.010000.segs.json",
        "aggregation": scene_dir / f"{scene_id}.aggregation.json",
        "metadata": scene_dir / f"{scene_id}.txt",
    }
    missing = [
        name for name, path in paths.items()
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        return {"scene_id": scene_id, "status": "missing_files:" + ",".join(missing)}

    started = time.perf_counter()
    axis = read_axis_alignment(paths["metadata"])
    # 可选导出：把每个 stage 的观测体素落成点云（见 export_stage_clouds）。
    # 不设 stage_cloud_dir 时行为与原来完全一致（只是多读一次 mesh 顶点）。
    export_dir = config.get("stage_cloud_dir")
    ckpt_dir_cfg = config.get("checkpoint_dir")
    if export_dir or ckpt_dir_cfg:      # 任一导出都需要 mesh 颜色
        mesh_points, mesh_colors = read_ply_vertices_rgb(paths["mesh"])
        mesh_aligned = transform_points(mesh_points, axis)
    else:
        mesh_colors = None
        mesh_aligned = transform_points(read_ply_vertices(paths["mesh"]), axis)
    full_codes = pack_voxels(voxel_indices(mesh_aligned, voxel_size))
    full_tolerant = dilate_codes(full_codes)
    instances = load_instances(
        mesh_aligned, paths["segs"], paths["aggregation"], voxel_size
    )

    bounds_min, bounds_max = mesh_aligned.min(axis=0), mesh_aligned.max(axis=0)
    grid = OccupancyGrid.from_bounds(
        bounds_min, bounds_max, voxel_size, float(config.get("occupancy_margin_m", 1.0))
    )

    reader = SensReader(paths["sens"])
    sampled = list(range(0, len(reader.frames), frame_stride))
    if sampled[-1] != len(reader.frames) - 1:
        sampled.append(len(reader.frames) - 1)

    ray_steps = max(2, int(math.ceil(float(config["max_depth_m"]) / voxel_size)))
    ray_t = np.linspace(0.0, 1.0, ray_steps, endpoint=False, dtype=np.float32)

    partial = np.empty(0, dtype=np.uint64)
    cumulative_absolute: list[int] = []
    cumulative_tolerant: list[int] = []
    stage_records: list[dict] = []
    stage_codes: dict[str, np.ndarray] = {}
    # 固定因果间隔的检查点（TARC / 连续可见性曲线用；Δ 以"累计可用采样帧"计）
    ckpt_interval = int(config.get("checkpoint_interval_usable_frames", 0) or 0)
    ckpt_dir = config.get("checkpoint_dir")
    ckpt_codes: list[np.ndarray] = []
    ckpt_records: list[dict] = []
    cam_x: list[float] = []
    cam_y: list[float] = []
    visibility_rows: list[dict] = []
    hit_targets: set[float] = set()
    invalid_poses = 0
    usable_frames = 0

    for position, frame_index in enumerate(sampled):
        pose = reader.frames[frame_index].camera_to_world
        valid_pose = bool(np.isfinite(pose).all() and not np.allclose(pose, 0))
        if not valid_pose:
            invalid_poses += 1

        points = reader.aligned_points(
            frame_index,
            axis,
            pixel_stride=pixel_stride,
            min_depth_m=float(config["min_depth_m"]),
            max_depth_m=float(config["max_depth_m"]),
        )
        if points.size and valid_pose:
            usable_frames += 1
            camera_center = (axis @ pose)[:3, 3]
            cam_x.append(float(camera_center[0]))
            cam_y.append(float(camera_center[1]))
            rays = reader.aligned_points(
                frame_index,
                axis,
                pixel_stride=ray_stride,
                min_depth_m=float(config["min_depth_m"]),
                max_depth_m=float(config["max_depth_m"]),
            )
            if rays.size:
                # 相机中心 -> 深度端点均匀取样；t<1 保证端点本身只计入 occupied
                samples = (
                    camera_center[None, None, :]
                    + ray_t[:, None, None] * (rays[None, :, :] - camera_center[None, None, :])
                ).reshape(-1, 3)
                grid.add_free(samples)
                grid.add_occupied(rays)
            partial = np.union1d(partial, pack_voxels(voxel_indices(points, voxel_size)))

        absolute_overlap = int(np.intersect1d(partial, full_codes, assume_unique=True).size)
        tolerant_overlap = int(np.intersect1d(partial, full_tolerant, assume_unique=True).size)
        cumulative_absolute.append(absolute_overlap)
        cumulative_tolerant.append(tolerant_overlap)
        if (ckpt_interval and ckpt_dir and usable_frames
                and usable_frames % ckpt_interval == 0):
            ckpt_codes.append(partial.copy())
            ckpt_records.append({
                "usable_frames": usable_frames,
                "source_frame_index": int(frame_index),
                "position": int(position),
                "n_observed_voxels": int(partial.size),
                "n_overlap_voxels": absolute_overlap,
                "absolute_coverage": absolute_overlap / max(full_codes.size, 1),
                # 相机位置包围盒对角线（在线可算；不是"完整轨迹"量）
                "pose_span_m": float(np.hypot(max(cam_x) - min(cam_x),
                                              max(cam_y) - min(cam_y))),
            })

        for target in targets:
            if target in hit_targets:
                continue
            if absolute_overlap >= target * full_codes.size:
                hit_targets.add(target)
                # 观测端膨胀只在 stage 跨越点与末帧计算：26 邻域膨胀 + unique 是
                # 每帧都做的话代价过高，而冻结 stage 定义只需要这几个关键点。
                tolerant_partial_overlap = int(
                    np.intersect1d(
                        dilate_codes(partial), full_codes, assume_unique=True
                    ).size
                )
                stage_records.append(
                    {
                        "target": target,
                        "reached": 1,
                        "position": position,
                        "frame_index": sampled[position],
                        "absolute_overlap": absolute_overlap,
                        "tolerant_overlap": tolerant_overlap,
                        "tolerant_partial_overlap": tolerant_partial_overlap,
                        "occupancy": grid.snapshot(),
                    }
                )
                visibility_rows.extend(
                    _visibility_rows(scene_id, target, 1, partial, instances)
                )
                if export_dir:
                    stage_codes[f"stage{int(round(target * 100))}"] = partial.copy()

        if position % 100 == 0 or position == len(sampled) - 1:
            print(
                f"    {scene_id}: {position + 1}/{len(sampled)} 帧，"
                f"partial={partial.size}，覆盖率={absolute_overlap / max(full_codes.size, 1):.3f}",
                flush=True,
            )

    if not cumulative_absolute:
        return {"scene_id": scene_id, "status": "no_frames"}

    final_absolute = cumulative_absolute[-1]
    final_tolerant = cumulative_tolerant[-1]
    final_tolerant_partial = int(
        np.intersect1d(dilate_codes(partial), full_codes, assume_unique=True).size
    )
    final_snapshot = grid.snapshot()

    stage_rows: list[dict] = []
    for target in targets:
        record = next((r for r in stage_records if r["target"] == target), None)
        reached = 1 if record else 0
        if record is None:
            # 未达成的 stage 用最终状态表示，并显式标出未达成
            stage_rows.append(
                {
                    "scene_id": scene_id,
                    "target_absolute_coverage": target,
                    "target_reached": 0,
                    "sample_position": len(sampled) - 1,
                    "source_frame_index": sampled[-1],
                    "mesh_overlap_voxels": final_absolute,
                    "absolute_mesh_coverage": final_absolute / full_codes.size,
                    "tolerant_mesh_coverage": final_tolerant / full_tolerant.size,
                    "tolerant_partial_coverage": final_tolerant_partial / full_codes.size,
                    "relative_to_final_overlap": 1.0 if final_absolute else 0.0,
                    **final_snapshot,
                }
            )
            visibility_rows.extend(
                _visibility_rows(scene_id, target, 0, partial, instances)
            )
            continue
        stage_rows.append(
            {
                "scene_id": scene_id,
                "target_absolute_coverage": target,
                "target_reached": reached,
                "sample_position": record["position"],
                "source_frame_index": record["frame_index"],
                "mesh_overlap_voxels": record["absolute_overlap"],
                "absolute_mesh_coverage": record["absolute_overlap"] / full_codes.size,
                "tolerant_mesh_coverage": record["tolerant_overlap"] / full_tolerant.size,
                "tolerant_partial_coverage": record["tolerant_partial_overlap"]
                / full_codes.size,
                "relative_to_final_overlap": record["absolute_overlap"] / final_absolute
                if final_absolute
                else 0.0,
                **record["occupancy"],
            }
        )

    result = {
        "scene_id": scene_id,
        "status": "complete",
        "voxel_size_m": voxel_size,
        "frames_total": len(reader.frames),
        "sampled_frames": len(sampled),
        "usable_frames": usable_frames,
        "invalid_pose_frames": invalid_poses,
        "invalid_pose_rate": invalid_poses / len(sampled),
        "mesh_vertices": int(mesh_aligned.shape[0]),
        "full_mesh_voxels": int(full_codes.size),
        "full_tolerant_voxels": int(full_tolerant.size),
        "final_partial_voxels": int(partial.size),
        "final_mesh_overlap": final_absolute,
        "final_absolute_coverage": final_absolute / full_codes.size if full_codes.size else 0.0,
        "final_tolerant_coverage": final_tolerant / full_tolerant.size if full_tolerant.size else 0.0,
        "final_tolerant_partial_coverage": final_tolerant_partial / full_codes.size
        if full_codes.size
        else 0.0,
        "final_partial_precision": final_absolute / partial.size if partial.size else 0.0,
        "instances": len(instances),
        "mesh_bbox_min": bounds_min.tolist(),
        "mesh_bbox_max": bounds_max.tolist(),
        "occupancy_final": final_snapshot,
        "stages": stage_rows,
        "instance_visibility": visibility_rows,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if export_dir:
        stage_codes["final"] = partial.copy()
        export_stage_clouds(
            scene_id, stage_codes, mesh_aligned, mesh_colors, voxel_size, Path(export_dir)
        )
        result["stage_clouds"] = str(Path(export_dir) / f"{scene_id}.npz")
    if ckpt_dir and ckpt_codes:
        export_checkpoints(
            scene_id, ckpt_codes, ckpt_records, mesh_aligned, mesh_colors, voxel_size,
            Path(ckpt_dir),
        )
        result["checkpoints"] = {"path": str(Path(ckpt_dir) / f"{scene_id}.npz"),
                                 "n": len(ckpt_codes),
                                 "interval_usable_frames": ckpt_interval}
    del partial, mesh_aligned, full_codes, full_tolerant, grid
    gc.collect()
    return result


SCENE_FIELDS = [
    "scene_id", "status", "voxel_size_m", "frames_total", "sampled_frames",
    "usable_frames", "invalid_pose_frames", "invalid_pose_rate", "mesh_vertices",
    "full_mesh_voxels", "full_tolerant_voxels", "final_partial_voxels",
    "final_mesh_overlap", "final_absolute_coverage", "final_tolerant_coverage",
    "final_tolerant_partial_coverage", "final_partial_precision", "instances",
    "elapsed_seconds",
]

STAGE_FIELDS = [
    "scene_id", "target_absolute_coverage", "target_reached", "sample_position",
    "source_frame_index", "mesh_overlap_voxels", "absolute_mesh_coverage",
    "tolerant_mesh_coverage", "tolerant_partial_coverage", "relative_to_final_overlap",
    "free_voxels", "occupied_voxels", "unknown_voxels", "observed_voxels",
    "frontier_voxels", "grid_cells",
]

VISIBILITY_FIELDS = [
    "scene_id", "target_absolute_coverage", "target_reached", "instance_id",
    "label", "instance_voxels", "visible_voxels", "visibility_ratio",
]


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_pipeline(
    project_root: Path,
    config: dict,
    tag: str = "",
    scenes: list[str] | None = None,
) -> dict:
    """逐场景处理 + 断点续跑 + 汇总表。"""
    scan_root = project_root / config["scan_root"]
    scene_list = scenes if scenes is not None else list(config["scenes"])
    out_dir = project_root / "outputs" / "partial" / (tag or "main")
    out_dir.mkdir(parents=True, exist_ok=True)
    table_dir = project_root / "outputs" / "tables"
    suffix = f"_{tag}" if tag else ""

    started = time.perf_counter()
    results: list[dict] = []
    for index, scene_id in enumerate(scene_list, start=1):
        cached = out_dir / f"{scene_id}.json"
        if cached.exists() and config.get("resume", True):
            previous = json.loads(cached.read_text(encoding="utf-8"))
            # 只跳过真正成功的场景。失败的缓存必须重试，否则 MemoryError 之类的
            # 一次性故障会被永久记录成"已完成"（踩过一次）。
            if previous.get("status") == "complete":
                results.append(previous)
                continue

        print(f"[{index}/{len(scene_list)}] {scene_id}", flush=True)
        try:
            result = process_scene(scene_id, scan_root / scene_id, config)
        except Exception as exc:  # noqa: BLE001 - 单场景失败要记录而不是中断
            result = {
                "scene_id": scene_id,
                "status": f"error:{type(exc).__name__}:{exc}",
            }
        cached.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        results.append(result)
        gc.collect()
        memory = peak_working_set_mb()
        if result["status"] == "complete":
            memory_text = f"，峰值内存 {memory:.0f} MB" if memory else ""
            print(
                f"    完成：覆盖率 {result['final_absolute_coverage']:.3f}"
                f"（容差口径 {result['final_tolerant_coverage']:.3f}），"
                f"{result['elapsed_seconds']:.1f}s{memory_text}",
                flush=True,
            )
        else:
            print(f"    失败：{result['status']}", flush=True)

    scene_rows = [r for r in results if r.get("status") == "complete"]
    _write_csv(
        table_dir / f"partial_scene_metrics{suffix}.csv", scene_rows, SCENE_FIELDS
    )
    _write_csv(
        table_dir / f"partial_stage_metrics{suffix}.csv",
        [row for r in scene_rows for row in r["stages"]],
        STAGE_FIELDS,
    )
    _write_csv(
        table_dir / f"partial_instance_visibility{suffix}.csv",
        [row for r in scene_rows for row in r["instance_visibility"]],
        VISIBILITY_FIELDS,
    )

    failed = [r for r in results if r.get("status") != "complete"]
    summary = {
        "tag": tag,
        "scenes_requested": len(scene_list),
        "scenes_complete": len(scene_rows),
        "scenes_failed": len(failed),
        "failures": {r["scene_id"]: r["status"] for r in failed},
        "elapsed_seconds": time.perf_counter() - started,
        "peak_working_set_mb": peak_working_set_mb(),
        "voxel_size_m": config["voxel_size_m"],
    }
    log_dir = project_root / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"partial_pipeline{suffix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
