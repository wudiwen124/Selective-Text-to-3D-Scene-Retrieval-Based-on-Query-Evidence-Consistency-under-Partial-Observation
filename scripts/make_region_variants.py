"""Batch-1 分析（1.1）：把"区域"这个因素拆干净——连续区域 vs 散点集合，各 5 次抽样。

为什么需要：现有对照 `rand_region/` 是从 mesh 体素里**均匀随机抽同数量体素**，
所以它是**散点集合**（实测 stage20 的中位半径约为轨迹云的 2 倍），
而轨迹云是**连续一片**。于是 C1（轨迹 vs 随机）同时改变了"偏置"和"连续性"。

本脚本对每个场景、每个 stage、每个 draw 生成两种对照（与轨迹**同体素数**、干净 mesh 点）：

* `contig{r}_<stage>`：**连续区域**——随机种子体素做 6-邻域 flood fill 直到 m 个体素
  （用 numpy 向量化 BFS + searchsorted 判邻，避免 Python 逐点循环）；
* `scat{r}_<stage>`：**散点集合**——均匀随机抽 m 个体素（与旧对照同规则，只是换了种子）。

两者合起来可以把 2×2 拆开：轨迹(连续,有偏) / contig(连续,无偏) / scat(散点,无偏)。

用法：
    python scripts/make_region_variants.py --draws 5 --workers 6
产出：data/processed/region_variants/<scene>.npz
"""

from __future__ import annotations

import argparse
import csv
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
STAGE_TAGS = ("20", "40", "60", "80", "final")
TAG_COVERAGE = {"20": 20, "40": 40, "60": 60, "80": 80, "final": 100}
VOXEL = 0.05
POINTS = 2048
STEP = 1 << 21                      # 体素编码里每个轴的位宽


def read_list(path: Path) -> list[str]:
    return [l.split()[0] for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def contiguous_mask(codes: np.ndarray, m: int, rng: np.random.Generator,
                    offsets: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """在体素编码集合里取一个**连续**子集，大小为 m；返回 (mask, 用到的种子数)。

    邻接默认用 **26-邻域**：5 cm 体素化的 mesh 表面常常只共享边/角，
    6-邻域会让 flood fill 在孤立种子上只长出 1 个体素（实测），
    于是"连续区域"退化成"许多小碎块"，与设计意图不符。
    """
    codes = codes.astype(np.int64)          # 编码 < 2^63，用 int64 避免 uint64 溢出
    used = np.zeros(codes.size, bool)
    if offsets is None:
        offsets = np.array([a * STEP * STEP + b * STEP + c
                            for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                            if (a, b, c) != (0, 0, 0)], dtype=np.int64)
    seeds = 0
    comps = 0
    while used.sum() < m:
        avail = np.flatnonzero(~used)
        if avail.size == 0:
            break
        seed = int(avail[rng.integers(avail.size)])
        seeds += 1
        comps += 1
        frontier = codes[seed:seed + 1]
        used[seed] = True
        while frontier.size and used.sum() < m:
            nb = (frontier.astype(np.int64)[:, None] + offsets[None, :]).ravel()
            pos = np.searchsorted(codes, nb)
            ok = pos < codes.size
            pos_c = np.where(ok, pos, 0)
            hit = ok & (codes[pos_c] == nb) & (~used[pos_c])
            new = np.unique(pos_c[hit])
            if new.size == 0:
                break
            new = new[: int(m - used.sum())]
            used[new] = True
            frontier = codes[new]
    return used, comps


def process(scene: str, partial_dir: Path, out_dir: Path, draws: int, seed: int,
            json_dir: Path) -> dict | str:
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
                 | idx_all[:, 2].astype(np.uint64))
    all_codes = np.unique(vtx_codes)
    base = int(scene.split("_")[0][5:])
    payload: dict[str, np.ndarray] = {"center": center.astype(np.float32),
                                      "scale": np.float32(scale)}
    z = np.load(partial_dir / f"{scene}.npz")
    # **观测区域的大小**：该 stage 实际与 mesh 相交的体素数（来自 partial json），
    # 不是"2048 个采样点占据的体素数"——后者小一个数量级，会让对照不匹配覆盖率。
    meta_json = json.loads((json_dir / f"{scene}.json").read_text(encoding="utf-8"))
    stage_voxels = {f"stage{int(round(s['target_absolute_coverage'] * 100))}":
                    int(s["mesh_overlap_voxels"]) for s in meta_json["stages"]}
    rows = []
    for tag in STAGE_TAGS:
        key = f"stage{tag}_xyz" if tag != "final" else "final_xyz"
        if key not in z:
            continue
        m = int(np.clip(stage_voxels.get(f"stage{TAG_COVERAGE[tag]}", 0) or 8,
                        8, all_codes.size))
        for r in range(1, draws + 1):
            rng = np.random.default_rng(base * 7919 + r * 104729 + int(tag.replace("final", "99")))
            pmask, n_comp = contiguous_mask(all_codes, m, rng)
            pick = np.sort(rng.choice(all_codes.size, m, replace=False))   # 散点对照
            for name, mask in (("contig", pmask), ("scat", None)):
                chosen = all_codes[mask] if mask is not None else all_codes[pick]
                vidx = np.flatnonzero(np.isin(vtx_codes, chosen))
                if vidx.size == 0:
                    vidx = np.arange(pts.shape[0])
                sel = rng.choice(vidx, POINTS, replace=vidx.size < POINTS)
                payload[f"{name}{r}_{tag}_xyz"] = ((pts[sel] - center) / scale).astype(np.float32)
                payload[f"{name}{r}_{tag}_rgb"] = cols[sel].astype(np.float32)
                sel_pts = pts[sel]
                rows.append({"scene_id": scene, "stage": tag, "kind": name, "draw": r,
                             "target_voxels": m, "n_components": n_comp if name == "contig" else np.nan,
                             "coverage_of_mesh": m / max(all_codes.size, 1),
                             "mesh_voxels": int(all_codes.size),
                             "median_radius": float(np.median(np.linalg.norm(
                                 sel_pts - sel_pts.mean(0), axis=1)))})
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **payload)
    return {"status": "ok", "rows": rows}


def _worker(args):
    try:
        return args[0], process(*args)
    except Exception as exc:                       # noqa: BLE001
        return args[0], f"error {type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial-dir", default=str(ROOT / "data" / "processed" / "partial_clouds"))
    ap.add_argument("--partial-json-dir", default=str(ROOT / "outputs" / "partial" / "main"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "region_variants"))
    ap.add_argument("--gallery", default=str(ROOT / "configs" / "prototype_scenes.txt"))
    ap.add_argument("--scenes-file", default=None)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261011)
    args = ap.parse_args()
    scenes = read_list(Path(args.scenes_file or args.gallery))
    started = time.perf_counter()
    tasks = [(s, Path(args.partial_dir), Path(args.out), args.draws, args.seed,
              Path(args.partial_json_dir)) for s in scenes]
    meta_rows: list[dict] = []
    with mp.Pool(args.workers) as pool:
        for i, (scene, res) in enumerate(pool.imap_unordered(_worker, tasks), 1):
            if isinstance(res, dict):
                meta_rows += res["rows"]
                status = res["status"]
            else:
                status = res
            if i % 10 == 0 or i == len(tasks) or not status.startswith(("ok", "skipped")):
                print(f"  [{i}/{len(tasks)}] {scene}: {status}", flush=True)
    meta_csv = ROOT / "outputs" / "tables" / "region_variants_meta.csv"
    if meta_rows:
        meta_csv.parent.mkdir(parents=True, exist_ok=True)
        with meta_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(meta_rows[0].keys()))
            w.writeheader()
            w.writerows(meta_rows)
        print(f"写入元数据 {meta_csv}（{len(meta_rows)} 行）")
    print(f"完成，用时 {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
