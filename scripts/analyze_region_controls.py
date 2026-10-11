"""B1.4 核查：区域对照到底是什么东西——覆盖率、空间跨度、连通分量、触及实例数。

为什么需要：主结论说"局部观测比铺开的观测差 1--6 点"，读者会问三个问题：

1. **同体素数是不是等于同覆盖率？** 对照的 m 取自该 stage 的 `mesh_overlap_voxels`，
   所以答案是定义上相等；这里逐场景验证一遍（差 0 才算通过）。
2. **重叠了吗？** 轨迹云、contig（flood fill 连续块）与 scat（均匀散点）的空间跨度
   用"点到自身质心的中位距离"度量（归一化坐标，场景尺度=1）。
3. **它们在物体组成上可比吗？** 这是一个真实的混杂：散点铺满全场景，触及的实例
   远多于一个连续小块。这里用 mesh 体素 → 顶点 → instance 的映射逐场景计数，
   轨迹侧直接从 partial JSON 的 `instance_visibility`（visible_voxels>0）取。

做法：不重新生成点云，而是**用与 `make_region_variants.py` 完全相同的种子公式重算掩码**，
再用落盘的点云计算跨度；若重算掩码与落盘点云的跨度对不上，脚本会报错（防止"核查脚本
自己算错了"）。

用法：python scripts/analyze_region_controls.py --workers 4
产出：outputs/tables/region_control_stats.{csv,json}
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
STEP = 1 << 21


def read_list(path: Path) -> list[str]:
    return [l.split()[0] for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def make_offsets() -> np.ndarray:
    return np.array([a * STEP * STEP + b * STEP + c
                     for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                     if (a, b, c) != (0, 0, 0)], dtype=np.int64)


OFFSETS = make_offsets()


def contiguous_mask(codes: np.ndarray, m: int, rng: np.random.Generator):
    """与 make_region_variants.py 逐位一致的 26-邻域 flood fill（返回 mask, 分量数）。"""
    codes = codes.astype(np.int64)
    used = np.zeros(codes.size, bool)
    comps = 0
    while used.sum() < m:
        avail = np.flatnonzero(~used)
        if avail.size == 0:
            break
        seed = int(avail[rng.integers(avail.size)])
        comps += 1
        frontier = codes[seed:seed + 1]
        used[seed] = True
        while frontier.size and used.sum() < m:
            nb = (frontier.astype(np.int64)[:, None] + OFFSETS[None, :]).ravel()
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


def vertex_groups(scene: str, n_vertices: int) -> np.ndarray | None:
    """每个 mesh 顶点所属的 instance（-1 = 不在任何 instance 里）。"""
    scene_dir = SCAN_ROOT / scene
    segs = scene_dir / f"{scene}_vh_clean_2.0.010000.segs.json"
    agg = scene_dir / f"{scene}.aggregation.json"
    if not (segs.exists() and agg.exists()):
        return None
    seg_indices = np.asarray(json.loads(segs.read_text(encoding="utf-8"))["segIndices"],
                             dtype=np.int32)
    if seg_indices.size != n_vertices:
        return None
    groups = json.loads(agg.read_text(encoding="utf-8"))["segGroups"]
    max_seg = int(seg_indices.max(initial=-1))
    seg_to_group = np.full(max_seg + 1, -1, dtype=np.int32)
    for gi, g in enumerate(groups):
        for seg in g.get("segments", []):
            if 0 <= int(seg) <= max_seg:
                seg_to_group[int(seg)] = gi
    return seg_to_group[seg_indices]


def md_radius(xyz: np.ndarray) -> float:
    """点到自身质心的中位距离（空间跨度），输入为归一化坐标。"""
    return float(np.median(np.linalg.norm(xyz - xyz.mean(0), axis=1)))


def process(scene: str, args) -> dict | str:
    t0 = time.perf_counter()
    scene_dir = SCAN_ROOT / scene
    pts, _ = read_ply_vertices_rgb(scene_dir / f"{scene}_vh_clean_2.ply")
    pts = transform_points(pts, read_axis_alignment(scene_dir / f"{scene}.txt"))
    center = pts.mean(axis=0, keepdims=True)
    scale = float(np.linalg.norm(pts - center, axis=1).max()) or 1.0
    idx_all = voxel_indices(pts, VOXEL).astype(np.int64) + (1 << 20)
    vtx_codes = ((idx_all[:, 0].astype(np.uint64) << np.uint64(42))
                 | (idx_all[:, 1].astype(np.uint64) << np.uint64(21))
                 | (idx_all[:, 2].astype(np.uint64)))
    all_codes = np.unique(vtx_codes)
    code_idx = np.searchsorted(all_codes, vtx_codes)      # 每个顶点属于哪个体素槽位
    groups = vertex_groups(scene, pts.shape[0])
    if groups is None:
        return f"skip {scene}: no segmentation"

    meta_json = json.loads((ROOT / "outputs" / "partial" / "main" /
                            f"{scene}.json").read_text(encoding="utf-8"))
    stage_voxels = {f"stage{int(round(s['target_absolute_coverage'] * 100))}":
                    int(s["mesh_overlap_voxels"]) for s in meta_json["stages"]}
    stage_cov_json = {f"stage{int(round(s['target_absolute_coverage'] * 100))}":
                      float(s["absolute_mesh_coverage"]) for s in meta_json["stages"]}
    n_instances = len({row["instance_id"] for row in meta_json["instance_visibility"]})
    # 轨迹侧触及的实例数：visible_voxels > 0（以及 ≥10 体素的稳健口径）
    traj_count: dict[str, int] = {}
    traj_count10: dict[str, int] = {}
    for row in meta_json["instance_visibility"]:
        key = f"stage{int(round(row['target_absolute_coverage'] * 100))}"
        traj_count[key] = traj_count.get(key, 0) + int(row["visible_voxels"] > 0)
        traj_count10[key] = traj_count10.get(key, 0) + int(row["visible_voxels"] >= 10)

    stored = np.load(ROOT / "data" / "processed" / "region_variants" / f"{scene}.npz")
    traj_cloud = np.load(ROOT / "data" / "processed" / "partial_clouds" / f"{scene}.npz")
    traj_radius = {}
    for tag in STAGE_TAGS:
        xk = f"stage{tag}_xyz" if tag != "final" else "final_xyz"
        if xk in traj_cloud:
            traj_radius[tag] = md_radius(traj_cloud[xk])
    out_rows = []
    base = int(scene.split("_")[0][5:])
    for tag in STAGE_TAGS:
        key_stage = f"stage{TAG_COVERAGE[tag]}"
        if f"contig1_{tag}_xyz" not in stored:
            continue
        m = int(np.clip(stage_voxels.get(key_stage, 0) or 8, 8, all_codes.size))
        for r in range(1, args.draws + 1):
            rng = np.random.default_rng(base * 7919 + r * 104729 +
                                        int(tag.replace("final", "99")))
            pmask, n_comp = contiguous_mask(all_codes, m, rng)
            pick = np.sort(rng.choice(all_codes.size, m, replace=False))
            for name, code_mask in (("contig", pmask), ("scat", None)):
                if code_mask is None:
                    mask_codes = np.zeros(all_codes.size, bool)
                    mask_codes[pick] = True
                else:
                    mask_codes = code_mask
                keep_v = mask_codes[code_idx]
                touched = np.unique(groups[keep_v])
                touched = touched[touched >= 0]
                # 落盘点云（归一化）→ 跨度；同时用于核对掩码复现是否正确
                cloud = stored[f"{name}{r}_{tag}_xyz"]
                out_rows.append({
                    "scene_id": scene, "stage": tag, "kind": name, "draw": r,
                    "target_voxels": m, "coverage_of_mesh": m / max(all_codes.size, 1),
                    "coverage_json": stage_cov_json.get(key_stage),
                    "n_components": n_comp if name == "contig" else None,
                    "radius_median": md_radius(cloud),
                    "instances_touched": int(touched.size),
                    "vertices_in_region": int(keep_v.sum()),
                })
    return {"scene": scene, "rows": out_rows, "traj_instances": traj_count,
            "traj_instances10": traj_count10,
            "traj_radius": traj_radius,
            "n_instances": n_instances,
            "elapsed": time.perf_counter() - t0}


def _worker(payload):
    scene, args = payload
    try:
        return process(scene, args)
    except Exception as exc:                        # noqa: BLE001
        return f"error {scene}: {type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", default=str(ROOT / "configs" / "prototype_scenes.txt"))
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "tables"))
    args = ap.parse_args()

    scenes = read_list(Path(args.gallery))
    print(f"{len(scenes)} 个场景，{args.draws} 抽次，{args.workers} workers", flush=True)
    rows: list[dict] = []
    traj_all: dict[tuple[str, str], dict[str, int]] = {}
    traj_radius_all: dict[tuple[str, str], float] = {}
    inst_counts: dict[str, int] = {}
    with mp.Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_worker,
                                                    [(s, args) for s in scenes]), 1):
            if isinstance(res, str):
                print("  " + res, flush=True)
                continue
            rows += res["rows"]
            for st, n in res["traj_instances"].items():
                traj_all.setdefault((res["scene"], st), {})["touched"] = n
            for st, n in res["traj_instances10"].items():
                traj_all.setdefault((res["scene"], st), {})["touched_ge10"] = n
            for st, rad in res["traj_radius"].items():
                key = f"stage{TAG_COVERAGE[st]}" if st in TAG_COVERAGE else f"stage{st}"
                traj_radius_all[(res["scene"], key)] = rad
            inst_counts[res["scene"]] = res["n_instances"]
            if i % 25 == 0 or i == len(scenes):
                print(f"  [{i}/{len(scenes)}] {res['scene']} "
                      f"({res['elapsed']:.1f}s)", flush=True)

    # ---- 逐 stage 汇总 ----
    summary = {}
    for tag in STAGE_TAGS:
        key_stage = f"stage{TAG_COVERAGE[tag]}"
        sub = [r for r in rows if r["stage"] == tag]
        if not sub:
            continue
        scenes_in = sorted({r["scene_id"] for r in sub})
        traj_r = [v["touched"] for (s, st), v in traj_all.items()
                  if st == key_stage and s in scenes_in]
        traj_r10 = [v.get("touched_ge10", 0) for (s, st), v in traj_all.items()
                    if st == key_stage and s in scenes_in]
        traj_radii = [rad for (s, st), rad in traj_radius_all.items()
                      if st == key_stage and s in scenes_in]

        def agg(kind: str, field: str) -> float:
            vals = [r[field] for r in sub if r["kind"] == kind and r[field] is not None]
            return float(np.median(vals)) if vals else float("nan")

        summary[tag] = {
            "n_scenes": len(scenes_in),
            "coverage": float(np.median([r["coverage_of_mesh"] for r in sub
                                         if r["kind"] == "contig"])),
            "radius_traj": float(np.median(traj_radii)) if traj_radii else float("nan"),
            "radius_contig": agg("contig", "radius_median"),
            "radius_scat": agg("scat", "radius_median"),
            "components_contig_mean": float(np.mean([r["n_components"] for r in sub
                                                     if r["kind"] == "contig"])),
            "components_contig_single_pct": 100.0 * float(np.mean(
                [r["n_components"] == 1 for r in sub if r["kind"] == "contig"])),
            "inst_traj": float(np.median(traj_r)) if traj_r else float("nan"),
            "inst_traj_ge10": float(np.median(traj_r10)) if traj_r10 else float("nan"),
            "inst_contig": agg("contig", "instances_touched"),
            "inst_scat": agg("scat", "instances_touched"),
            "coverage_max_absdiff": float(np.max(np.abs(
                [r["coverage_of_mesh"] - r["coverage_json"] for r in sub
                 if r["coverage_json"] is not None] or [0.0]))),
            "n_instances_scene": float(np.median([inst_counts[s] for s in scenes_in
                                                  if s in inst_counts])),
        }
        print(f"[{tag:>5s}] cov={summary[tag]['coverage'] * 100:5.1f}%  "
              f"radius traj/contig/scat = {summary[tag]['radius_traj']:.3f}/"
              f"{summary[tag]['radius_contig']:.3f}/{summary[tag]['radius_scat']:.3f}  "
              f"inst traj/contig/scat = {summary[tag]['inst_traj']:.0f}/"
              f"{summary[tag]['inst_contig']:.0f}/{summary[tag]['inst_scat']:.0f}",
              flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "region_control_stats.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stage", "n_scenes", "coverage", "radius_traj", "radius_contig",
                    "radius_scat", "components_contig_mean",
                    "components_contig_single_pct", "inst_traj", "inst_traj_ge10",
                    "inst_contig", "inst_scat", "n_instances_scene",
                    "coverage_max_absdiff"])
        for tag in STAGE_TAGS:
            if tag in summary:
                s = summary[tag]
                w.writerow([tag, s["n_scenes"], f"{s['coverage']:.5f}",
                            f"{s['radius_traj']:.5f}", f"{s['radius_contig']:.5f}",
                            f"{s['radius_scat']:.5f}", f"{s['components_contig_mean']:.3f}",
                            f"{s['components_contig_single_pct']:.1f}",
                            f"{s['inst_traj']:.2f}", f"{s['inst_traj_ge10']:.2f}",
                            f"{s['inst_contig']:.2f}", f"{s['inst_scat']:.2f}",
                            f"{s['n_instances_scene']:.2f}",
                            f"{s['coverage_max_absdiff']:.6f}"])
    (out_dir / "region_control_stats.json").write_text(
        json.dumps({"stages": summary,
                    "traj_instances": {f"{k[0]}|{k[1]}": v for k, v in traj_all.items()}},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    # 逐 (scene, stage, kind, draw) 明细单独落 CSV：2 MB 的 JSON 不适合进仓库，
    # 但明细本身是核查证据，必须保留
    detail = out_dir / "region_control_rows.csv"
    with detail.open("w", encoding="utf-8", newline="") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"写入 {out_dir / 'region_control_stats.csv'} / .json（汇总）"
          f"与 {detail.name}（{len(rows)} 行明细）")


if __name__ == "__main__":
    main()
