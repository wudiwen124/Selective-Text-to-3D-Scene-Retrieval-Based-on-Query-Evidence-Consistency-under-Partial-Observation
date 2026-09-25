"""Gate-0 pilot analysis for three downloaded ScanNet/SceneDepict scenes."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import ctypes
import ctypes.wintypes
import csv
import json
import math
import os
import re
import time

import numpy as np

from .scannet_io import (
    SensReader,
    load_instances,
    pack_voxels,
    read_axis_alignment,
    read_ply_vertices,
    transform_points,
    voxel_indices,
)


DEFAULT_ALIASES = {
    "sofa": "couch",
    "television": "tv",
    "television set": "tv",
    "fridge": "refrigerator",
    "bookcase": "shelf",
    "bookshelf": "shelf",
    "night stand": "nightstand",
    "garbage can": "trash can",
    "garbage bin": "trash can",
    "wastebasket": "trash can",
    "armchair": "chair",
    "backpack": "bag",
}

ANNOTATION_CANONICAL = {
    "armchair": "chair",
    "backpack": "bag",
    "shoes": "shoe",
    "sofa": "couch",
    "bookcase": "shelf",
    "bookshelf": "shelf",
    "fridge": "refrigerator",
}

EXCLUDED_QUERY_UNITS = {"wall", "floor", "ceiling", "doorframe", "object"}

MANUAL_AUDIT_NOTES = {
    0: "chair absent from aggregation; 'ottoman type coffee table' also triggers a likely over-specific unit",
    4: "chair absent; cupboard/closet versus cabinet is an annotation-granularity ambiguity",
    7: "office chair described but chair absent from aggregation",
    10: "stool described but absent from aggregation",
    17: "pink backpack and blue trash cans described but absent from aggregation",
    18: "pink bag and pillow described but absent from aggregation",
    19: "pink bag described but absent from aggregation",
    22: "green coffee table described but absent from aggregation",
}


def _peak_working_set_mb() -> float | None:
    if os.name != "nt":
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


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _intersection_size(left: set[int], right_sorted: np.ndarray) -> int:
    if not left or right_sorted.size == 0:
        return 0
    left_array = np.fromiter(left, dtype=np.uint64, count=len(left))
    return int(np.intersect1d(left_array, right_sorted, assume_unique=False).size)


def _build_phrase_map(scene_label_sets: dict[str, set[str]]) -> dict[str, str]:
    labels = set().union(*scene_label_sets.values()) - EXCLUDED_QUERY_UNITS
    phrase_map: dict[str, str] = {label: label for label in labels}
    for alias, canonical in DEFAULT_ALIASES.items():
        if canonical in labels:
            phrase_map[alias] = canonical
    for label in list(labels):
        if label.endswith("y"):
            phrase_map[label[:-1] + "ies"] = label
        elif label.endswith(("s", "x", "ch", "sh")):
            phrase_map[label + "es"] = label
        else:
            phrase_map[label + "s"] = label
    return phrase_map


def _extract_units(text: str, phrase_map: dict[str, str]) -> list[str]:
    normalized = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    candidates: list[tuple[int, int, str]] = []
    for phrase, canonical in phrase_map.items():
        for match in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", normalized):
            candidates.append((match.start(), match.end(), canonical))
    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    accepted: list[tuple[int, int, str]] = []
    for candidate in candidates:
        start, end, _ = candidate
        if any(not (end <= a or start >= b) for a, b, _ in accepted):
            continue
        accepted.append(candidate)
    return sorted({canonical for _, _, canonical in accepted})


def _query_audit(
    descriptions_path: Path,
    scenes: list[str],
    scene_label_sets: dict[str, set[str]],
) -> tuple[list[dict], list[dict]]:
    descriptions = json.loads(descriptions_path.read_text(encoding="utf-8"))
    selected = [item for item in descriptions if item["scene_id"] in set(scenes)]
    phrase_map = _build_phrase_map(scene_label_sets)
    scene_count = len(scenes)
    audit_rows: list[dict] = []
    for query_id, item in enumerate(selected):
        scene_id = item["scene_id"]
        units = _extract_units(item["description"], phrase_map)
        gt_labels = scene_label_sets[scene_id]
        all_present = bool(units) and set(units).issubset(gt_labels)
        missing_units = sorted(set(units) - gt_labels)
        candidates = [sid for sid in scenes if set(units).issubset(scene_label_sets[sid])] if units else []
        candidate_count = len(candidates)
        d_abs = (
            math.log(scene_count / candidate_count) / math.log(scene_count)
            if candidate_count > 0 and scene_count > 1
            else ""
        )
        audit_rows.append(
            {
                "query_id": query_id,
                "scene_id": scene_id,
                "description": item["description"],
                "mapped_units": "|".join(units),
                "M": len(units),
                "all_mapped_units_present_in_gt": int(all_present),
                "missing_from_gt_annotation": "|".join(missing_units),
                "candidate_scenes": "|".join(candidates),
                "candidate_count": candidate_count,
                "D_abs_pilot": d_abs,
                "audit_scope": "30-query lexical pilot with manual review of all consistency failures",
                "manual_review": (
                    MANUAL_AUDIT_NOTES.get(query_id, "mapped units consistent with aggregation")
                    if units
                    else "no deterministic object unit extracted"
                ),
            }
        )

    total = len(audit_rows)
    mapped = sum(int(row["M"] > 0) for row in audit_rows)
    usable = sum(int(row["all_mapped_units_present_in_gt"]) for row in audit_rows)
    usable_candidates = [int(row["candidate_count"]) for row in audit_rows if row["all_mapped_units_present_in_gt"]]
    health_rows = [
        {
            "subset": "full natural queries (3-scene pilot)",
            "scenes": scene_count,
            "queries": total,
            "map_rate": mapped / total if total else 0.0,
            "usable_rate": usable / total if total else 0.0,
            "median_candidate_count": float(np.median(usable_candidates)) if usable_candidates else "",
            "status": "pilot_only",
        },
        {
            "subset": "object-groundable natural subset (3-scene pilot)",
            "scenes": scene_count,
            "queries": usable,
            "map_rate": usable / total if total else 0.0,
            "usable_rate": 1.0 if usable else 0.0,
            "median_candidate_count": float(np.median(usable_candidates)) if usable_candidates else "",
            "status": "pilot_only",
        },
    ]
    return audit_rows, health_rows


def _write_topdown_svg(
    path: Path,
    mesh_points: np.ndarray,
    partial_points: np.ndarray,
    title: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh = mesh_points[:: max(1, mesh_points.shape[0] // 6000), :2]
    partial = partial_points[:: max(1, partial_points.shape[0] // 4000), :2]
    combined = np.vstack((mesh, partial)) if partial.size else mesh
    low = combined.min(axis=0)
    high = combined.max(axis=0)
    span = np.maximum(high - low, 1e-6)

    def coords(points: np.ndarray) -> str:
        xy = (points - low) / span
        x = 40 + xy[:, 0] * 820
        y = 660 - xy[:, 1] * 600
        return " ".join(f"M{a:.1f},{b:.1f}h0.6" for a, b in zip(x, y))

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="900" height="700" viewBox="0 0 900 700">
<rect width="900" height="700" fill="white"/>
<text x="40" y="28" font-family="Arial" font-size="18">{title}</text>
<path d="{coords(mesh)}" stroke="#9ca3af" stroke-width="1"/>
<path d="{coords(partial)}" stroke="#dc2626" stroke-width="1.2"/>
<text x="40" y="688" font-family="Arial" font-size="13" fill="#4b5563">gray: aligned full mesh; red: final sampled trajectory points</text>
</svg>"""
    path.write_text(svg, encoding="utf-8")


def run_gate0_pilot(project_root: Path, config: dict, output_tag: str = "") -> dict:
    started = time.perf_counter()
    scenes = list(config["scenes"])
    voxel_size = float(config["voxel_size_m"])
    frame_stride = int(config["frame_stride"])
    pixel_stride = int(config["pixel_stride"])
    targets = [float(value) for value in config["absolute_coverage_targets"]]
    scan_root = project_root / config["scan_root"]
    table_dir = project_root / "outputs" / "tables"
    suffix = f"_{output_tag}" if output_tag else ""
    prefix = f"gate0{suffix}"
    figure_dir = project_root / "outputs" / "figures" / f"{prefix}_alignment"
    log_dir = project_root / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    scene_rows: list[dict] = []
    stage_rows: list[dict] = []
    visibility_rows: list[dict] = []
    scene_label_sets: dict[str, set[str]] = {}

    for scene_id in scenes:
        print(f"[Gate0] indexing {scene_id}", flush=True)
        scene_dir = scan_root / scene_id
        required = {
            "sens": scene_dir / f"{scene_id}.sens",
            "mesh": scene_dir / f"{scene_id}_vh_clean_2.ply",
            "segs": scene_dir / f"{scene_id}_vh_clean_2.0.010000.segs.json",
            "aggregation": scene_dir / f"{scene_id}.aggregation.json",
            "metadata": scene_dir / f"{scene_id}.txt",
        }
        missing = [str(path) for path in required.values() if not path.is_file() or path.stat().st_size == 0]
        if missing:
            raise FileNotFoundError(f"{scene_id} missing: {missing}")

        axis = read_axis_alignment(required["metadata"])
        mesh_raw = read_ply_vertices(required["mesh"])
        mesh_aligned = transform_points(mesh_raw, axis)
        full_codes = pack_voxels(voxel_indices(mesh_aligned, voxel_size))
        instances = load_instances(
            mesh_aligned, required["segs"], required["aggregation"], voxel_size
        )
        scene_label_sets[scene_id] = {
            ANNOTATION_CANONICAL.get(item["label"], item["label"]) for item in instances
        }
        reader = SensReader(required["sens"])

        sampled_indices = list(range(0, len(reader.frames), frame_stride))
        if sampled_indices[-1] != len(reader.frames) - 1:
            sampled_indices.append(len(reader.frames) - 1)
        frame_codes: list[np.ndarray] = []
        frame_point_samples: list[np.ndarray] = []
        valid_frames = 0
        for position, frame_index in enumerate(sampled_indices, start=1):
            points = reader.aligned_points(
                frame_index,
                axis,
                pixel_stride=pixel_stride,
                min_depth_m=float(config["min_depth_m"]),
                max_depth_m=float(config["max_depth_m"]),
            )
            if points.size:
                valid_frames += 1
                codes = pack_voxels(voxel_indices(points, voxel_size))
                frame_point_samples.append(points)
            else:
                codes = np.empty(0, dtype=np.uint64)
            frame_codes.append(codes)
            if position % 50 == 0 or position == len(sampled_indices):
                print(
                    f"[Gate0] {scene_id}: {position}/{len(sampled_indices)} sampled frames",
                    flush=True,
                )

        partial: set[int] = set()
        cumulative_overlap: list[int] = []
        for codes in frame_codes:
            partial.update(int(value) for value in codes)
            cumulative_overlap.append(_intersection_size(partial, full_codes))
        final_overlap = cumulative_overlap[-1]
        final_partial_count = len(partial)
        absolute_coverage = final_overlap / len(full_codes) if len(full_codes) else 0.0
        partial_precision = final_overlap / final_partial_count if final_partial_count else 0.0

        stage_positions: list[int] = []
        stage_reached: list[bool] = []
        for target in targets:
            threshold = target * len(full_codes)
            reached = final_overlap >= threshold
            index = next(
                (i for i, value in enumerate(cumulative_overlap) if value >= threshold),
                len(cumulative_overlap) - 1,
            )
            stage_positions.append(index)
            stage_reached.append(reached)

        partial = set()
        stage_lookup = defaultdict(list)
        for target, index, reached in zip(targets, stage_positions, stage_reached):
            stage_lookup[index].append((target, reached))
        for index, codes in enumerate(frame_codes):
            partial.update(int(value) for value in codes)
            if index not in stage_lookup:
                continue
            overlap = cumulative_overlap[index]
            for target, reached in stage_lookup[index]:
                stage_rows.append(
                    {
                        "scene_id": scene_id,
                        "target_absolute_coverage": target,
                        "target_reached": int(reached),
                        "sample_position": index,
                        "source_frame_index": sampled_indices[index],
                        "observed_voxels": len(partial),
                        "mesh_overlap_voxels": overlap,
                        "relative_to_final_overlap": overlap / final_overlap if final_overlap else 0.0,
                        "absolute_mesh_coverage": overlap / len(full_codes) if len(full_codes) else 0.0,
                    }
                )
                for instance in instances:
                    instance_codes = instance["voxel_codes"]
                    visible = _intersection_size(partial, instance_codes)
                    visibility_rows.append(
                        {
                            "scene_id": scene_id,
                            "target_absolute_coverage": target,
                            "target_reached": int(reached),
                            "instance_id": instance["instance_id"],
                            "label": instance["label"],
                            "instance_voxels": len(instance_codes),
                            "visible_voxels": visible,
                            "visibility_ratio": visible / len(instance_codes) if len(instance_codes) else 0.0,
                        }
                    )

        final_points = np.vstack(frame_point_samples) if frame_point_samples else np.empty((0, 3))
        _write_topdown_svg(
            figure_dir / f"{scene_id}_alignment.svg",
            mesh_aligned,
            final_points,
            f"{scene_id} Gate-0 coordinate overlay",
        )
        mesh_min, mesh_max = mesh_aligned.min(axis=0), mesh_aligned.max(axis=0)
        partial_min = final_points.min(axis=0) if final_points.size else np.full(3, np.nan)
        partial_max = final_points.max(axis=0) if final_points.size else np.full(3, np.nan)
        scene_rows.append(
            {
                "scene_id": scene_id,
                "frames_total": len(reader.frames),
                "sampled_frames": len(sampled_indices),
                "valid_sampled_frames": valid_frames,
                "mesh_vertices": mesh_aligned.shape[0],
                "full_mesh_voxels": len(full_codes),
                "final_partial_voxels": final_partial_count,
                "overlap_voxels": final_overlap,
                "absolute_mesh_coverage": absolute_coverage,
                "partial_voxel_precision": partial_precision,
                "mesh_bbox_min": " ".join(f"{value:.3f}" for value in mesh_min),
                "mesh_bbox_max": " ".join(f"{value:.3f}" for value in mesh_max),
                "partial_bbox_min": " ".join(f"{value:.3f}" for value in partial_min),
                "partial_bbox_max": " ".join(f"{value:.3f}" for value in partial_max),
                "instances": len(instances),
                "status": "pilot_complete",
            }
        )

    audit_rows, health_rows = _query_audit(
        project_root / config["descriptions"], scenes, scene_label_sets
    )
    _write_csv(table_dir / f"{prefix}_scene_metrics.csv", scene_rows)
    _write_csv(table_dir / f"{prefix}_stage_metrics.csv", stage_rows)
    _write_csv(table_dir / f"{prefix}_instance_visibility.csv", visibility_rows)
    _write_csv(table_dir / f"{prefix}_query_audit.csv", audit_rows)
    _write_csv(table_dir / f"{prefix}_data_health.csv", health_rows)

    elapsed = time.perf_counter() - started
    summary = {
        "scope": "three-scene deterministic Gate-0 engineering pilot",
        "scenes": scenes,
        "config": config,
        "elapsed_seconds": elapsed,
        "peak_working_set_mb": _peak_working_set_mb(),
        "scene_metrics": scene_rows,
        "data_health": health_rows,
        "interpretation_limits": [
            "Three scenes cannot establish the planned 200-query audit or validation-level statistics.",
            "Absolute 20/40/60/80 percent mesh-coverage stages are reachable; exact 100 percent mesh coverage is not reached in this pilot and is reported as such.",
            "No B_full checkpoint exists; Unit Probes A/B/C and Experiments 1-4 are not scientifically executable yet.",
        ],
    }
    (log_dir / f"{prefix}_pilot_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary

