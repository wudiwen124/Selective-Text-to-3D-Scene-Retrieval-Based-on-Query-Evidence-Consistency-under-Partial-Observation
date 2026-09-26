"""按可复现规则挑选 benchmark gallery 的场景名单。

规则（确定性，可重跑），按优先级：

  1. 候选池 = SceneDepict 对应 split 的场景（train 564 / val 141），保证文本 query
     与场景严格对应，且不越过 ScanNet 官方 split 边界；
  2. 剔除非持久保留场景后，要求 ``.sens`` 体积落在 [--min-mb, --max-mb]：
     太小轨迹帧数不足，构造不出 20/40/60/80/100% 五个 stage；太大下载与解析都慢；
  3. 要求标注丰富度（distinct instance category 数）>= --min-categories：
     2026-09-25 的 200-query audit 发现 20 场景名单里有 5 个场景只有 5–9 个类别、
     最少的一个只有 8 个实例，无法支撑 visibility 与 gallery 判别性分析。
     全量 705 场景的类别数中位数是 14，取 12 作为下限；
  4. 已下载且通过 2、3 两道门槛的场景优先保留（保持与 3-scene pilot 的连续性，
     并避免重复下载已消耗的带宽）；
  5. 其余名额在剩余候选里按 scene_id 升序等间隔取，而不是取最小的 N 个，
     避免把所有小场景集中在一起导致轨迹长度分布偏斜。

用法：
    python scripts/select_prototype_scenes.py --train-count 120 --val-count 30
    python scripts/select_prototype_scenes.py --train-count 14 --val-count 6 --no-seed-existing
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


DESCRIPTIONS = {
    "train": "3D_Text_Retrv_train_final_sorted.json",
    "val": "3D_Text_Retrv_val_final_sorted.json",
}


def scene_ids(split: str) -> list[str]:
    path = ROOT / "data" / "scenedepict" / DESCRIPTIONS[split]
    records = json.loads(path.read_text(encoding="utf-8"))
    return sorted({r["scene_id"] for r in records})


def load_sizes(path: Path) -> dict[str, int]:
    sizes: dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["status"] in {"would_download", "exists", "downloaded", "skipped"}:
                sizes[row["scene_id"]] = int(row["bytes"])
    return sizes


def load_richness(scan_root: Path, scenes: list[str]) -> dict[str, int]:
    """distinct instance category 数；没有标注文件的场景记 0。"""
    richness: dict[str, int] = {}
    for scene in scenes:
        path = scan_root / scene / f"{scene}.aggregation.json"
        if not path.exists():
            richness[scene] = 0
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        richness[scene] = len({g["label"] for g in payload["segGroups"]})
    return richness


def downloaded_scenes(scan_root: Path) -> set[str]:
    """已经有 .sens 的场景（即几何层已落地）。"""
    return {p.name for p in scan_root.iterdir() if (p / f"{p.name}.sens").exists()}


def evenly_spaced(candidates: list[str], count: int) -> list[str]:
    if count <= 0:
        return []
    if count >= len(candidates):
        return candidates
    if count == 1:
        return [candidates[len(candidates) // 2]]
    step = (len(candidates) - 1) / (count - 1)
    return sorted({candidates[round(i * step)] for i in range(count)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sizes",
        type=Path,
        default=ROOT / "outputs" / "tables" / "scannet_sens_size_probe.csv",
    )
    parser.add_argument(
        "--scan-root", type=Path, default=ROOT / "data" / "scannet" / "raw" / "scans"
    )
    parser.add_argument("--train-count", type=int, default=120)
    parser.add_argument("--val-count", type=int, default=30)
    parser.add_argument("--min-mb", type=float, default=300.0)
    parser.add_argument("--max-mb", type=float, default=1200.0)
    parser.add_argument("--min-categories", type=int, default=12)
    parser.add_argument(
        "--keep", nargs="*", default=["scene0000_00", "scene0001_00", "scene0002_00"]
    )
    parser.add_argument(
        "--no-seed-existing",
        action="store_true",
        help="不保留已下载场景，完全重选（用于敏感性检查）",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "configs" / "prototype_scenes.txt")
    args = parser.parse_args()

    sizes = load_sizes(args.sizes)
    split_pool = {split: scene_ids(split) for split in ("train", "val")}
    richness = load_richness(args.scan_root, split_pool["train"] + split_pool["val"])
    local = set() if args.no_seed_existing else downloaded_scenes(args.scan_root)
    keep = [s for s in args.keep if s in sizes]

    lo, hi = args.min_mb * 1e6, args.max_mb * 1e6

    def passes(scene: str) -> bool:
        return (
            scene in sizes
            and lo <= sizes[scene] <= hi
            and richness.get(scene, 0) >= args.min_categories
        )

    chosen = list(keep)
    for split, target in (("train", args.train_count), ("val", args.val_count)):
        pool = split_pool[split]
        eligible = [s for s in pool if passes(s)]
        have = [s for s in chosen if s in pool]
        seeded = [s for s in eligible if s in local and s not in chosen]
        need_after_seed = target - len(have) - len(seeded)
        remaining = [s for s in eligible if s not in chosen and s not in seeded]
        picked = evenly_spaced(remaining, need_after_seed)
        added = have + seeded + picked
        print(
            f"{split}: 候选池 {len(pool)}，过体积+丰富度门槛 {len(eligible)}，"
            f"保留已有 {len(have)}，沿用已下载 {len(seeded)}，新选 {len(picked)}"
            f" -> {len(added)}/{target}"
        )
        if len(added) < target:
            print(f"  警告：{split} 只凑到 {len(added)}/{target}，需放宽门槛")
        chosen.extend(seeded + picked)

    chosen = sorted(set(chosen))
    already = sorted(set(chosen) & local)
    fresh = [s for s in chosen if s not in local]
    total_bytes = sum(sizes.get(s, 0) for s in chosen)
    fresh_bytes = sum(sizes.get(s, 0) for s in fresh)
    split_of = {s: split for split, pool in split_pool.items() for s in pool}
    n_train = sum(1 for s in chosen if split_of.get(s) == "train")
    n_val = sum(1 for s in chosen if split_of.get(s) == "val")
    values = sorted(sizes.get(s, 0) / 1e6 for s in chosen)

    print(f"\n共 {len(chosen)} 个场景（train {n_train} / val {n_val}）")
    print(f"  .sens 合计 {total_bytes / 1e9:.2f} GB，其中需新下 {fresh_bytes / 1e9:.2f} GB"
          f"（{len(fresh)} 个场景），已在本地 {len(already)} 个")
    print(f"  .sens 体积 min {values[0]:.0f} / median {statistics.median(values):.0f} / max {values[-1]:.0f} MB")
    cats = sorted(richness.get(s, 0) for s in chosen)
    print(f"  标注类别数 min {cats[0]} / median {statistics.median(cats):.0f} / max {cats[-1]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# benchmark gallery 名单（由 scripts/select_prototype_scenes.py 生成，请勿手改）",
        f"# 规则：SceneDepict 候选池 + .sens {args.min_mb:.0f}-{args.max_mb:.0f} MB"
        f" + 标注类别数 >= {args.min_categories} + 按 id 等间隔；已下载且达标者优先保留",
        "# scene_id\tsplit\t.sens_MB\tcategories\tlocal",
    ]
    for scene in chosen:
        lines.append(
            f"{scene}\t{split_of.get(scene, '?')}\t{sizes.get(scene, 0) / 1e6:.0f}\t"
            f"{richness.get(scene, 0)}\t{'yes' if scene in local else 'no'}"
        )
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    fresh_list = ROOT / "configs" / "prototype_scenes_fresh.txt"
    fresh_body = "\n".join(fresh)
    fresh_list.write_text(
        "# 尚未下载的场景，供 download_scannet_files.py --scenes-file 使用\n"
        + (fresh_body + "\n" if fresh_body else ""),
        encoding="utf-8",
    )
    print(f"名单已写入 {args.out}")
    print(f"待下载子集已写入 {fresh_list}（{len(fresh)} 个场景）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
