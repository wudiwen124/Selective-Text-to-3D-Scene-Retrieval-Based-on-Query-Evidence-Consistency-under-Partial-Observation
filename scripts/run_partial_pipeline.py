"""跑 trajectory-derived partial scene 流水线（150-scene gallery）。

用法（工程根目录）：
    # 先在三场景上验证与 pilot 一致
    python scripts/run_partial_pipeline.py --scenes scene0000_00 scene0001_00 scene0002_00 --tag check3

    # 全量
    python scripts/run_partial_pipeline.py --tag main

    # voxel 灵敏度
    python scripts/run_partial_pipeline.py --tag voxel003 --voxel-size 0.03

    # 小批量试跑（前 5 个场景）
    python scripts/run_partial_pipeline.py --tag smoke --limit 5

已完成场景会按 outputs/partial/<tag>/<scene>.json 跳过，可随时中断重跑。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.partial_scene import run_pipeline  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass


def read_scene_file(path: Path) -> list[str]:
    scenes: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        scenes.append(line.split()[0])
    return scenes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "partial_pipeline.yaml"
    )
    parser.add_argument("--tag", default="main", help="输出子目录与表名后缀")
    parser.add_argument("--voxel-size", type=float, default=None)
    parser.add_argument("--scenes", nargs="+", help="只跑这些场景")
    parser.add_argument("--limit", type=int, help="只跑名单里的前 N 个场景")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.voxel_size is not None:
        config["voxel_size_m"] = args.voxel_size
    if args.no_resume:
        config["resume"] = False

    if args.scenes:
        scenes = args.scenes
    else:
        scenes = read_scene_file(ROOT / config["scenes_file"])
    if args.limit:
        scenes = scenes[: args.limit]

    print(
        f"partial pipeline：tag={args.tag}，{len(scenes)} 个场景，"
        f"voxel={config['voxel_size_m']} m，frame_stride={config['frame_stride']}，"
        f"pixel_stride={config['pixel_stride']}"
    )
    summary = run_pipeline(ROOT, config, tag=args.tag, scenes=scenes)
    peak = summary.get("peak_working_set_mb")
    peak_text = f"{peak:.0f} MB" if isinstance(peak, (int, float)) else "未知"
    print(
        f"\n完成 {summary['scenes_complete']}/{summary['scenes_requested']} 个场景，"
        f"耗时 {summary['elapsed_seconds'] / 60:.1f} 分钟，峰值内存 {peak_text}"
    )
    if summary["scenes_failed"]:
        print(f"失败 {summary['scenes_failed']} 个：")
        for scene, status in list(summary["failures"].items())[:20]:
            print(f"  {scene}: {status}")
    print(f"汇总表：outputs/tables/partial_scene_metrics_{args.tag}.csv 等")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
