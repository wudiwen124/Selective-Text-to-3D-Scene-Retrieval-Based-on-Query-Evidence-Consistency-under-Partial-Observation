"""Run the deterministic three-scene Gate-0 engineering pilot."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.gate0 import run_gate0_pilot  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "gate0_pilot.yaml"
    )
    parser.add_argument("--tag", default="", help="suffix for sensitivity-run outputs")
    parser.add_argument("--voxel-size", type=float, default=None)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.voxel_size is not None:
        config["voxel_size_m"] = args.voxel_size
    summary = run_gate0_pilot(ROOT, config, output_tag=args.tag)
    print(f"Gate-0 pilot finished in {summary['elapsed_seconds']:.1f} seconds")
    suffix = f"_{args.tag}" if args.tag else ""
    print(f"Tables: outputs/tables/gate0{suffix}_*.csv")
    print(f"Summary: outputs/logs/gate0{suffix}_pilot_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

