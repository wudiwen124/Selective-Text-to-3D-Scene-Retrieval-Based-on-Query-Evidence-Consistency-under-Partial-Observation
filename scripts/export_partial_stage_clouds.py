"""把 150-scene gallery 各 stage 的观测导出成点云，供点云编码器做 partial 评测。

背景：`outputs/partial/` 里只有统计量，没有点云；而"蒸馏出来的点云编码器能不能用"
必须拿**真实的**部分观测来测（不是随机裁剪代理）。实测该流水线中位 3.6 s/场景，
所以重跑一遍并顺手导出点云是划算的。

stage 定义沿用冻结口径（`configs/stage_definition_freeze.md`）：5 cm 体素、
absolute coverage 20/40/60/80% + 轨迹末端（final）。每个 stage 导出
`<scene>.npz`，字段 `stage20_xyz/rgb` ... `final_xyz/rgb`，坐标与颜色口径与
`data/interim/cloud_cache.npz` 一致（都用完整 mesh 的中心/尺度做单位球归一化）。

用法：
    python scripts/export_partial_stage_clouds.py --workers 8
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.partial_scene import process_scene  # noqa: E402


def read_scenes(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split()[0])
    return out


def worker(args) -> tuple[str, str]:
    scene, scan_root, config = args
    out_dir = Path(config["stage_cloud_dir"])
    if (out_dir / f"{scene}.npz").exists() and config.get("resume"):
        return scene, "skipped"
    try:
        result = process_scene(scene, Path(scan_root) / scene, config)
    except Exception as exc:                       # noqa: BLE001 - 逐场景容错
        return scene, f"error: {type(exc).__name__}: {exc}"
    return scene, str(result.get("status"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "partial_pipeline.yaml"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "processed" / "partial_clouds"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    scan_root = (ROOT / config["scan_root"]).resolve()
    scenes = read_scenes(ROOT / config["scenes_file"])
    if args.limit:
        scenes = scenes[: args.limit]
    config = dict(config)
    config["stage_cloud_dir"] = str(Path(args.out_dir).resolve())

    print(f"导出 {len(scenes)} 个 gallery 场景的 stage 点云 -> {config['stage_cloud_dir']}")
    started = time.perf_counter()
    tasks = [(s, scan_root, config) for s in scenes]
    with mp.Pool(args.workers) as pool:
        for i, (scene, status) in enumerate(pool.imap_unordered(worker, tasks), start=1):
            if i % 10 == 0 or i == len(tasks) or not status.startswith(("complete", "skipped")):
                print(f"  [{i}/{len(tasks)}] {scene}: {status}", flush=True)
    print(f"完成，用时 {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
