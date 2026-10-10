"""导出**固定因果间隔**的 partial 检查点（TARC 预检验 + 连续可见性曲线共用）。

为什么不用现成的 5 个 stage 当时钟
----------------------------------
现有 stage（20/40/60/80%/轨迹末端）是**按完整 mesh 覆盖率离线切**的，属于 oracle
时间点，不能当作在线决策时钟（见 `docs/TARC替代方案.md` §5）。这里改用
**累计可用采样帧数**（valid pose 且非空）驱动：每 Δ=10 个可用采样帧导出一个检查点，
每个检查点包含 2048 点云（xyz+rgb，与 `partial_clouds` 同归一化口径）+ 在线可算的
元数据（可用帧数、源帧号、观测体素数、相机位置跨度）。

产出：`<out>/<scene>.npz`，字段 `ckpt000_xyz/rgb`…、`meta_usable_frames`、
`meta_source_frame_index`、`meta_n_observed_voxels`、`meta_absolute_coverage`（仅供离线
分析）、`meta_pose_span_m`、`center`、`scale`。

用法（本地，需要 .sens）：
    python scripts/export_causal_checkpoints.py --workers 3
    python scripts/export_causal_checkpoints.py --scenes-file configs/tarc_subset60.txt --workers 3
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


def worker(args):
    scene, scan_root, config = args
    out = Path(config["checkpoint_dir"]) / f"{scene}.npz"
    if out.exists() and config.get("resume"):
        return scene, "skipped"
    try:
        result = process_scene(scene, Path(scan_root) / scene, config)
        n = (result.get("checkpoints") or {}).get("n", 0)
        return scene, f"{result.get('status')} n_ckpt={n}"
    except Exception as exc:                       # noqa: BLE001
        return scene, f"error {type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "partial_pipeline.yaml"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "causal_ckpts"))
    ap.add_argument("--gallery", default=str(ROOT / "configs" / "prototype_scenes.txt"))
    ap.add_argument("--scenes-file", default=None)
    ap.add_argument("--interval", type=int, default=10, help="Δ：每多少个可用采样帧导一个检查点")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    scan_root = (ROOT / config["scan_root"]).resolve()
    scenes = read_scenes(Path(args.scenes_file or args.gallery))
    config = dict(config)
    config["checkpoint_dir"] = str(Path(args.out).resolve())
    config["checkpoint_interval_usable_frames"] = args.interval

    print(f"导出 {len(scenes)} 个场景的因果检查点（Δ={args.interval} 可用帧）→ {config['checkpoint_dir']}")
    started = time.perf_counter()
    tasks = [(s, scan_root, config) for s in scenes]
    with mp.Pool(args.workers) as pool:
        for i, (scene, status) in enumerate(pool.imap_unordered(worker, tasks), 1):
            if i % 10 == 0 or i == len(tasks) or not status.startswith(("ok", "skipped")):
                print(f"  [{i}/{len(tasks)}] {scene}: {status}", flush=True)
    print(f"完成，用时 {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
