"""用训练好的 B_full 编码 gallery 场景，缓存点云特征供 Probe 使用。

为什么需要：`probe_with_reference.py` 原本读 SceneDepict 发布的 grid 特征
（RoMa 自己的点云侧特征），测的是"文本塔对一张固定场景表征有没有物体语义"。
要验证 **QES 方法线赖以成立的那套 unit 证据**，必须换成 **B_full 自己的点云特征**，
否则测的不是我们要用的东西。

用法（GPU 机器上，几秒钟）：
    python scripts/cache_b_full_scene_features.py \
        --checkpoint data/processed/b_full_bfull_frozen_e500.pt \
        --out data/interim/b_full_scene_features.npz
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.b_zero import build_point_backbone  # noqa: E402
from t3sr.dual_encoder import OpenShapePointTower, TextProjection  # noqa: E402

SCENE_LIST = ROOT / "configs" / "prototype_scenes.txt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clouds-file", type=Path,
                        default=ROOT / "data" / "interim" / "cloud_cache.npz")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "data" / "interim" / "b_full_scene_features.npz")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备：{device}")

    gallery = [
        line.split()[0]
        for line in SCENE_LIST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    split_of = {
        line.split()[0]: line.split()[1]
        for line in SCENE_LIST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    print(f"gallery {len(gallery)} 个场景")

    payload = np.load(args.clouds_file, allow_pickle=True)
    clouds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split in ("train", "val"):
        scenes = [str(s) for s in payload[f"{split}_scenes"]]
        xyz_all = payload[f"{split}_xyz"]
        rgb_all = payload[f"{split}_rgb"]
        for index, scene in enumerate(scenes):
            if scene in split_of and split_of[scene] == split:
                # (V, N, 3) -> 用第 0 个变体做缓存（推理时不需要增广）
                clouds[scene] = (xyz_all[index, 0], rgb_all[index, 0])
    missing = [s for s in gallery if s not in clouds]
    if missing:
        raise KeyError(f"{len(missing)} 个 gallery 场景不在云缓存里：{missing[:5]}")

    # 从 checkpoint 重建模型
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    scene_state = checkpoint["scene_tower"]
    backbone = build_point_backbone(in_dim=6)
    out_dim = scene_state["proj.weight"].shape[0]
    tower = OpenShapePointTower(backbone, out_dim=out_dim, freeze_backbone=False)
    tower.load_state_dict(scene_state)
    tower.to(device).eval()
    print(f"点云塔：out_dim={out_dim}，可训练参数 "
          f"{sum(p.numel() for p in tower.parameters()) / 1e6:.2f}M")

    started = time.perf_counter()
    features = np.zeros((len(gallery), out_dim), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(gallery), args.batch_size):
            block = gallery[start : start + args.batch_size]
            xyz = torch.tensor(
                np.stack([clouds[s][0] for s in block]), dtype=torch.float32, device=device
            )
            rgb = torch.tensor(
                np.stack([clouds[s][1] for s in block]), dtype=torch.float32, device=device
            )
            features[start : start + len(block)] = tower(xyz, rgb).cpu().numpy()
            if (start // args.batch_size) % 4 == 0:
                print(f"  {start + len(block)}/{len(gallery)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, scene_ids=np.array(gallery), features=features)
    print(
        f"\n已写入 {args.out}（{args.out.stat().st_size / 1e6:.1f} MB）\n"
        f"features {features.shape}，耗时 {time.perf_counter() - started:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
