"""用室内场景预训练的骨干编码 705 个场景，缓存成检索用的场景特征。

背景：OpenShape 的 PointBERT 在 Objaverse **物体级**数据上预训练，用在**室内场景级**
点云上是强 OOD（实测 val R@1 只有 0.099，还低于一个便宜参照）。本脚本换成
**在室内场景数据上预训练**的骨干——S3DIS / ScanNet 语义分割模型，或 CONCERTO
这类自监督场景编码器。

候选（`torch_pointcloud.list_models()` 里的名称）：
  pointnext-base.s3dis-area5.openpoints     PointNeXt，S3DIS，mIoU 67.5
  point-transformer.scannet20               Point Transformer，ScanNet20
  dgcnn.scannet20.an-tao                    DGCNN，ScanNet20
  octformer-base.scannet20.octree-nn        OctFormer（需 spconv）
  concerto-large-lp.scannet20.pointcept     CONCERTO 自监督 + ScanNet20（需 spconv）

用法（GPU 机器）：
    python scripts/cache_indoor_backbone_features.py \
        --model-name pointnext-base.s3dis-area5.openpoints \
        --out data/interim/scene_feat_pointnext_s3dis.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CLOUD_CACHE = ROOT / "data" / "interim" / "cloud_cache.npz"
CAPTION_FEATURES = ROOT / "data" / "interim" / "caption_features.npz"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--task", default="segmentation")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", type=int, default=0, help="用第几个点云变体")
    parser.add_argument("--points", type=int, default=0,
                        help=">0 时把点云重采样到该点数（点太少会让最粗层只剩几个点）")
    parser.add_argument("--batch-scenes", type=int, default=8)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import torch_pointcloud as tp
    from torch_pointcloud.utils.data import collate

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, info = tp.create_model(
        args.model_name, task=args.task, pretrained=True, return_info=True
    )
    model = model.to(device).eval()
    print(
        f"模型 {args.model_name}：{sum(p.numel() for p in model.parameters())/1e6:.2f}M 参数，"
        f"设备 {device}"
    )

    clouds = np.load(CLOUD_CACHE, allow_pickle=True)
    captions = np.load(CAPTION_FEATURES, allow_pickle=True)
    result: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(20260927)

    for split in ("train", "val"):
        scenes = [str(s) for s in captions[f"{split}_scene_ids"]]
        lookup = {str(s): i for i, s in enumerate(clouds[f"{split}_scenes"])}
        feats = []
        started = time.perf_counter()
        for start in range(0, len(scenes), args.batch_scenes):
            block = scenes[start : start + args.batch_scenes]
            samples = []
            for scene in block:
                index = lookup[scene]
                xyz = clouds[f"{split}_xyz"][index, args.variant]
                rgb = clouds[f"{split}_rgb"][index, args.variant]
                if args.points and len(xyz) != args.points:
                    pick = rng.choice(len(xyz), args.points, replace=len(xyz) < args.points)
                    xyz, rgb = xyz[pick], rgb[pick]
                samples.append(
                    {
                        "pos": torch.tensor(xyz, dtype=torch.float32),
                        "color": torch.tensor(rgb, dtype=torch.float32) * 255.0,
                        "norm_pos": torch.tensor(xyz, dtype=torch.float32),
                        "segment": torch.zeros(len(xyz), dtype=torch.long),
                        "instance": torch.zeros(len(xyz), dtype=torch.long),
                    }
                )
            data = collate([info["transform"](s) for s in samples])
            with torch.no_grad():
                out = model.forward_features(
                    data["x"].to(device), data["pos"].to(device), data["batch"].to(device)
                )
            # forward_features 返回最粗层的 (点, 特征)：对多尺度输出做均值池化
            tokens = out[0] if isinstance(out, (tuple, list)) else out
            batch_index = out[2] if isinstance(out, (tuple, list)) and len(out) > 2 else None
            tokens = tokens.reshape(tokens.shape[0], -1)
            if batch_index is not None:
                pooled = torch.stack(
                    [tokens[batch_index == i].mean(dim=0) for i in range(len(block))]
                )
            else:
                pooled = tokens.mean(dim=0, keepdim=True).repeat(len(block), 1)
            feats.append(pooled.cpu().numpy())
            if (start // args.batch_scenes) % 10 == 0:
                print(f"  {split} {start + len(block)}/{len(scenes)}", flush=True)
        features = np.concatenate(feats, axis=0).astype(np.float32)
        result[f"{split}_scenes"] = np.array(scenes)
        result[f"{split}_features"] = features
        print(
            f"{split}: {features.shape}，耗时 {time.perf_counter() - started:.1f}s",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **result)
    print(f"已写入 {args.out}（{args.out.stat().st_size / 1e6:.1f} MB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
