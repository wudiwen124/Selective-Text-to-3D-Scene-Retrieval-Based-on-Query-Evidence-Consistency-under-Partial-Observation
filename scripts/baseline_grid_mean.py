"""基线：**grid 特征均值池化 + 教师文本塔**（完全不训练）。

用途：给"3D 侧"一个最便宜的参照——把 SceneDepict 发布的 200×1024 patch 特征
直接平均成 1024 维场景向量，与 RoMa 文本塔的描述嵌入做余弦检索。
它回答了"我们的学生编码器有没有超过'把现成特征取个平均'这条线"。

用法（实例上）：
    python baseline_grid_mean.py --run-root /root/roma_run \
      --teacher-ckpt /root/distill/roma_sub444_clean_model_best.pth \
      --gallery configs/prototype_scenes.txt --out /root/distill/baseline_grid_mean.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

CAPTIONS_PER_SCENE = 10


def read_list(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split()[0])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--pool", default="mean", choices=["mean", "max"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_root = Path(args.run_root).resolve()
    data_root = Path(args.data_root).resolve() if args.data_root else run_root / "data"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_distill_point_encoder import text_embeddings

    gallery = read_list(Path(args.gallery))
    n = len(gallery)
    caps_by_scene: dict[str, list[str]] = {}
    row_of: dict[str, tuple[str, int]] = {}
    for split in ("train", "val"):
        data = json.loads((data_root / f"3D_Text_Retrv_{split}_final_sorted.json")
                          .read_text(encoding="utf-8"))
        for i in range(0, len(data), CAPTIONS_PER_SCENE):
            caps_by_scene[data[i]["scene_id"]] = [
                d["description"] for d in data[i:i + CAPTIONS_PER_SCENE]]
            row_of[data[i]["scene_id"]] = (split, i // CAPTIONS_PER_SCENE)
    caps = [c for s in gallery for c in caps_by_scene[s]]
    text = text_embeddings(run_root, Path(args.teacher_ckpt), caps, device)
    text = text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)

    Z = np.zeros((n, 1024), np.float32)
    for gi, scene in enumerate(gallery):
        split, row = row_of[scene]
        grid = np.load(data_root / f"3D_Text_Retrv_grid_{split}.npy", mmap_mode="r")
        tokens = np.asarray(grid[row], dtype=np.float32)          # (200, 1024)
        Z[gi] = tokens.mean(0) if args.pool == "mean" else tokens.max(0)
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)

    sims = Z @ text.T
    ranks = np.array([np.where(np.argsort(-sims[:, j], kind="stable") == j // CAPTIONS_PER_SCENE)[0][0]
                      for j in range(sims.shape[1])])
    res = {"method": f"grid_{args.pool}+teacher_text (no training)", "n_scenes": n,
           "n_query": len(ranks), "R@1": 100 * float((ranks < 1).mean()),
           "R@5": 100 * float((ranks < 5).mean()), "R@10": 100 * float((ranks < 10).mean()),
           "median_rank": float(np.median(ranks) + 1)}
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
