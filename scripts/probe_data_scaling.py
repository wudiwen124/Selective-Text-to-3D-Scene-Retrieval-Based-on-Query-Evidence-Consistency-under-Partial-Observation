"""诊断：点云→教师嵌入的映射，随**训练场景数**如何变化（固定教师，只看哪些场景参与拟合）。

回答的问题：从零走的点云编码器/线性 probe 只拿到教师的一小部分，瓶颈是
① 思路不对，还是 ② 场景太少？做法：教师固定（444 训练出来的 RoMa），
只改变用于拟合映射的场景数 N，评测集固定为**111 个非 gallery val 场景**（永远未见）。

如果 val cos 随 N 明显上升 → 瓶颈是数据量（那么"用 A 方案砍到 444"对这条路径代价很大，
或者需要换成预训练骨干/更多增广）；如果早早平台 → 瓶颈在方法或输入信息本身。

用法：
    python probe_data_scaling.py --clouds ... --teacher-root ... --teacher-data ... \
      --repo-src /root/t3sr/src --train-scenes /root/t3sr/configs/train_subset_444.txt \
      --gallery /root/t3sr/configs/prototype_scenes.txt --out /root/distill/probe_scaling.json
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
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--teacher-root", required=True)
    ap.add_argument("--teacher-data", required=True)
    ap.add_argument("--teacher-ckpt", default=None)
    ap.add_argument("--repo-src", required=True)
    ap.add_argument("--train-scenes", required=True)
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_distill_point_encoder import teacher_embeddings

    sys.path.insert(0, str(Path(args.repo_src)))
    from t3sr.b_zero import load_point_backbone

    teacher_root = Path(args.teacher_root)
    ckpt = Path(args.teacher_ckpt) if args.teacher_ckpt else \
        next((teacher_root / "runs").glob("*/checkpoint_44.pth"))
    backbone, _ = load_point_backbone(in_dim=6)
    backbone = backbone.to(device).eval()

    z = np.load(args.clouds, allow_pickle=True)
    clouds = {sp: {"xyz": z[f"{sp}_xyz"], "rgb": z[f"{sp}_rgb"],
                   "scenes": [str(s) for s in z[f"{sp}_scenes"]]} for sp in ("train", "val")}
    row_of = {s: (sp, i) for sp in ("train", "val") for i, s in enumerate(clouds[sp]["scenes"])}
    train_scenes = read_list(Path(args.train_scenes))
    gallery = set(read_list(Path(args.gallery)))

    @torch.no_grad()
    def encode(scenes: list[str], variant: int = 0, batch: int = 24) -> np.ndarray:
        out = []
        for s in range(0, len(scenes), batch):
            chunk = scenes[s:s + batch]
            x = torch.as_tensor(np.stack([clouds[row_of[c][0]]["xyz"][row_of[c][1], variant]
                                          for c in chunk]), device=device)
            c = torch.as_tensor(np.stack([clouds[row_of[c][0]]["rgb"][row_of[c][1], variant]
                                          for c in chunk]), device=device)
            out.append(backbone(x.transpose(-1, -2).contiguous(),
                                torch.cat([x, c], -1).transpose(-1, -2).contiguous()).cpu().numpy())
        return np.concatenate(out, 0)

    print("抽特征 ...", flush=True)
    F_tr = encode(train_scenes)
    val_scenes = [s for s in clouds["val"]["scenes"] if s not in gallery]
    F_va = encode(val_scenes)
    teacher = teacher_embeddings(teacher_root, Path(args.teacher_data), ckpt, device) \
        if not (Path(args.out).with_name("teacher_scene_embeddings.npz").exists() if args.out else False) \
        else {str(k): np.load(Path(args.out).with_name("teacher_scene_embeddings.npz"), allow_pickle=True)[k]
              for k in np.load(Path(args.out).with_name("teacher_scene_embeddings.npz"), allow_pickle=True).files}
    Y_tr = np.stack([teacher[s] for s in train_scenes])
    Y_va = np.stack([teacher[s] for s in val_scenes])
    # 归一化目标，便于比较 cosine
    Y_tr = Y_tr / np.maximum(np.linalg.norm(Y_tr, axis=1, keepdims=True), 1e-12)
    Y_va = Y_va / np.maximum(np.linalg.norm(Y_va, axis=1, keepdims=True), 1e-12)

    rng = np.random.default_rng(0)
    order = rng.permutation(len(train_scenes))
    print(f"{'N 训练场景':>10s} {'val cos（111 未见场景）':>24s}")
    rows = []
    for n in (111, 222, 333, 444):
        idx = order[:n]
        X, Y = F_tr[idx], Y_tr[idx]
        best = (-1, None, None)
        for alpha in (1e-3, 1e-2, 0.1, 1.0, 10.0):
            W = np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ Y)
            pred = F_va @ W
            pred = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12)
            cos = float(np.mean(np.sum(pred * Y_va, axis=1)))
            if cos > best[0]:
                best = (cos, alpha, W)
        # 训练集自身 cos（看过拟合程度）
        pred_tr = F_tr[idx] @ best[2]
        pred_tr = pred_tr / np.maximum(np.linalg.norm(pred_tr, axis=1, keepdims=True), 1e-12)
        cos_tr = float(np.mean(np.sum(pred_tr * Y_tr[idx], axis=1)))
        print(f"{n:10d} {best[0]:24.3f}   (训练集自身 cos {cos_tr:.3f}, alpha={best[1]})")
        rows.append({"n": n, "val_cos": best[0], "train_cos": cos_tr, "alpha": best[1]})
    if args.out:
        Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
