"""闭式 probe：现成点云骨干特征 → 教师（RoMa 场景嵌入）有多好拟合？以及检索能到多少？

为什么要这一步（判定用，几秒钟出结果）
--------------------------------------
从零训的 0.88M DGCNN 学生只拿到教师 R@1 的 1/3（8.0 vs 23.1），原因有两种可能：
1. **蒸馏/目标的思路不行**；2. **学生太弱/444 场景太少**。
用**冻结的预训练骨干**（OpenShape PointBERT）+ **闭式岭回归**当最简单学生，
如果它明显好于从零训练的学生，就说明瓶颈在"编码器与数据量"，而不是思路。

同时输出各种输入条件（完整 / 真实 partial 各 stage）的检索指标 —— 这已经是
**真实部分观测**的第一手数据（partial 点云由 `export_partial_stage_clouds.py` 导出）。

用法：
    python probe_openshape_to_teacher.py \
      --clouds /root/autodl-tmp/t3sr/interim/cloud_cache.npz \
      --partial-dir /root/partial_clouds \
      --teacher-root /root/roma_sub/sub444_clean --teacher-data /root/roma_run/data \
      --repo-src /root/t3sr/src --train-scenes /root/t3sr/configs/train_subset_444.txt \
      --gallery /root/t3sr/configs/prototype_scenes.txt --out /root/distill/probe_openshape.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CAPTIONS_PER_SCENE = 10


def read_list(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split()[0])
    return out


def rank_metrics(sims: np.ndarray) -> dict:
    n = sims.shape[0]
    ranks = np.zeros(sims.shape[1])
    for j in range(sims.shape[1]):
        order = np.argsort(-sims[:, j], kind="stable")
        ranks[j] = np.where(order == j // CAPTIONS_PER_SCENE)[0][0]
    return {"R@1": 100 * float((ranks < 1).mean()), "R@5": 100 * float((ranks < 5).mean()),
            "R@10": 100 * float((ranks < 10).mean()), "median_rank": float(np.median(ranks) + 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--partial-dir", required=True)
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
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from train_distill_point_encoder import teacher_embeddings, text_embeddings

    sys.path.insert(0, str(Path(args.repo_src)))
    from t3sr.b_zero import load_point_backbone

    teacher_root = Path(args.teacher_root)
    ckpt = Path(args.teacher_ckpt) if args.teacher_ckpt else \
        next((teacher_root / "runs").glob("*/checkpoint_44.pth"))

    backbone, info = load_point_backbone(in_dim=6)
    backbone = backbone.to(device).eval()
    print(f"OpenShape 骨干加载：{info}", flush=True)

    @torch.no_grad()
    def encode(xyz: np.ndarray, rgb: np.ndarray, batch: int = 16) -> np.ndarray:
        out = []
        for s in range(0, len(xyz), batch):
            x = torch.as_tensor(xyz[s:s + batch], device=device)
            c = torch.as_tensor(rgb[s:s + batch], device=device)
            out.append(backbone(x.transpose(-1, -2).contiguous(),
                                torch.cat([x, c], -1).transpose(-1, -2).contiguous()).cpu().numpy())
        return np.concatenate(out, 0)

    z = np.load(args.clouds, allow_pickle=True)
    clouds, caps_by_scene, all_scenes = {}, {}, {}
    for split in ("train", "val"):
        clouds[split] = {"xyz": z[f"{split}_xyz"], "rgb": z[f"{split}_rgb"],
                         "scenes": [str(s) for s in z[f"{split}_scenes"]]}
        all_scenes[split] = clouds[split]["scenes"]
        data = json.loads((Path(args.teacher_data) / f"3D_Text_Retrv_{split}_final_sorted.json")
                          .read_text(encoding="utf-8"))
        for i in range(0, len(data), CAPTIONS_PER_SCENE):
            caps_by_scene[data[i]["scene_id"]] = [d["description"] for d in data[i:i + CAPTIONS_PER_SCENE]]
    row_of = {s: (sp, i) for sp in ("train", "val") for i, s in enumerate(all_scenes[sp])}

    train_scenes = read_list(Path(args.train_scenes))
    gallery = read_list(Path(args.gallery))

    print("抽 OpenShape 特征（训练场景 variant0 / 非 gallery val / gallery 各 stage）...", flush=True)
    tr_idx = [(sp, i) for s in train_scenes for sp, i in [row_of[s]]]
    tr_x = np.stack([clouds[sp]["xyz"][i, 0] for sp, i in tr_idx])
    tr_c = np.stack([clouds[sp]["rgb"][i, 0] for sp, i in tr_idx])
    F_tr = encode(tr_x, tr_c)

    val_scenes = [s for s in all_scenes["val"] if s not in set(gallery)]
    va_x = np.stack([clouds["val"]["xyz"][row_of[s][1], 0] for s in val_scenes])
    va_c = np.stack([clouds["val"]["rgb"][row_of[s][1], 0] for s in val_scenes])
    F_va = encode(va_x, va_c)

    gx = np.stack([clouds[row_of[s][0]]["xyz"][row_of[s][1], 0] for s in gallery])
    gc = np.stack([clouds[row_of[s][0]]["rgb"][row_of[s][1], 0] for s in gallery])
    F_gal = encode(gx, gc)
    del tr_x, tr_c, va_x, va_c, gx, gc

    teacher = None
    cache = Path(args.out).with_name("teacher_scene_embeddings.npz") if args.out else None
    if cache and cache.exists():
        zz = np.load(cache, allow_pickle=True)
        teacher = {str(k): zz[k] for k in zz.files}
    if teacher is None:
        teacher = teacher_embeddings(teacher_root, Path(args.teacher_data), ckpt, device)
    Y_tr = np.stack([teacher[s] for s in train_scenes])
    Y_va = np.stack([teacher[s] for s in val_scenes])

    # 闭式岭回归：F (n,512) -> Y (n,1024)
    best = None
    for alpha in (1e-3, 1e-2, 0.1, 1.0, 10.0):
        A = F_tr.T @ F_tr + alpha * np.eye(F_tr.shape[1])
        W = np.linalg.solve(A, F_tr.T @ Y_tr)
        pred = F_va @ W
        cos = float(np.mean(np.sum(F.normalize(torch.as_tensor(pred), dim=-1).numpy() * Y_va, axis=1)))
        if best is None or cos > best[0]:
            best = (cos, alpha, W)
    cos, alpha, W = best
    print(f"闭式 probe：val cos(骨干线性映射, 教师) = {cos:.3f}（alpha={alpha}）", flush=True)

    def retrieval(F_scene: np.ndarray, text: np.ndarray) -> dict:
        pred = F_scene @ W
        pred = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12)
        return rank_metrics(pred @ text.T)

    captions = [c for s in gallery for c in caps_by_scene[s]]
    print("教师文本嵌入 ...", flush=True)
    text = text_embeddings(teacher_root, ckpt, captions, device)
    text_n = text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)

    results = {"val_cos": cos, "alpha": alpha, "n_train": len(train_scenes), "n_gallery": len(gallery)}
    results["teacher"] = rank_metrics(np.stack([teacher[s] for s in gallery]) @ text_n.T)
    results["backbone_probe_full"] = retrieval(F_gal, text_n)

    for stage in ("stage20", "stage40", "stage60", "stage80", "final"):
        xs, cs, sel = [], [], []
        for gi, s in enumerate(gallery):
            f = Path(args.partial_dir) / f"{s}.npz"
            zz = np.load(f)
            key = f"{stage}_xyz"
            if key not in zz:            # 有场景打不到某个 stage（例如 80%），跳过并在报告里注明
                continue
            xs.append(zz[key])
            cs.append(zz[f"{stage}_rgb"])
            sel.append(gi)
        if not sel:
            continue
        # 各场景点数不一（观测到的体素数不同）→ pad 到批内最大值（用首点重复，避免零坐标污染）
        mx = max(len(a) for a in xs)
        xs = [np.concatenate([a, np.repeat(a[:1], mx - len(a), axis=0)]) for a in xs]
        cs = [np.concatenate([a, np.repeat(a[:1], mx - len(a), axis=0)]) for a in cs]
        Fs = encode(np.stack(xs), np.stack(cs))
        cols = [gi * CAPTIONS_PER_SCENE + j for gi in sel for j in range(CAPTIONS_PER_SCENE)]
        res = retrieval(Fs, text_n[cols])
        res["n_scenes"] = len(sel)
        results[f"backbone_probe_{stage}"] = res
        if len(sel) != len(gallery):
            print(f"  注意：{stage} 只有 {len(sel)}/{len(gallery)} 个场景可达，"
                  f"指标在该子集内计算", flush=True)
    print()
    print(f"{'条件':26s} {'R@1':>7s} {'R@5':>7s} {'R@10':>7s} {'中位名次':>9s}")
    for k, v in results.items():
        if isinstance(v, dict):
            print(f"{k:26s} {v['R@1']:7.1f} {v['R@5']:7.1f} {v['R@10']:7.1f} {v['median_rank']:9.0f}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
