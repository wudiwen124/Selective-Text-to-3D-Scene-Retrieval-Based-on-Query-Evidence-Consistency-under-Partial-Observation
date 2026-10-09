"""评测蒸馏出来的点云编码器：在 150-scene gallery 上做 Text→Point cloud 检索，
并看"只看到一部分场景"时的退化（第一手信号）。

判定口径
--------
* 场景侧 = 学生编码器（吃原始点云，点数可变）；文本侧 = **教师冻结的文本塔**。
  只换场景侧，因此可以和教师在同一个 gallery 上的 22.6 直接比。
* 除 `full` 外再给三种"部分观测"近似：
  - `halfspace`：随机半空间裁剪（过质心的随机平面，保留一侧）——近似"只从某个方向看过"；
  - `sub50` / `sub25`：随机保留 50% / 25% 的点——分离"点更少"与"覆盖更小"。
* 每种条件重复 `--repeats` 次取均值，减小单次抽样噪声。

用法
----
    python eval_point_encoder_gallery.py \
      --student /root/distill/student_distill.pt \
      --clouds /root/autodl-tmp/t3sr/interim/cloud_cache.npz \
      --teacher-root /root/roma_sub/sub444_clean --teacher-data /root/roma_run/data \
      --gallery /root/t3sr/configs/prototype_scenes.txt \
      --out /root/distill/eval_student_distill.json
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


def rank_metrics(sims: np.ndarray, n_scenes: int) -> dict:
    """sims: (n_scenes, 10*n_scenes) -> Text→Point cloud 的 R@K。"""
    ranks = np.zeros(sims.shape[1])
    for j in range(sims.shape[1]):
        order = np.argsort(-sims[:, j], kind="stable")
        ranks[j] = np.where(order == j // CAPTIONS_PER_SCENE)[0][0]
    return {
        "R@1": 100.0 * float((ranks < 1).mean()),
        "R@5": 100.0 * float((ranks < 5).mean()),
        "R@10": 100.0 * float((ranks < 10).mean()),
        "median_rank": float(np.median(ranks) + 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--teacher-root", required=True)
    ap.add_argument("--teacher-data", required=True)
    ap.add_argument("--teacher-ckpt", default=None)
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--partial-dir", default=None,
                    help="真实 partial 点云目录（export_partial_stage_clouds.py 的产物）；"
                         "给了就额外评测 stage20/40/60/80/final")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--use-student-text", action="store_true",
                    help="用学生 checkpoint 里存的联合微调文本塔（train_joint_dual_encoder.py 的产物）")
    ap.add_argument("--backbone", default="dgcnn", choices=["dgcnn", "openshape"])
    ap.add_argument("--dims", default="64,64,128,256")
    ap.add_argument("--repo-src", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_distill_point_encoder import build_student, teacher_embeddings, text_embeddings

    teacher_root = Path(args.teacher_root)
    ckpt = Path(args.teacher_ckpt) if args.teacher_ckpt else \
        next((teacher_root / "runs").glob("*/checkpoint_44.pth"))

    gallery = read_list(Path(args.gallery))
    z = np.load(args.clouds, allow_pickle=True)
    clouds, caps_by_scene = {}, {}
    for split in ("train", "val"):
        clouds[split] = {"xyz": z[f"{split}_xyz"], "rgb": z[f"{split}_rgb"],
                         "scenes": [str(s) for s in z[f"{split}_scenes"]]}
        data = json.loads((Path(args.teacher_data) / f"3D_Text_Retrv_{split}_final_sorted.json")
                          .read_text(encoding="utf-8"))
        for i in range(0, len(data), CAPTIONS_PER_SCENE):
            caps_by_scene[data[i]["scene_id"]] = [d["description"] for d in data[i:i + CAPTIONS_PER_SCENE]]
    row_of = {s: (split, i) for split in ("train", "val")
              for i, s in enumerate(clouds[split]["scenes"])}

    n = len(gallery)
    n_pts = clouds["train"]["xyz"].shape[2]
    xyz = np.zeros((n, n_pts, 3), np.float32)
    rgb = np.zeros_like(xyz)
    for gi, s in enumerate(gallery):
        split, row = row_of[s]
        xyz[gi] = clouds[split]["xyz"][row, 0]
        rgb[gi] = clouds[split]["rgb"][row, 0]
    captions = [c for s in gallery for c in caps_by_scene[s]]
    print(f"gallery {n} 场景 / {len(captions)} 条描述", flush=True)

    ck = torch.load(args.student, map_location="cpu", weights_only=False)
    dims = tuple(int(x) for x in args.dims.split(","))
    model = build_student(args.backbone, dims,
                          Path(args.repo_src) if args.repo_src else None, device, True)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"学生 checkpoint val_cos={ck.get('val_cos')}", flush=True)

    cache = Path(args.student).with_name("teacher_scene_embeddings.npz")
    if cache.exists():
        zz = np.load(cache, allow_pickle=True)
        teacher = {str(k): zz[k] for k in zz.files}
    else:
        teacher = teacher_embeddings(teacher_root, Path(args.teacher_data), ckpt, device)
    txt_state = ck.get("txt_enc") if args.use_student_text else None
    print("教师文本嵌入 ..." if txt_state is None else "联合微调文本塔 ...", flush=True)
    text = text_embeddings(teacher_root, ckpt, captions, device, txt_state=txt_state)

    def encode(pts_xyz, pts_rgb) -> np.ndarray:
        """pts_xyz/pts_rgb: 长度 n 的序列（可以是 numpy 数组或 list），每个元素 (Ni,3)。
        各场景点数可以不同：批内 pad 到批内最大长度。"""
        total = len(pts_xyz)          # 允许传入子集（例如只有 131 个场景能到 stage80）
        out = np.zeros((total, 1024), np.float32)
        with torch.no_grad():
            for s in range(0, total, 32):
                e = min(s + 32, total)
                batch = [np.concatenate([pts_xyz[i], pts_rgb[i]], axis=-1) for i in range(s, e)]
                mx = max(len(b) for b in batch)
                # 不足的用**首点重复**填充（不是零填充），避免零坐标污染 kNN 图
                pad = np.stack([np.concatenate([b, np.repeat(b[:1], mx - len(b), axis=0)]) for b in batch])
                emb = model(torch.as_tensor(pad, device=device))
                out[s:e] = emb.cpu().numpy()
        return out

    results = {"n_scenes": n, "n_queries": len(captions)}
    results["teacher_grid_feature"] = rank_metrics(
        np.stack([teacher[s] for s in gallery]) @ text.T, n)
    results["student_full"] = rank_metrics(encode(list(xyz), list(rgb)) @ text.T, n)

    if args.partial_dir:
        for stage in ("stage20", "stage40", "stage60", "stage80", "final"):
            xs, cs, sel = [], [], []
            for gi, s in enumerate(gallery):
                zz = np.load(Path(args.partial_dir) / f"{s}.npz")
                if f"{stage}_xyz" not in zz:
                    continue
                xs.append(zz[f"{stage}_xyz"])
                cs.append(zz[f"{stage}_rgb"])
                sel.append(gi)
            if not sel:
                continue
            cols = [gi * CAPTIONS_PER_SCENE + j for gi in sel for j in range(CAPTIONS_PER_SCENE)]
            Fs = encode(xs, cs)
            res = rank_metrics(Fs @ text[cols].T, len(sel))
            res["n_scenes"] = len(sel)
            results[f"student_{stage}"] = res

    rng = np.random.default_rng(0)
    for name, frac, axis in (("student_sub50", 0.5, 0), ("student_sub25", 0.25, 0)):
        acc = []
        for _ in range(args.repeats):
            px, pr = [], []
            for i in range(n):
                k = max(16, int(len(xyz[i]) * frac))
                sel = np.sort(rng.choice(len(xyz[i]), k, replace=False))
                px.append(xyz[i][sel])
                pr.append(rgb[i][sel])
            acc.append(rank_metrics(encode(px, pr) @ text.T, n))
        results[name] = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}

    acc = []
    for _ in range(args.repeats):
        px, pr = [], []
        for i in range(n):
            c = xyz[i].mean(axis=0)
            v = rng.normal(size=3)
            v /= np.linalg.norm(v)
            side = (xyz[i] - c) @ v >= 0
            if side.sum() < 16:
                side = ~side
            px.append(xyz[i][side])
            pr.append(rgb[i][side])
        acc.append(rank_metrics(encode(px, pr) @ text.T, n))
    results["student_halfspace"] = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}

    print()
    print(f"{'条件':24s} {'R@1':>7s} {'R@5':>7s} {'R@10':>7s} {'中位名次':>9s}")
    for k, v in results.items():
        if isinstance(v, dict):
            print(f"{k:24s} {v['R@1']:7.1f} {v['R@5']:7.1f} {v['R@10']:7.1f} {v['median_rank']:9.0f}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
