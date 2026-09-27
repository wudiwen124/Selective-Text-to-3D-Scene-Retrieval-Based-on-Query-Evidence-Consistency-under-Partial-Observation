"""B_partial：在**部分观测**上做域适配微调（研究计划允许的写法）。

与 `train_distill_point_encoder.py` 的区别：
* 输入可以是**真实/仿真 partial 点云**（含噪声、覆盖不全），监督是**该场景自己的描述**
  （文本对比 / InfoNCE）——不使用 full future feature、不使用 oracle coverage。
  这正是计划里 $B_{\\rm partial}$ 的定义；
* 混入一部分**完整点云 + 蒸馏到教师嵌入**的样本，防止在域适配时把几何对齐丢掉。

评测口径（与判定报告一致）：150-scene gallery 上的 Text→Point cloud 检索，
文本侧固定为教师冻结的文本塔；部分观测用**真实 .sens 导出的 stage 点云**，
训练侧用的是 mesh 造的仿真 partial（域适配的核心就是这一步的迁移）。

用法：
    python train_b_partial_encoder.py \
      --student /root/distill/student_pb2.pt --repo-src /root/t3sr/src \
      --clouds /root/autodl-tmp/t3sr/interim/cloud_cache.npz \
      --synth-dir /root/synth_partials \
      --teacher-root /root/roma_sub/sub444_clean --teacher-data /root/roma_run/data \
      --train-scenes /root/t3sr/configs/train_subset_444.txt \
      --gallery /root/t3sr/configs/prototype_scenes.txt \
      --out /root/distill/student_bpartial.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CAPTIONS_PER_SCENE = 10
STAGES = ("stage20", "stage40", "stage60", "stage80", "final")


def read_list(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split()[0])
    return out


def load_cloud(path: Path, stage: str | None, row: int):
    z = np.load(path)
    key = stage or "full"
    xyz = z[f"{key}_xyz"] if stage else z["xyz"]
    rgb = z[f"{key}_rgb"] if stage else z["rgb"]
    if xyz.ndim == 4:                      # cloud_cache: (S,V,N,3) -> 取 variant 0
        xyz, rgb = xyz[row, 0], rgb[row, 0]
    return xyz.astype(np.float32), rgb.astype(np.float32)


def pad_batch(items: list[np.ndarray]) -> np.ndarray:
    mx = max(len(a) for a in items)
    return np.stack([np.concatenate([a, np.repeat(a[:1], mx - len(a), axis=0)]) for a in items])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--repo-src", required=True)
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--synth-dir", required=True)
    ap.add_argument("--teacher-root", required=True)
    ap.add_argument("--teacher-data", required=True)
    ap.add_argument("--teacher-ckpt", default=None)
    ap.add_argument("--train-scenes", required=True)
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-scenes", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--partial-prob", type=float, default=0.6)
    ap.add_argument("--distill-weight", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--noise-base", type=float, default=0.0,
                    help="partial 点云的基础高斯噪声（归一化单位；scale≈6 m，0.005 ≈ 3 cm）")
    ap.add_argument("--noise-outlier-frac", type=float, default=0.0,
                    help="离群点比例（模拟深度飞点）")
    ap.add_argument("--noise-outlier-sigma", type=float, default=0.03,
                    help="离群点位移尺度（归一化单位；0.03 ≈ 18 cm）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_distill_point_encoder import (build_student, teacher_embeddings, text_embeddings)

    teacher_root = Path(args.teacher_root)
    ckpt = Path(args.teacher_ckpt) if args.teacher_ckpt else \
        next((teacher_root / "runs").glob("*/checkpoint_44.pth"))

    ck = torch.load(args.student, map_location="cpu", weights_only=False)
    model = build_student("openshape", (64, 64, 128, 256), Path(args.repo_src), device, False)
    model.load_state_dict(ck["model"])
    print(f"载入学生 {args.student}（原 val_cos={ck.get('val_cos')}）", flush=True)

    # 注意：npz 的成员是**惰性**解压的——必须在循环外一次性物化成普通数组，
    # 否则每次 z["train_xyz"] 都会重新解压 59 MB（实测会让每个 epoch 变成几分钟）。
    _raw = np.load(args.clouds, allow_pickle=True)
    clouds = {k: _raw[k] for k in _raw.files}
    row_of = {}
    for split in ("train", "val"):
        for i, s in enumerate([str(x) for x in clouds[f"{split}_scenes"]]):
            row_of[s] = (split, i)
    train_scenes = read_list(Path(args.train_scenes))
    gallery = read_list(Path(args.gallery))
    val_scenes = [s for s in [str(x) for x in clouds["val_scenes"]] if s not in set(gallery)]

    caps_by_scene: dict[str, list[str]] = {}
    for split in ("train", "val"):
        data = json.loads((Path(args.teacher_data) / f"3D_Text_Retrv_{split}_final_sorted.json")
                          .read_text(encoding="utf-8"))
        for i in range(0, len(data), CAPTIONS_PER_SCENE):
            caps_by_scene[data[i]["scene_id"]] = [d["description"] for d in data[i:i + CAPTIONS_PER_SCENE]]

    print("教师文本嵌入（训练 444 × 10 条 + val 111 × 10 条）...", flush=True)
    caps_tr = [c for s in train_scenes for c in caps_by_scene[s]]
    caps_va = [c for s in val_scenes for c in caps_by_scene[s]]
    txt_tr = torch.as_tensor(text_embeddings(teacher_root, ckpt, caps_tr, device), device=device)
    txt_va = text_embeddings(teacher_root, ckpt, caps_va, device)
    txt_va_n = txt_va / np.maximum(np.linalg.norm(txt_va, axis=1, keepdims=True), 1e-12)

    print("教师场景嵌入（蒸馏项用）...", flush=True)
    cache = Path(args.out).with_name("teacher_scene_embeddings.npz")
    if cache.exists():
        zz = np.load(cache, allow_pickle=True)
        teacher = {str(k): zz[k] for k in zz.files}
    else:
        teacher = teacher_embeddings(teacher_root, Path(args.teacher_data), ckpt, device)
        np.savez(cache, **teacher)

    def synth_path(scene: str) -> Path:
        return Path(args.synth_dir) / f"{scene}.npz"

    def sample_partial(scene: str, rng) -> tuple[np.ndarray, np.ndarray] | None:
        p = synth_path(scene)
        if not p.exists():
            return None
        z = np.load(p)
        avail = [s for s in STAGES if f"{s}_xyz" in z]
        if not avail:
            return None
        s = avail[int(rng.integers(0, len(avail)))]
        xyz = z[f"{s}_xyz"].astype(np.float32)
        rgb = z[f"{s}_rgb"].astype(np.float32)
        # 域随机化：把仿真 partial 拉到真实 .sens 点云的噪声水平
        # （实测真实点云只有 56–64% 精确落在 mesh 体素内，仿真是 88.7%）
        if args.noise_base > 0:
            xyz = xyz + rng.normal(0.0, args.noise_base, size=xyz.shape).astype(np.float32)
        if args.noise_outlier_frac > 0:
            n_out = int(args.noise_outlier_frac * len(xyz))
            if n_out > 0:
                which = rng.choice(len(xyz), n_out, replace=False)
                xyz[which] += rng.normal(0.0, args.noise_outlier_sigma,
                                         size=(n_out, 3)).astype(np.float32)
        return xyz, rgb

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = np.random.default_rng(0)

    @torch.no_grad()
    def evaluate() -> tuple[float, float]:
        model.eval()
        eval_rng = np.random.default_rng(999)
        out = {}
        for tag in ("full", "partial"):
            embs = np.zeros((len(val_scenes), 1024), np.float32)
            for s in range(0, len(val_scenes), 16):
                chunk = val_scenes[s:s + 16]
                items = []
                for scene in chunk:
                    split, row = row_of[scene]
                    if tag == "full":
                        items.append(np.concatenate([clouds[f"{split}_xyz"][row, 0],
                                                     clouds[f"{split}_rgb"][row, 0]], -1))
                    else:
                        got = sample_partial(scene, eval_rng)
                        if got is None:
                            items.append(np.concatenate([clouds[f"{split}_xyz"][row, 0],
                                                         clouds[f"{split}_rgb"][row, 0]], -1))
                        else:
                            items.append(np.concatenate(got, -1))
                emb = model(torch.as_tensor(pad_batch(items), device=device)).cpu().numpy()
                embs[s:s + len(chunk)] = emb
            sims = embs @ txt_va_n.T
            ranks = []
            for j in range(sims.shape[1]):
                order = np.argsort(-sims[:, j], kind="stable")
                ranks.append(np.where(order == j // CAPTIONS_PER_SCENE)[0][0])
            out[tag] = 100.0 * float(np.mean(np.array(ranks) < 1))
        return out["full"], out["partial"]

    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(train_scenes))
        tot, nb = 0.0, 0
        for s0 in range(0, len(order), args.batch_scenes):
            sel = [train_scenes[i] for i in order[s0:s0 + args.batch_scenes]]
            items, pos, tgt, is_full = [], [], [], []
            for scene in sel:
                split, row = row_of[scene]
                use_partial = rng.random() < args.partial_prob
                got = sample_partial(scene, rng) if use_partial else None
                if got is None:
                    use_partial = False
                if use_partial:
                    items.append(np.concatenate(got, -1))
                else:
                    items.append(np.concatenate([clouds[f"{split}_xyz"][row, 0],
                                                 clouds[f"{split}_rgb"][row, 0]], -1))
                is_full.append(not use_partial)
            # 文本正样本行号（每个场景 10 条，随机抽一条）
            base = {scene: i * CAPTIONS_PER_SCENE for i, scene in enumerate(train_scenes)}
            pos_idx = [base[scene] + int(rng.integers(0, CAPTIONS_PER_SCENE)) for scene in sel]
            emb = model(torch.as_tensor(pad_batch(items), device=device))
            logits = emb @ txt_tr[pos_idx].t() / args.tau
            lab = torch.arange(len(sel), device=device)
            loss = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.t(), lab))
            if any(is_full):
                ft = torch.stack([torch.as_tensor(teacher[scene], device=device)
                                  for scene, full in zip(sel, is_full) if full])
                fe = emb[torch.tensor(is_full, device=device)]
                loss = loss + args.distill_weight * (1 - F.cosine_similarity(fe, ft, dim=-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            f_r1, p_r1 = evaluate()
            score = f_r1 + p_r1
            print(f"epoch {epoch + 1:3d}  loss {tot / max(nb, 1):.4f}  "
                  f"val(仿真partial) R@1 {p_r1:.1f}  val(full) R@1 {f_r1:.1f}", flush=True)
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "args": vars(args),
                            "val_full_r1": f_r1, "val_partial_r1": p_r1}, args.out)
    print(f"最佳 val full+partial R@1 合计 {best:.1f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
