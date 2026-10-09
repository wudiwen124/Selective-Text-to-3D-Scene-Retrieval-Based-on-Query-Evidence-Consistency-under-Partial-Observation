"""联合微调「点云塔 + 文本塔」的 dual encoder（针对文本对齐瓶颈）。

背景（见 `docs/distill_point_encoder_verdict.md` §7.3）：学生点云编码器"能认出场景"
（partial→教师嵌入 12–15%）但"对不上文本"（partial→文本 5–7%），损失发生在
**学生嵌入 → 冻结教师文本塔**这一步。本脚本把文本塔解冻，双方用同一个 InfoNCE 一起优化。

与前面实验的关系
----------------
* 学生初始化：`--student`（默认用当前最好的 `student_bp_v3b.pt`）；
* 文本塔初始化：教师 checkpoint 的 `model[1]`（RoMa BiGRU 文本塔，已在同一批 444 场景上训过）；
* 输入：完整点云（cloud_cache）+ 仿真 partial（`--synth-dir`，与前面实验同一套）；
* 损失：只保留对称 InfoNCE（scene ↔ 该场景的一条描述）。**去掉蒸馏项**——因为文本空间
  本身在被优化，再拉向旧教师嵌入会互相打架；
* 两组学习率：点云塔 1e-4、文本塔 3e-5（文本塔已训练过，低 LR 防过拟合）。

用法（实例上）：
    python train_joint_dual_encoder.py --student /root/distill/student_bp_v3b.pt \
      --repo-src /root/t3sr/src --clouds /root/autodl-tmp/t3sr-data/interim/cloud_cache.npz \
      --synth-dir /root/synth_partials_v2 --teacher-root /root/roma_run \
      --teacher-data /root/roma_run/data --teacher-ckpt /root/distill/roma_sub444_clean_model_best.pth \
      --train-scenes /root/t3sr/configs/train_subset_444.txt \
      --gallery /root/t3sr/configs/prototype_scenes.txt --epochs 40 --out /root/distill/student_joint.pt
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
MAX_LEN = 500


def read_list(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split()[0])
    return out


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
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--train-scenes", required=True)
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-scenes", type=int, default=10)
    ap.add_argument("--lr-point", type=float, default=1e-4)
    ap.add_argument("--lr-text", type=float, default=3e-5)
    ap.add_argument("--partial-prob", type=float, default=0.6)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_distill_point_encoder import build_student

    teacher_root = Path(args.teacher_root)
    sys.path.insert(0, str(teacher_root / "BiGRU"))
    from lib.vocab import deserialize_vocab
    from lib.datasets.image_caption import process_caption
    from lib.pos_encoder import EncoderText

    # ---- 数据 ----
    _raw = np.load(args.clouds, allow_pickle=True)
    clouds = {k: _raw[k] for k in _raw.files}
    row_of = {}
    for split in ("train", "val"):
        for i, s in enumerate([str(x) for x in clouds[f"{split}_scenes"]]):
            row_of[s] = (split, i)
    train_scenes = read_list(Path(args.train_scenes))
    gallery = set(read_list(Path(args.gallery)))
    val_scenes = [s for s in [str(x) for x in clouds["val_scenes"]] if s not in gallery]

    caps_by_scene: dict[str, list[str]] = {}
    for split in ("train", "val"):
        data = json.loads((Path(args.teacher_data) / f"3D_Text_Retrv_{split}_final_sorted.json")
                          .read_text(encoding="utf-8"))
        for i in range(0, len(data), CAPTIONS_PER_SCENE):
            caps_by_scene[data[i]["scene_id"]] = [d["description"] for d in data[i:i + CAPTIONS_PER_SCENE]]

    # ---- 模型 ----
    ck = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    opt = ck["opt"]
    vocab = deserialize_vocab(str(teacher_root / "vocab" / "my_data_vocab.json"))
    vocab.add_word("<mask>")
    opt.vocab_size = len(vocab)
    txt = EncoderText(opt, use_bi_gru=True, no_txtnorm=False)
    txt.load_state_dict(ck["model"][1])
    txt = txt.to(device)

    student_ck = torch.load(args.student, map_location="cpu", weights_only=False)
    point = build_student("openshape", (64, 64, 128, 256), Path(args.repo_src), device, False)
    point.load_state_dict(student_ck["model"])
    print(f"点云塔来自 {args.student}（原 val_cos={student_ck.get('val_cos')}）", flush=True)
    print(f"文本塔来自 {args.teacher_ckpt} 的 model[1]（解冻）", flush=True)

    # ---- 预分词：每个场景 10 条描述，pad 到 500（与官方 loader 一致）----
    def tokenize(scenes: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        ids = torch.zeros(len(scenes), CAPTIONS_PER_SCENE, MAX_LEN, dtype=torch.long)
        lens = torch.zeros(len(scenes), CAPTIONS_PER_SCENE, dtype=torch.float32)
        for i, s in enumerate(scenes):
            for j, cap in enumerate(caps_by_scene[s]):
                t = process_caption(vocab, cap)
                ids[i, j, :len(t)] = t
                lens[i, j] = len(t)
        return ids, lens

    tr_ids, tr_lens = tokenize(train_scenes)
    va_ids, va_lens = tokenize(val_scenes)
    print(f"分词完成：train {len(train_scenes)} 场景 / val {len(val_scenes)} 场景", flush=True)

    params = [{"params": point.parameters(), "lr": args.lr_point},
              {"params": txt.parameters(), "lr": args.lr_text}]
    optz = torch.optim.AdamW(params, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optz, T_max=args.epochs)
    rng = np.random.default_rng(0)

    def scene_input(scene: str, use_partial: bool) -> np.ndarray:
        if use_partial:
            z = np.load(Path(args.synth_dir) / f"{scene}.npz")
            avail = [s for s in STAGES if f"{s}_xyz" in z]
            s = avail[int(rng.integers(0, len(avail)))]
            return np.concatenate([z[f"{s}_xyz"], z[f"{s}_rgb"]], -1)
        split, row = row_of[scene]
        v = int(rng.integers(0, clouds[f"{split}_xyz"].shape[1]))
        return np.concatenate([clouds[f"{split}_xyz"][row, v], clouds[f"{split}_rgb"][row, v]], -1)

    @torch.no_grad()
    def evaluate() -> tuple[float, float]:
        point.eval(); txt.eval()
        out = {}
        for tag in ("full", "partial"):
            items = [scene_input(s, tag == "partial") for s in val_scenes]
            embs = []
            for k in range(0, len(items), 16):
                chunk = items[k:k + 16]
                embs.append(point(torch.as_tensor(pad_batch(chunk), device=device)).cpu().numpy())
            scene_emb = np.concatenate(embs, 0)
            caps_t = torch.zeros(len(val_scenes) * CAPTIONS_PER_SCENE, MAX_LEN, dtype=torch.long)
            lens_t = torch.zeros(len(val_scenes) * CAPTIONS_PER_SCENE)
            for i in range(len(val_scenes)):
                caps_t[i * CAPTIONS_PER_SCENE:(i + 1) * CAPTIONS_PER_SCENE] = va_ids[i]
                lens_t[i * CAPTIONS_PER_SCENE:(i + 1) * CAPTIONS_PER_SCENE] = va_lens[i]
            txt_emb = []
            for k in range(0, caps_t.shape[0], 25):
                e = txt(caps_t[k:k + 25].to(device), lens_t[k:k + 25].to(device), None)
                emb = e[1] if isinstance(e, tuple) else e
                txt_emb.append(emb.cpu().numpy())
            txt_emb = np.concatenate(txt_emb, 0)
            sims = scene_emb @ txt_emb.T
            ranks = []
            for j in range(sims.shape[1]):
                order = np.argsort(-sims[:, j], kind="stable")
                ranks.append(np.where(order == j // CAPTIONS_PER_SCENE)[0][0])
            out[tag] = 100.0 * float(np.mean(np.array(ranks) < 1))
        return out["full"], out["partial"]

    best = -1.0
    for epoch in range(args.epochs):
        point.train(); txt.train()
        order = rng.permutation(len(train_scenes))
        tot, nb = 0.0, 0
        for s0 in range(0, len(order), args.batch_scenes):
            sel = [train_scenes[i] for i in order[s0:s0 + args.batch_scenes]]
            items, cap_idx = [], []
            for scene in sel:
                items.append(scene_input(scene, rng.random() < args.partial_prob))
                cap_idx.append(int(rng.integers(0, CAPTIONS_PER_SCENE)))
            xb = torch.as_tensor(pad_batch(items), device=device)
            scene_emb = point(xb)
            caps_t = torch.stack([tr_ids[train_scenes.index(s)][c] for s, c in zip(sel, cap_idx)]).to(device)
            lens_t = torch.tensor([tr_lens[train_scenes.index(s)][c].item() for s, c in zip(sel, cap_idx)],
                                  device=device)
            e = txt(caps_t, lens_t, None)
            txt_emb = e[1] if isinstance(e, tuple) else e
            logits = scene_emb @ txt_emb.t() / args.tau
            lab = torch.arange(len(sel), device=device)
            loss = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.t(), lab))
            optz.zero_grad()
            loss.backward()
            optz.step()
            tot += loss.item()
            nb += 1
        sched.step()
        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            f_r1, p_r1 = evaluate()
            print(f"epoch {epoch + 1:3d}  loss {tot / max(nb, 1):.4f}  "
                  f"val(仿真partial) R@1 {p_r1:.1f}  val(full) R@1 {f_r1:.1f}", flush=True)
            if f_r1 + p_r1 > best:
                best = f_r1 + p_r1
                torch.save({"model": point.state_dict(), "txt_enc": txt.state_dict(),
                            "args": vars(args), "val_full_r1": f_r1, "val_partial_r1": p_r1}, args.out)
    print(f"最佳 val 合计 {best:.1f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
