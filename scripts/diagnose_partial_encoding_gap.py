"""归因：真实 partial 的损失到底出在**编码器**还是**文本对齐**？

三种检索口径（都在 150-scene gallery 内排名，随机 = 0.67%）：
  ① `teacher_full→text`   ：教师（grid 特征 + DAP）完整场景对文本 —— 上限参照
  ② `student_full→text`   ：学生完整点云对文本
  ③ `student_partial→text`：学生**真实 partial** 点云对文本 —— 现在的主指标
  ④ `student_partial→teacher_full`：学生 partial 嵌入去匹配**教师的完整场景嵌入**
     （即"场景身份识别"，不经过文本）

判读：
* 若 ④ 远高于 ③ → **场景信息在 partial 里是有的**，瓶颈在"partial → 文本空间"的对齐
  （可以通过联合训练文本侧 / 更长对齐训练来解决）；
* 若 ④ 与 ③ 都低 → 瓶颈在**编码器**本身（partial 点云没被编码出足够场景信息）。

用法：
    python diagnose_partial_encoding_gap.py --student <ckpt> --repo-src ... \
      --clouds ... --partial-dir ... --teacher-root ... --teacher-data ... --gallery ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

CAPTIONS_PER_SCENE = 10
STAGES = ("stage20", "stage40", "stage60", "stage80", "final")


def read_list(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split()[0])
    return out


def rank_r1(sims: np.ndarray, target_index_of_col: list[int]) -> float:
    hits = 0
    for j in range(sims.shape[1]):
        order = np.argsort(-sims[:, j], kind="stable")
        if order[0] == target_index_of_col[j]:
            hits += 1
    return 100.0 * hits / max(sims.shape[1], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--repo-src", required=True)
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--partial-dir", required=True)
    ap.add_argument("--teacher-root", required=True)
    ap.add_argument("--teacher-data", required=True)
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_distill_point_encoder import build_student, teacher_embeddings, text_embeddings

    gallery = read_list(Path(args.gallery))
    n = len(gallery)
    clouds = {k: v for k, v in np.load(args.clouds, allow_pickle=True).items()}
    row_of = {}
    for split in ("train", "val"):
        for i, s in enumerate([str(x) for x in clouds[f"{split}_scenes"]]):
            row_of[s] = (split, i)
    caps_by_scene_all: dict[str, list[str]] = {}
    for split in ("train", "val"):
        data = json.loads((Path(args.teacher_data) / f"3D_Text_Retrv_{split}_final_sorted.json")
                          .read_text(encoding="utf-8"))
        for i in range(0, len(data), CAPTIONS_PER_SCENE):
            caps_by_scene_all[data[i]["scene_id"]] = [d["description"] for d in data[i:i + CAPTIONS_PER_SCENE]]
    caps: list[str] = [c for s in gallery for c in caps_by_scene_all[s]]

    ck = torch.load(args.student, map_location="cpu", weights_only=False)
    model = build_student("openshape", (64, 64, 128, 256), Path(args.repo_src), device, True)
    model.load_state_dict(ck["model"])
    model.eval()

    def encode(items: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(items), 1024), np.float32)
        with torch.no_grad():
            for s in range(0, len(items), 16):
                chunk = items[s:s + 16]
                mx = max(len(a) for a in chunk)
                pad = np.stack([np.concatenate([a, np.repeat(a[:1], mx - len(a), axis=0)])
                                for a in chunk])
                out[s:s + len(chunk)] = model(torch.as_tensor(pad, device=device)).cpu().numpy()
        return out

    def cloud(s: str, stage: str | None) -> np.ndarray:
        if stage is None:
            split, row = row_of[s]
            return np.concatenate([clouds[f"{split}_xyz"][row, 0], clouds[f"{split}_rgb"][row, 0]], -1)
        z = np.load(Path(args.partial_dir) / f"{s}.npz")
        return np.concatenate([z[f"{stage}_xyz"], z[f"{stage}_rgb"]], -1)

    teacher = teacher_embeddings(Path(args.teacher_root), Path(args.teacher_data),
                                 Path(args.teacher_ckpt), device)
    T_full = np.stack([teacher[s] for s in gallery])
    text = text_embeddings(Path(args.teacher_root), Path(args.teacher_ckpt), caps, device)
    text = text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)

    results: dict[str, dict] = {}
    S_full = encode([cloud(s, None) for s in gallery])
    results["teacher_full_to_text"] = {"R@1": rank_r1(T_full @ text.T, [j // CAPTIONS_PER_SCENE for j in range(len(caps))])}
    results["student_full_to_text"] = {"R@1": rank_r1(S_full @ text.T, [j // CAPTIONS_PER_SCENE for j in range(len(caps))])}
    results["student_full_to_teacher"] = {"R@1": rank_r1(S_full @ T_full.T, list(range(n)))}

    for stage in STAGES:
        sel, items = [], []
        for gi, s in enumerate(gallery):
            p = Path(args.partial_dir) / f"{s}.npz"
            z = np.load(p)
            if f"{stage}_xyz" not in z:
                continue
            sel.append(gi)
            items.append(np.concatenate([z[f"{stage}_xyz"], z[f"{stage}_rgb"]], -1))
        if not sel:
            continue
        S = encode(items)
        cols = [gi * CAPTIONS_PER_SCENE + j for gi in sel for j in range(CAPTIONS_PER_SCENE)]
        results[f"student_{stage}_to_text"] = {
            "R@1": rank_r1(S @ text[cols].T, [j // CAPTIONS_PER_SCENE for j in range(len(cols))]),
            "n_scenes": len(sel)}
        results[f"student_{stage}_to_teacher"] = {
            "R@1": rank_r1(S @ T_full[sel].T, list(range(len(sel)))), "n_scenes": len(sel)}

    print(f"{'条件':34s} {'R@1':>7s} {'n':>5s}")
    for k, v in results.items():
        print(f"{k:34s} {v['R@1']:7.1f} {v.get('n_scenes', n):5d}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
