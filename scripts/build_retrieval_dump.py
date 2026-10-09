"""产出 per-query × per-condition 的检索明细，供「观测曲线 + 条件风险 + error-first audit」用。

三种条件**每种都是 2048 个点**，差别只在"这些点是怎么被观测到的"：

* `full`    ：全房间均匀采样 2048 点（= `cloud_cache` 口径：覆盖 ~100%、稀疏）；
* `stageXX` ：真实 trajectory-derived partial（2048 点、局部稠密、覆盖 XX%）；
* `randXX`  ：**同覆盖率的随机区域对照** —— 从 mesh 体素里随机抽与 stageXX
              相同数量的体素，再在其中采 2048 点。点数与覆盖率都相同，
              唯一差别是"区域由轨迹决定"还是"随机选"。

（计划要求的"同点数 random dropout"= `full` vs `stageXX`：同样 2048 点，
一个覆盖全房间但稀疏、一个局部稠密；`randXX` 进一步把覆盖率也控住。）

输出 `retrieval_dump.npz`：`sims_<cond>`(150×n_q)、`ranks_<cond>`、`top1_/margin_/entropy_`、
`queries_<cond>`、`gallery_scenes`。相似度矩阵一并存，后续任何再分析都不用重跑模型。

用法（实例上）：
    python build_retrieval_dump.py --student /root/distill/student_bp_v3b.pt \
      --repo-src /root/t3sr/src --clouds .../cloud_cache.npz --partial-dir .../partial_clouds \
      --scan-root /root/t3sr/data/scannet/raw/scans \
      --teacher-root /root/roma_run --teacher-data /root/roma_run/data \
      --teacher-ckpt /root/distill/roma_sub444_clean_model_best.pth \
      --gallery /root/t3sr/configs/prototype_scenes.txt --out /root/distill/dump.npz

注：mesh（4.19 GB）**不在实例上**；`randXX` 对照需要 mesh，所以要么把 mesh 传上去
（见 `--scan-root`），要么先在本地生成对照点云再上传。本脚本支持 `--rand-from-npz`
直接读本地生成好的对照包。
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--repo-src", required=True)
    ap.add_argument("--clouds", required=True)
    ap.add_argument("--partial-dir", required=True)
    ap.add_argument("--rand-dir", default=None,
                    help="预先算好的 randXX 对照目录（每个场景一个 npz，含 rand20_xyz 等）")
    ap.add_argument("--teacher-root", required=True)
    ap.add_argument("--teacher-data", required=True)
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--use-student-text", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_distill_point_encoder import build_student, text_embeddings

    gallery = read_list(Path(args.gallery))
    n = len(gallery)
    clouds = {k: v for k, v in np.load(args.clouds, allow_pickle=True).items()}
    row_of = {}
    for split in ("train", "val"):
        for i, s in enumerate([str(x) for x in clouds[f"{split}_scenes"]]):
            row_of[s] = (split, i)

    caps_by_scene: dict[str, list[str]] = {}
    for split in ("train", "val"):
        data = json.loads((Path(args.teacher_data) / f"3D_Text_Retrv_{split}_final_sorted.json")
                          .read_text(encoding="utf-8"))
        for i in range(0, len(data), CAPTIONS_PER_SCENE):
            caps_by_scene[data[i]["scene_id"]] = [d["description"] for d in data[i:i + CAPTIONS_PER_SCENE]]
    caps = [c for s in gallery for c in caps_by_scene[s]]

    ck = torch.load(args.student, map_location="cpu", weights_only=False)
    model = build_student("openshape", (64, 64, 128, 256), Path(args.repo_src), device, True)
    model.load_state_dict(ck["model"])
    model.eval()
    txt_state = ck.get("txt_enc") if args.use_student_text else None
    text = text_embeddings(Path(args.teacher_root), Path(args.teacher_ckpt), caps, device,
                           txt_state=txt_state)
    text = text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)
    print(f"模型载入完成；文本塔={'联合微调' if txt_state is not None else '冻结教师'}", flush=True)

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

    conditions: dict[str, tuple[list[np.ndarray], list[int]]] = {}
    conditions["full"] = ([np.concatenate([clouds[f"{row_of[s][0]}_xyz"][row_of[s][1], 0],
                                           clouds[f"{row_of[s][0]}_rgb"][row_of[s][1], 0]], -1)
                           for s in gallery], list(range(n)))
    for st in STAGES:
        items, sel = [], []
        for gi, s in enumerate(gallery):
            p = Path(args.partial_dir) / f"{s}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            if f"{st}_xyz" not in z:
                continue
            items.append(np.concatenate([z[f"{st}_xyz"], z[f"{st}_rgb"]], -1))
            sel.append(gi)
        if items:
            conditions[st] = (items, sel)
            if args.rand_dir:
                r_items = []
                tag = st[5:] if st.startswith("stage") else st      # stage20→20, final→final
                for s in [gallery[gi] for gi in sel]:
                    z = np.load(Path(args.rand_dir) / f"{s}.npz")
                    r_items.append(np.concatenate([z[f"rand{tag}_xyz"], z[f"rand{tag}_rgb"]], -1))
                conditions[f"rand{tag}"] = (r_items, sel)
                c_items = []
                for s in [gallery[gi] for gi in sel]:
                    z = np.load(Path(args.rand_dir) / f"{s}.npz")
                    c_items.append(np.concatenate([z[f"clean{tag}_xyz"], z[f"clean{tag}_rgb"]], -1))
                conditions[f"clean{tag}"] = (c_items, sel)      # 同轨迹区域、但用干净 mesh 点

    def detail(name: str, S: np.ndarray, sel: list[int]) -> dict[str, np.ndarray]:
        cols = [gi * CAPTIONS_PER_SCENE + j for gi in sel for j in range(CAPTIONS_PER_SCENE)]
        sims = S @ text[cols].T
        # 注意：S 的行是 0..len(sel)-1，所以目标要用"在 sel 里的位置"，不是 gallery 下标
        target = np.array([k for k in range(len(sel)) for _ in range(CAPTIONS_PER_SCENE)])
        ranks = np.zeros(sims.shape[1]); top1 = np.zeros(sims.shape[1])
        margin = np.zeros(sims.shape[1]); entropy = np.zeros(sims.shape[1])
        for j in range(sims.shape[1]):
            col = sims[:, j]
            order = np.argsort(-col, kind="stable")
            ranks[j] = np.where(order == target[j])[0][0]
            top1[j] = col[order[0]]
            margin[j] = col[order[0]] - col[order[1]]
            p = np.exp(10.0 * (col - col.max()))
            p /= p.sum()
            entropy[j] = float(-(p * np.log(p + 1e-12)).sum())
        return {"sims": sims.astype(np.float32), "ranks": ranks, "top1": top1,
                "margin": margin, "entropy": entropy, "queries": np.array(cols)}

    out: dict[str, np.ndarray] = {"gallery_scenes": np.array(gallery)}
    for name, (items, sel) in conditions.items():
        S = encode(items)
        res = detail(name, S, sel)
        for k, v in res.items():
            out[f"{k}_{name}"] = v
        print(f"{name:10s} n_query={len(res['ranks']):5d}  "
              f"R@1 {100.0 * float((res['ranks'] < 1).mean()):5.1f}  "
              f"R@5 {100.0 * float((res['ranks'] < 5).mean()):5.1f}", flush=True)
    np.savez_compressed(args.out, **out)
    print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
