"""基线：**纯文本 CLIP**（完全不看点云）。

做法：gallery 里每个场景用它 10 条描述的 CLIP 文本特征均值表示；query 用自己的描述；
余弦相似度检索。这是"只看文字、不看 3D"的对照——用来回答
"我们的 3D 侧到底有没有带来文本之外的判别信息"。

输入：`data/interim/caption_features.npz`（7050 条描述的 CLIP 特征，与 grid 行序对齐）。
输出：150-scene gallery 上的 Text→Scene R@1/R@5/R@10 + 每 query 明细。

用法：python scripts/baseline_text_only_clip.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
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
    ap.add_argument("--gallery", default=str(ROOT / "configs" / "prototype_scenes.txt"))
    ap.add_argument("--features", default=str(ROOT / "data" / "interim" / "caption_features.npz"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "tables" / "baseline_text_only.json"))
    args = ap.parse_args()

    gallery = read_list(Path(args.gallery))
    z = np.load(args.features, allow_pickle=True)
    feats, scenes_by_split = {}, {}
    for split in ("train", "val"):
        feats[split] = z[f"{split}_features"].astype(np.float32)
        scenes_by_split[split] = [str(s) for s in z[f"{split}_scene_ids"]]

    # 定位每个 gallery 场景在 features 里的块
    blocks = {}
    for split in ("train", "val"):
        row = {}
        for i, s in enumerate(scenes_by_split[split]):
            row.setdefault(s, i)
        blocks[split] = row

    def scene_block(scene: str) -> np.ndarray:
        for split in ("train", "val"):
            if scene in blocks[split]:
                i = blocks[split][scene]
                return feats[split][i * CAPTIONS_PER_SCENE:(i + 1) * CAPTIONS_PER_SCENE]
        raise KeyError(scene)

    B = np.stack([scene_block(s) for s in gallery])    # (150, 10, 512)
    B = B / np.maximum(np.linalg.norm(B, axis=2, keepdims=True), 1e-12)

    def evaluate(mode: str) -> dict:
        """三种协议，区别在于 query 自己的描述是否出现在 gallery 表示里。"""
        n_sc = len(gallery)
        ranks: list[int] = []
        if mode == "leave_one_out":
            # 每个 query 用"该场景另外 9 条描述的均值"作为 gallery 向量（严格排除自己）
            for gi in range(n_sc):
                for q in range(CAPTIONS_PER_SCENE):
                    Z = (B.sum(1) - B[:, q]) / (CAPTIONS_PER_SCENE - 1)
                    Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
                    ranks.append(int(np.where(np.argsort(-(Z @ B[gi, q]), kind="stable") == gi)[0][0]))
        else:
            if mode == "mean_all":
                Z = B.mean(1)
                pairs = [(gi, B[gi, q]) for gi in range(n_sc) for q in range(CAPTIONS_PER_SCENE)]
            elif mode == "indexed_first":
                Z = B[:, 0]                                   # gallery 只用第 0 条描述
                pairs = [(gi, B[gi, q]) for gi in range(n_sc) for q in range(1, CAPTIONS_PER_SCENE)]
            else:
                raise SystemExit(mode)
            Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
            for gi, q in pairs:
                ranks.append(int(np.where(np.argsort(-(Z @ q), kind="stable") == gi)[0][0]))
        ranks = np.array(ranks)
        return {"mode": mode, "n_query": len(ranks),
                "R@1": 100 * float((ranks < 1).mean()), "R@5": 100 * float((ranks < 5).mean()),
                "R@10": 100 * float((ranks < 10).mean()),
                "median_rank": float(np.median(ranks) + 1)}

    results = [evaluate(m) for m in ("mean_all", "leave_one_out", "indexed_first")]
    res = {"method": "text_only_clip", "n_scenes": len(gallery), "protocols": results}
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
