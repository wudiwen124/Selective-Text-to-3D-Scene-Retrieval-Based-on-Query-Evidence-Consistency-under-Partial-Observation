"""RQ2 的**样本外**检查（试跑）：把"训练内 pseudo-R² 增量"换成"留出场景上的预测改善"。

为什么需要：嵌套 logistic 回归的 Δpseudo-R² 是**训练内**指标——多加变量几乎总能改善
训练拟合，增量本身不能证明机制。外审因此要求：要么补按场景分组的样本外比较，
要么把 RQ2 明确降为探索性关联分析。本脚本做前者。

协议（与 `rq2_error_explained.py` 完全同源，只换评估方式）：
  * 样本 = (query, stage) 对，特征块与顺序完全一致（L 长度 → V 可见性 → A 歧义）；
  * **按 scene 分组 5 折**：同一场景的全部 (query, stage) 只会落在同一折，
    否则同一场景的样本跨折会泄漏（场景表示共享，同一场景的 10 条 query 不独立）；
  * 每折：在训练折上标准化 + 拟合三个嵌套模型，在留出折上算 log-loss；
    基线 = 用**训练折**的错误率常数预测留出折；
  * 样本外伪 R² = 1 − LL_留出模型 / LL_留出基线，逐块增量即"加这一块在留出场景上带来多少改善"。

⚠️ 这是**试跑**（第四轮方案 D4）：产物写到 `outputs/tables/_trial/`，
不进入论文、不进入数字回归 needle；正式统计等深度对照/训练重复/实例匹配定稿后统一生成。

用法：python scripts/rq2_out_of_sample.py --dump outputs/distill/dump_unified_v3b.npz --tag v3b
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rq2_error_explained import load_samples  # noqa: E402

BLOCKS = {"L": ["M", "words"], "V": ["target_cov", "coverage"], "A": ["c_ann", "d_pct"]}
ORDER = ["L", "V", "A"]
FOLDS = 5


def pseudo_r2_out(y: np.ndarray, p: np.ndarray, base: float) -> float:
    ll = log_loss(y, p, labels=[0, 1])
    ll0 = log_loss(y, np.full(len(y), base), labels=[0, 1])
    return 1 - ll / ll0


def run_fold(train: list[dict], test: list[dict], upto: int) -> tuple[float, int]:
    cols: list[str] = []
    for b in ORDER[: upto + 1]:
        cols += BLOCKS[b]
    Xtr = np.array([[r[c] for c in cols] for r in train], float)
    mu, sd = Xtr.mean(0), np.where(Xtr.std(0) > 0, Xtr.std(0), 1.0)
    Xtr = (Xtr - mu) / sd
    ytr = np.array([r["y"] for r in train], int)
    Xte = (np.array([[r[c] for c in cols] for r in test], float) - mu) / sd
    yte = np.array([r["y"] for r in test], int)
    clf = LogisticRegression(max_iter=3000, C=1e3).fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    return pseudo_r2_out(yte, p, float(ytr.mean())), len(yte)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--tag", default="v3b")
    ap.add_argument("--folds", type=int, default=FOLDS)
    ap.add_argument("--seed", type=int, default=20261010)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "tables" / "_trial"))
    args = ap.parse_args()

    rows = load_samples(Path(args.dump), ROOT / "outputs" / "tables" / "query_mapping_audit.csv",
                        ROOT / "outputs" / "partial" / "main",
                        ROOT / "configs" / "prototype_scenes.txt")
    out: dict = {"tag": args.tag, "fold_protocol": f"scene-grouped {args.folds}-fold",
                 "note": "TRIAL RUN (revision plan D4): not for the paper", "subsets": []}
    for usable_only, label in ((False, "all queries"), (True, "object-groundable subset")):
        rs = [r for r in rows if (r["usable"] == 1 or not usable_only)]
        scenes = sorted({r["scene"] for r in rs})
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(scenes))
        fold_of = {scenes[perm[i]]: i % args.folds for i in range(len(scenes))}
        # 增量 = 每折"加这一块"相对"上一块"的样本外改善，按留出样本数加权
        per_block: dict[str, list[tuple[float, int]]] = {b: [] for b in ORDER}
        for k in range(args.folds):
            test = [r for r in rs if fold_of[r["scene"]] == k]
            train = [r for r in rs if fold_of[r["scene"]] != k]
            prev_r2 = None
            for i, b in enumerate(ORDER):
                r2, n = run_fold(train, test, i)
                if prev_r2 is None:                      # L 块：相对常数基线
                    per_block[b].append((r2, n))
                else:
                    per_block[b].append((r2 - prev_r2[0], n))
                prev_r2 = (r2, n)
        rec = {"subset": label, "n_samples": len(rs), "n_scenes": len(scenes), "blocks": []}
        for b in ORDER:
            vals = np.array([v for v, _ in per_block[b]])
            wts = np.array([n for _, n in per_block[b]], float)
            weighted = float((vals * wts).sum() / wts.sum())
            rec["blocks"].append({
                "block": b, "out_of_sample_delta_r2": 100 * weighted,
                "fold_values_pct": [round(100 * float(v), 3) for v in vals],
                "fold_sd_pct": round(100 * float(vals.std(ddof=1)), 3),
                "fold_min_pct": round(100 * float(vals.min()), 3),
                "fold_max_pct": round(100 * float(vals.max()), 3),
                "share_folds_positive": round(float((vals > 0).mean()), 3)})
        out["subsets"].append(rec)
        print(f"[{args.tag} / {label}] n={len(rs)} scenes={len(scenes)}")
        for blk in rec["blocks"]:
            print(f"   {blk['block']}: 样本外 ΔR² = {blk['out_of_sample_delta_r2']:+.2f}% "
                  f"(折间 sd {blk['fold_sd_pct']:.2f}, 范围 "
                  f"[{blk['fold_min_pct']:+.2f}, {blk['fold_max_pct']:+.2f}], "
                  f"正折占比 {blk['share_folds_positive']:.0%})")

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"rq2_out_of_sample_{args.tag}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写入 {path}（试跑，不进论文）")


if __name__ == "__main__":
    main()
