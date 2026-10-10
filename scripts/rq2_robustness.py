"""Batch-1 分析（1.5）：RQ2 的解释力排序稳不稳？

审稿人一定会问的一句是："`歧义比可见性解释力强` 是不是你们那个嵌套模型设定出来的？"
所以这里在**同一份 (query, stage) 样本**上做三组稳健性检验：

1. **交换变量块加入顺序**：L→V→A（主文）vs A→V→L（倒过来）；
2. **给可见性块加非线性项**：把 coverage² 一并放进可见性块，
   看"覆盖率不解释错误"是不是线性设定造成的；
3. **分段分析**：按实测覆盖率中位数把样本切成低/高两半，各自重跑一次，
   看排序是否在两半里都成立。

复用 `rq2_error_explained.load_samples`，保证与主文完全同口径（含随机种子与 bootstrap 次数）。

用法：python scripts/rq2_robustness.py [--tag v3b|bpartial_a]
产出：outputs/tables/rq2_robustness_{tag}.json/.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs" / "tables"

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from rq2_error_explained import load_samples, pseudo_r2  # noqa: E402


BLOCKS = {"L": ["M", "words"], "V": ["target_cov", "coverage"], "A": ["c_ann", "d_pct"]}
V_QUAD = ["target_cov", "coverage", "coverage2"]


def variant_cols(order: str, quad: bool) -> list[list[str]]:
    cols = []
    for b in order:
        if b == "V" and quad:
            cols.append(V_QUAD)
        else:
            cols.append(BLOCKS[b])
    return cols


def nested_delta(rows: list[dict], cols: list[list[str]]):
    """逐块加入的 Δpseudo-R²；返回 (delta 列表, 末模型系数)。"""
    from sklearn.linear_model import LogisticRegression
    deltas, prev, prev_cols = [], 0.0, []
    coef_last = {}
    for block_cols in cols:
        use = prev_cols + block_cols
        X = np.array([[r[c] for c in use] for r in rows], float)
        sd = X.std(0)
        X = (X - X.mean(0)) / np.where(sd > 0, sd, 1.0)
        y = np.array([r["y"] for r in rows], int)
        clf = LogisticRegression(max_iter=3000, C=1e3).fit(X, y)
        r2 = pseudo_r2(y, clf.predict_proba(X)[:, 1])
        deltas.append(r2 - prev)
        prev, prev_cols = r2, use
        coef_last = {c: float(v) for c, v in zip(use, clf.coef_[0])}
    return deltas, coef_last


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v3b")
    ap.add_argument("--dump", default=None)
    ap.add_argument("--bootstrap", type=int, default=300)
    ap.add_argument("--usable-only", action="store_true",
                    help="只在 object-groundable 子集上做（主文 §7 的结论用的是这个子集）")
    ap.add_argument("--seed", type=int, default=20261010)
    args = ap.parse_args()
    dump = Path(args.dump) if args.dump else (
        ROOT / "outputs" / "distill" /
        ("dump_unified_v3b.npz" if args.tag == "v3b" else "dump_unified_bpartial_a.npz"))

    rows = load_samples(dump, OUT / "query_mapping_audit.csv",
                        ROOT / "outputs" / "partial" / "main",
                        ROOT / "configs" / "prototype_scenes.txt")
    if args.usable_only:
        rows = [r for r in rows if r["usable"] == 1]
    for r in rows:
        r["coverage2"] = r["coverage"] ** 2
    scenes = sorted({r["scene"] for r in rows})
    by_scene = {s: [r for r in rows if r["scene"] == s] for s in scenes}
    rng = np.random.default_rng(args.seed)

    variants = [("L→V→A（主文）", "LVA", False),
                ("L→V(+cov²)→A", "LVA", True),
                ("A→V→L（倒序）", "AVL", False),
                ("A→V(+cov²)→L", "AVL", True)]
    out = {"n_samples": len(rows), "n_scenes": len(scenes), "variants": []}
    csv_rows = []
    for label, order, quad in variants:
        cols = variant_cols(order, quad)
        deltas, coefs = nested_delta(rows, cols)
        boot = {i: [] for i in range(len(cols))}
        for _ in range(args.bootstrap):
            pick = [scenes[i] for i in rng.integers(0, len(scenes), len(scenes))]
            sample = [r for s in pick for r in by_scene[s]]
            d, _ = nested_delta(sample, cols)
            for i, v in enumerate(d):
                boot[i].append(v)
        entry = {"variant": label, "blocks": []}
        for i, block_cols in enumerate(cols):
            lo, hi = np.percentile(boot[i], [2.5, 97.5])
            name = "L" if block_cols is BLOCKS["L"] else (
                ("V(+cov²)" if quad else "V") if block_cols in (BLOCKS["V"], V_QUAD) else "A")
            entry["blocks"].append({"block": name, "delta_pseudo_r2": float(deltas[i]),
                                    "delta_ci95": [float(lo), float(hi)]})
            csv_rows.append([args.tag, label, name, f"{100 * deltas[i]:+.3f}",
                             f"[{100 * lo:+.3f},{100 * hi:+.3f}]"])
        entry["coefs"] = coefs
        # 排序结论：哪个块 ΔR² 最大
        best = max(entry["blocks"], key=lambda b: b["delta_pseudo_r2"])["block"]
        entry["largest_block"] = best
        out["variants"].append(entry)
        print(f"[{args.tag}] {label:18s} 最大块={best:8s} " +
              " ".join(f"{b['block']}={100 * b['delta_pseudo_r2']:+.2f}%" for b in entry["blocks"]))

    # 分段：按实测覆盖率中位数切开，各半重跑主文顺序
    med = float(np.median([r["coverage"] for r in rows]))
    halves = {"low_coverage": [r for r in rows if r["coverage"] <= med],
              "high_coverage": [r for r in rows if r["coverage"] > med]}
    out["split_at"] = med
    out["halves"] = {}
    for name, sub in halves.items():
        if len(sub) < 100:
            continue
        d, _ = nested_delta(sub, variant_cols("LVA", False))
        out["halves"][name] = {"n_samples": len(sub),
                               "delta_L": float(d[0]), "delta_V": float(d[1]), "delta_A": float(d[2])}
        print(f"[{args.tag}] {name:14s} n={len(sub):5d} "
              f"ΔR²: L={100 * d[0]:+.2f}% V={100 * d[1]:+.2f}% A={100 * d[2]:+.2f}%")

    (OUT / f"rq2_robustness_{args.tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with (OUT / f"rq2_robustness_{args.tag}.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "variant", "block", "delta_pseudo_r2_pct", "ci95_pct"])
        w.writerows(csv_rows)
    print(f"写入 {OUT / f'rq2_robustness_{args.tag}.json'}")


if __name__ == "__main__":
    main()
