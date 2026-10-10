"""Batch-0 分析（0.3）：给选择性风险–覆盖率曲线补参照，判断"置信度是否真的没用"。

为什么需要：全文错误率本来就在 86–95%。在这种基线下，"接受 50% 后风险仍很高"
**不等于**置信度排序失效——可能只是正确结果本来就少。所以每条曲线必须配两个参照：

* **随机接受**：不用置信度，按随机顺序接受同样比例 → 风险恒等于基准错误率；
* **理想排序**：把同一组预测里所有正确结果排在前面（只作评价参照，不可实现）。

再补三个判定量：
* AUROC / AUPRC（含正确率基线）：置信度能否区分对错；
* AURC(conf) 与 AURC(random)、AURC(oracle) 的差距 → **gap closed**
  = (AURC_rand − AURC_conf) / (AURC_rand − AURC_oracle)，0 = 与随机无异、1 = 达到理想。

用法：python scripts/reliability_references.py
产出：outputs/tables/reliability_references_{v3b,bpartial_a}.json/.csv
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t3sr.conditions import confs, draw_keys, hits, stage_key  # noqa: E402

OUT = ROOT / "outputs" / "tables"


def reliability_conditions(d) -> list[tuple[str, object]]:
    """(落盘名, dump 条件)。散点对照 5 抽取均值，因此用键列表表示。"""
    conds: list[tuple[str, object]] = [("full", "full")]
    for st in ("20", "40", "60", "80", "final"):
        conds.append((f"stage{st}", stage_key(d, st)))
    for st in ("20", "60"):
        conds.append((f"clean{st}", f"clean{st}"))
        keys = draw_keys(d, "scat", st)
        if keys:
            conds.append((f"scat{st}", keys))
    return conds


def aurc(err: np.ndarray, conf: np.ndarray) -> float:
    order = np.argsort(-conf, kind="stable")
    return float((np.cumsum(err[order]) / (np.arange(len(order)) + 1)).mean())


def aurc_oracle(err: np.ndarray) -> float:
    """理想排序：所有正确结果在前，风险 = max(0, k − n_correct)/k。"""
    n = len(err)
    k = int(err.sum())
    idx = np.arange(1, n + 1)
    return float((np.maximum(0.0, idx - (n - k)) / idx).mean())


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = int(label.sum()), int((1 - label).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score), float)
    ranks[order] = np.arange(1, len(score) + 1)
    return float((ranks[label == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def auprc(score: np.ndarray, label: np.ndarray) -> float:
    order = np.argsort(-score, kind="stable")
    lab = label[order]
    tp = np.cumsum(lab)
    fp = np.cumsum(1 - lab)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(int(lab.sum()), 1)
    ap, prev = 0.0, 0.0
    for p, r in zip(prec, rec):
        ap += p * (r - prev)
        prev = r
    return float(ap)


def risk_at(err: np.ndarray, conf: np.ndarray, frac: float) -> float:
    order = np.argsort(-conf, kind="stable")
    k = max(1, int(round(frac * len(order))))
    return float(err[order][:k].mean())


def main() -> None:
    rows = []
    for tag, dumpname in (("v3b", "dump_unified_v3b.npz"),
                          ("bpartial_a", "dump_unified_bpartial_a.npz")):
        d = np.load(ROOT / "outputs" / "distill" / dumpname, allow_pickle=True)
        conds = reliability_conditions(d)
        res = {}
        for label, cond in conds:
            # 多抽次条件取"多数抽次命中"作为二值对错（AUROC/AURC 需要二值标签）
            err = (hits(d, cond) < 0.5).astype(float)
            conf = confs(d, cond)
            correct = 1 - err
            a_c, a_rand, a_or = aurc(err, conf), float(err.mean()), aurc_oracle(err)
            gap = (a_rand - a_c) / (a_rand - a_or) if a_rand > a_or else float("nan")
            res[label] = {
                "n_query": int(len(err)), "error_rate": a_rand,
                "auroc": auroc(conf, correct), "auprc": auprc(conf, correct),
                "auprc_baseline": float(correct.mean()),
                "risk@50": risk_at(err, conf, 0.5), "risk@70": risk_at(err, conf, 0.7),
                "aurc_conf": a_c, "aurc_random": a_rand, "aurc_oracle": a_or,
                "gap_closed": float(gap),
            }
            rows.append([tag, label, int(len(err)), f"{a_rand:.4f}", f"{res[label]['auroc']:.4f}",
                         f"{res[label]['auprc']:.4f}", f"{res[label]['auprc_baseline']:.4f}",
                         f"{res[label]['risk@50']:.4f}", f"{res[label]['risk@70']:.4f}",
                         f"{a_c:.4f}", f"{a_rand:.4f}", f"{a_or:.4f}", f"{gap:.3f}"])
        (OUT / f"reliability_references_{tag}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{tag}] " + " ".join(f"{c}:AUROC={res[c]['auroc']:.3f},gap={res[c]['gap_closed']:.2f}"
                                     for c in res))
    with (OUT / "reliability_references.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "condition", "n_query", "error_rate", "auroc", "auprc",
                    "auprc_baseline", "risk@50", "risk@70", "aurc_conf", "aurc_random",
                    "aurc_oracle", "gap_closed"])
        w.writerows(rows)
    print(f"写入 {OUT / 'reliability_references.csv'}")


if __name__ == "__main__":
    main()
