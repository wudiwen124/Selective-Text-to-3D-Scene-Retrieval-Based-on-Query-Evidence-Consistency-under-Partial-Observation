"""TARC 前提的廉价预检验：**轨迹稳定性是否比静态置信度更有信息量？**

TARC 的 RQ-T1 假设（H1）是"正确检索更常表现为 winner 持续存活、margin 平稳增长"。
完整验证需要新生成"固定因果检查点"的缓存，但那之前可以先用**已有的 5 个离线 stage**
做一次粗粒度预检验：

* 把 stage20→stage40→stage60→stage80→final 当作一条（粗）轨迹；
* 对每个 stage 计算 `survival`（当前 top-1 winner 连续保持第一的检查点数，只用当前与过去）；
* 比较三种置信度对"当前 top-1 是否正确"的 AUC：top-1 相似度 / margin / survival。

判读：若 `survival` 的 AUC 不高于静态特征（尤其 margin / top-1），
那么 TARC 的核心前提在**最粗粒度上都看不到信号**，值得先停下来重新设计，
而不是投入生成完整因果缓存。

用法：python scripts/pretest_tarc_trajectory_signal.py --dump outputs/distill/dump_v3b.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

STAGES = ("stage20", "stage40", "stage60", "stage80", "final")


def auc(scores: list[float], labels: list[int]) -> float:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = np.load(args.dump, allow_pickle=True)
    stages = [s for s in STAGES if f"sims_{s}" in d]
    idx = {c: {int(x): i for i, x in enumerate(d[f"queries_{c}"])} for c in stages}
    common = None
    for c in stages:
        s = set(idx[c])
        common = s if common is None else (common & s)
    common = sorted(common)
    print(f"各 stage 共有的 query 数：{len(common)}")

    rows = []
    for i in common:
        # 注意：sims_<stage> 的列是"该 stage 有效的 query 子集"，要用 idx 映射
        winners = [int(np.argmax(d[f"sims_{c}"][:, idx[c][i]])) for c in stages]
        for k, c in enumerate(stages):
            surv = 1
            for j in range(k - 1, -1, -1):
                if winners[j] == winners[k]:
                    surv += 1
                else:
                    break
            rows.append({"stage": c, "k": k, "correct": int(d[f"ranks_{c}"][idx[c][i]] < 1),
                         "top1": float(d[f"top1_{c}"][idx[c][i]]),
                         "margin": float(d[f"margin_{c}"][idx[c][i]]),
                         "entropy": float(-d[f"entropy_{c}"][idx[c][i]]),
                         "surv": surv})

    print()
    print(f"{'stage':10s} {'n':>5s} {'R@1':>6s} {'AUC(top1)':>10s} {'AUC(margin)':>12s} "
          f"{'AUC(entropy)':>13s} {'AUC(surv)':>10s}")
    for c in stages:
        sub = [r for r in rows if r["stage"] == c]
        r1 = 100 * float(np.mean([r["correct"] for r in sub]))
        print(f"{c:10s} {len(sub):5d} {r1:6.1f} "
              f"{auc([r['top1'] for r in sub], [r['correct'] for r in sub]):10.3f} "
              f"{auc([r['margin'] for r in sub], [r['correct'] for r in sub]):12.3f} "
              f"{auc([r['entropy'] for r in sub], [r['correct'] for r in sub]):13.3f} "
              f"{auc([r['surv'] for r in sub], [r['correct'] for r in sub]):10.3f}")

    print()
    for c in ("stage60", "final"):
        sub = [r for r in rows if r["stage"] == c]
        hi = [r for r in sub if r["surv"] >= 2]
        lo = [r for r in sub if r["surv"] == 1]
        if hi and lo:
            print(f"{c}: survival>=2 → R@1 {100*np.mean([r['correct'] for r in hi]):5.1f}% "
                  f"(n={len(hi)})；survival==1 → {100*np.mean([r['correct'] for r in lo]):5.1f}% (n={len(lo)})")
    if args.out:
        Path(args.out).write_text(str(rows[:3]), encoding="utf-8")


if __name__ == "__main__":
    main()
