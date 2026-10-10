"""Batch-1 分析（1.4）：**实例标签匹配上界**——把"信息不在"与"编码器用不出来"分开。

问题：学生的 R@1 在 stage20 只有 4.7%，但这不能区分两种情况：
  (a) 该阶段的观测里**根本没有** query 需要的物体（信息缺失）；
  (b) 观测里有，但**点云编码器用不出来**（编码/建模问题）。

做法：完全绕过学到的编码器，用**真实实例标注**做一次检索：
  场景表示 = 该 stage 下可见的实例集合（`partial_instance_visibility_main.csv` 的
  `visibility_ratio`）；query 表示 = 审计映射出的物体单位 U(q)（带 IDF 权重，
  稀有物体权重高）。打分：

      score(q, s) = Σ_{u∈U(q)} idf(u)·vis(u, s, t) / Σ_{u∈U(q)} idf(u)

  再在 150 场景里排名。它**不是**一个可比的方法（它能看到标注），而是**语义上界**：
  如果这个上界远高于学生，说明信息在、编码器是瓶颈；如果两者接近，说明信息本身不够。

同时报告：
  * 全体 1500 条 vs object-groundable 367 条（后者排除标注缺口的影响）；
  * 二值版（只看物体是否可见，v>0）与连续版（按 visibility_ratio 加权）；
  * 真值场景自身单位的可见比例（辅助解读）。

用法：python scripts/label_matching_upper_bound.py
产出：outputs/tables/label_upper_bound.json/.csv
"""

from __future__ import annotations

import collections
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
OUT = ROOT / "outputs" / "tables"
CAPTIONS = 10
STAGES = [(20, "stage20"), (40, "stage40"), (60, "stage60"), (80, "stage80"),
          (100, "final")]


def read_gallery(path: Path) -> list[str]:
    return [l.split()[0] for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def main() -> None:
    gallery = read_gallery(ROOT / "configs" / "prototype_scenes.txt")
    gidx = {s: i for i, s in enumerate(gallery)}
    audit = list(csv.DictReader((OUT / "query_mapping_audit.csv").open(encoding="utf-8")))

    # 可见性表：scene × 覆盖目标 × 标签 → 实例平均可见比例
    vis: dict[tuple[str, int, str], list[float]] = collections.defaultdict(list)
    present: dict[tuple[str, str], int] = collections.Counter()
    for r in csv.DictReader((OUT / "partial_instance_visibility_main.csv").open(encoding="utf-8")):
        cov = int(round(float(r["target_absolute_coverage"]) * 100))
        vis[(r["scene_id"], cov, r["label"])].append(float(r["visibility_ratio"]))
        present[(r["scene_id"], r["label"])] += 1
    V = {k: float(np.mean(v)) for k, v in vis.items()}
    # IDF：用"该标签出现在多少个 gallery 场景里"（全部标注，与观测无关）
    df = collections.Counter()
    for (scene, label) in present:
        if scene in gidx:
            df[label] += 1
    idf = {lab: float(np.log(len(gallery) / max(c, 1)) + 1.0) for lab, c in df.items()}

    out = {"n_gallery": len(gallery), "stages": {}}
    thresholds = (0.0, 0.25, 0.5, 0.75)
    csv_rows = []
    for cov, tag in STAGES:
        for subset in ("all", "usable"):
            qs = [r for r in audit
                  if (subset == "all" or r["all_mapped_units_present_in_gt"] == "1")]
            ranks, ranks_bin, own_vis = [], [], []
            for r in qs:
                units = [u for u in r["mapped_units"].split("|") if u]
                if not units:
                    continue
                w = np.array([idf.get(u, np.log(len(gallery)) + 1.0) for u in units])
                scores = np.zeros(len(gallery))
                scores_bin = np.zeros(len(gallery))
                for gi, s in enumerate(gallery):
                    vals = np.array([V.get((s, cov, u), 0.0) for u in units])
                    scores[gi] = float((w * vals).sum() / w.sum())
                    scores_bin[gi] = float((w * (vals > 0)).sum() / w.sum())
                target = gidx[r["scene_id"]]
                ranks.append(int(np.where(np.argsort(-scores, kind="stable") == target)[0][0]))
                ranks_bin.append(int(np.where(np.argsort(-scores_bin, kind="stable") == target)[0][0]))
                own_vis.append(float(np.mean([V.get((r["scene_id"], cov, u), 0.0)
                                              for u in units])))
            ranks = np.asarray(ranks)
            ranks_bin = np.asarray(ranks_bin)
            out["stages"][f"{tag}_{subset}"] = {
                "n_query": int(ranks.size),
                "R@1": 100 * float((ranks < 1).mean()),
                "R@5": 100 * float((ranks < 5).mean()),
                "R@10": 100 * float((ranks < 10).mean()),
                "median_rank": float(np.median(ranks)) + 1,
                "R@1_binary": 100 * float((ranks_bin < 1).mean()),
                "own_units_visible_mean": float(np.mean(own_vis)),
                "own_units_all_visible_pct": 100 * float(np.mean(np.array(own_vis) > 0.999)),
            }
            # 阈值敏感性：只允许读者使用 visibility ≥ τ 的实例（评价 §6 要求）
            thr_res = {}
            for tau in thresholds:
                rr = []
                for r in qs:
                    units = [u for u in r["mapped_units"].split("|") if u]
                    if not units:
                        continue
                    w = np.array([idf.get(u, np.log(len(gallery)) + 1.0) for u in units])
                    sc = np.zeros(len(gallery))
                    for gi, s in enumerate(gallery):
                        vals = np.array([V.get((s, cov, u), 0.0) for u in units])
                        # τ=0 表示"只要出现过就用"（>0），τ>0 表示"至少观察到 τ 比例才用"
                        mask = (vals > 0) if tau == 0 else (vals >= tau)
                        sc[gi] = float((w * mask).sum() / w.sum())
                    tgt = gidx[r["scene_id"]]
                    rr.append(int(np.where(np.argsort(-sc, kind="stable") == tgt)[0][0]))
                rr = np.asarray(rr)
                thr_res[str(tau)] = 100 * float((rr < 1).mean()) if rr.size else float("nan")
            out["stages"][f"{tag}_{subset}"]["threshold_R@1"] = thr_res
            csv_rows.append([tag, subset, int(ranks.size)] +
                            [f"{out['stages'][f'{tag}_{subset}'][k]:.2f}"
                             for k in ("R@1", "R@5", "R@10", "median_rank",
                                       "R@1_binary", "own_units_visible_mean",
                                       "own_units_all_visible_pct")])
    (OUT / "label_upper_bound.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with (OUT / "label_upper_bound.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stage", "subset", "n_query", "R@1", "R@5", "R@10", "median_rank",
                    "R@1_binary", "own_units_visible_mean", "own_units_all_visible_pct"])
        w.writerows(csv_rows)
    for _, tag in STAGES:
        a = out["stages"][f"{tag}_all"]
        u = out["stages"][f"{tag}_usable"]
        print(f"[{tag:>5s}] 全体 R@1={a['R@1']:5.2f}（二值 {a['R@1_binary']:5.2f}） | "
              f"usable R@1={u['R@1']:5.2f}（二值 {u['R@1_binary']:5.2f}） | "
              f"自身单位平均可见={u['own_units_visible_mean']:.3f}"
              f"（全可见占比 {u['own_units_all_visible_pct']:.1f}%）")
    print(f"写入 {OUT / 'label_upper_bound.json'}")


if __name__ == "__main__":
    main()
