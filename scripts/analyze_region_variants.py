"""Batch-1 分析（1.1）：把"区域偏置"与"空间连续性"分开。

三个条件，全部**同点数、同覆盖率口径**、干净（无传感器噪声）：
  * `stage<tag>`   ：真实轨迹观测的区域（连续，但**有偏**）；
  * `contig<r>`    ：随机种子 flood fill 出的**连续**区域（连续，无偏）；
  * `scat<r>`      ：均匀随机抽取同数量体素的**散点**集合（散点，无偏）。

于是三组配对对照各自回答一个问题：
  Δ(contig − scat)：**空间连续性**的效应（两边都无偏）
  Δ(stage  − scat)：轨迹相对散点（偏置 + 形态）
  Δ(stage  − contig)：轨迹相对同形态的连续区域（偏置）

每场景 5 次抽样，所以还能报**抽样波动**（外部评价要求的那条）。
全部用 scene-cluster bootstrap 给区间（B=2000）。

用法：python scripts/analyze_region_variants.py --tag v3b
产出：outputs/tables/region_variants_{tag}.json/.csv
"""

from __future__ import annotations

import argparse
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
STAGE_TAGS = ("20", "40", "60", "80", "final")
LABEL = {"20": "20\\%", "40": "40\\%", "60": "60\\%", "80": "80\\%", "final": "end"}
BOOT = 2000
SEED = 20261010


def r1_of(d: dict, name: str, qids: np.ndarray | None = None) -> float:
    r = np.asarray(d[f"ranks_{name}"], float)
    q = np.asarray(d[f"queries_{name}"], dtype=int)
    if qids is not None:
        keep = np.isin(q, qids)
        r = r[keep]
    return 100.0 * float((r < 1).mean()) if r.size else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v3b")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--dump", default=None)
    args = ap.parse_args()
    path = Path(args.dump) if args.dump else ROOT / "outputs" / "distill" / \
        f"dump_unified_{args.tag}.npz"
    d = {k: v for k, v in np.load(path, allow_pickle=True).items()}
    gallery = [str(s) for s in d["gallery_scenes"]]
    rng = np.random.default_rng(SEED)

    out = {"draws": args.draws, "stages": {}}
    csv_rows = []
    for tag in STAGE_TAGS:
        names = {
            "stage": f"stage{tag}",
            "contig": [f"contig{r}_{tag}" for r in range(1, args.draws + 1)],
            "scat": [f"scat{r}_{tag}" for r in range(1, args.draws + 1)],
        }
        if f"ranks_mdepth{tag}" in d:
            names["mdepth"] = f"mdepth{tag}"          # 同位姿同射线、只换深度来源
        if f"ranks_clean{tag}" in d:
            names["clean"] = f"clean{tag}"            # 体素匹配+mesh 采样的旧对照（采样流程不同）
        # R2 新增：共同有效射线上的配对对照（同一段代码、同一批像素、只换深度值）
        if f"ranks_scommon{tag}" in d and f"ranks_mcommon{tag}" in d:
            names["scommon"] = f"scommon{tag}"
            names["mcommon"] = f"mcommon{tag}"
        flat = [n for v in names.values() for n in (v if isinstance(v, list) else [v])]
        if any(f"ranks_{n}" not in d for n in flat):
            print(f"  [跳过 stage {tag}] 条件不全")
            continue
        # 共同场景集合
        common = set(np.asarray(d[f"queries_{names['stage']}"], int).tolist())
        for n in names["contig"] + names["scat"]:
            common &= set(np.asarray(d[f"queries_{n}"], int).tolist())
        qids = np.array(sorted(common), int)
        scenes = sorted({gallery[q // CAPTIONS] for q in qids})
        qby = {s: np.array([q for q in qids if gallery[q // CAPTIONS] == s], int)
               for s in scenes}

        def mean_of(key: str) -> float:
            v = names[key]
            return float(np.mean([r1_of(d, x, qids) for x in v])) if isinstance(v, list) \
                else r1_of(d, v, qids)

        r1 = {k: mean_of(k) for k in ("stage", "contig", "scat")}
        if "mdepth" in names:
            r1["mdepth"] = mean_of("mdepth")
        for extra in ("scommon", "mcommon"):
            if extra in names:
                r1[extra] = mean_of(extra)
        draw_sd = {"contig": float(np.std([r1_of(d, n, qids) for n in names["contig"]], ddof=1)),
                   "scat": float(np.std([r1_of(d, n, qids) for n in names["scat"]], ddof=1))}

        def delta(a: str, b: str) -> tuple[float, float, float]:
            """a − b 的平均效应 + scene-cluster bootstrap CI。a/b 可为名字列表（取抽次均值）。"""
            na = [a] if isinstance(a, str) else a
            nb = [b] if isinstance(b, str) else b
            point = float(np.mean([r1_of(d, x, qids) for x in na])
                          - np.mean([r1_of(d, y, qids) for y in nb]))
            boot = []
            for _ in range(BOOT):
                pick = [scenes[i] for i in rng.integers(0, len(scenes), len(scenes))]
                sub = np.concatenate([qby[s] for s in pick])
                boot.append(float(np.mean([r1_of(d, x, sub) for x in na])
                                  - np.mean([r1_of(d, y, sub) for y in nb])))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            return point, float(lo), float(hi)

        pairs = [("contig - scat", "contig", "scat"),
                 ("stage - scat", "stage", "scat"),
                 ("stage - contig", "stage", "contig")]
        if "mdepth" in names:
            pairs += [("mdepth - stage", "mdepth", "stage"),
                      ("mdepth - scat", "mdepth", "scat")]
        if "clean" in names:
            pairs += [("clean - stage", "clean", "stage"),
                      ("clean - scat", "clean", "scat")]
        if "scommon" in names:
            # mcommon − scommon 是**唯一干净**的深度来源对照（其余配对都跨了表示/覆盖率）
            pairs += [("mcommon - scommon", "mcommon", "scommon"),
                      ("scommon - stage", "scommon", "stage"),
                      ("mcommon - stage", "mcommon", "stage")]
        contrasts = {label: delta(names[a], names[b]) for label, a, b in pairs}
        out["stages"][tag] = {"n_scenes": len(scenes), "n_query": len(qids), "r1": r1,
                              "draw_sd": draw_sd,
                              "contrasts": {k: {"value": v[0], "ci95": [v[1], v[2]]}
                                            for k, v in contrasts.items()}}
        extra = f"  mdepth={r1['mdepth']:.2f}" if "mdepth" in r1 else ""
        print(f"[{args.tag} {LABEL[tag]:>5s}] scene={len(scenes)}  "
              f"stage={r1['stage']:.2f}  contig={r1['contig']:.2f}±{draw_sd['contig']:.2f}  "
              f"scat={r1['scat']:.2f}±{draw_sd['scat']:.2f}{extra}")
        for k, (v, lo, hi) in contrasts.items():
            sig = "*" if (lo > 0 or hi < 0) else " "
            print(f"      {k:16s} {v:+.2f} [{lo:+.2f},{hi:+.2f}] {sig}")
            csv_rows.append([args.tag, LABEL[tag], k, f"{v:+.2f}",
                             f"[{lo:+.2f},{hi:+.2f}]", "sig" if sig.strip() else "n.s."])
    (OUT / f"region_variants_{args.tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with (OUT / f"region_variants_{args.tag}.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "stage", "contrast", "delta_R@1", "ci95", "significance"])
        w.writerows(csv_rows)
    print(f"写入 {OUT / f'region_variants_{args.tag}.json'}")


if __name__ == "__main__":
    main()
