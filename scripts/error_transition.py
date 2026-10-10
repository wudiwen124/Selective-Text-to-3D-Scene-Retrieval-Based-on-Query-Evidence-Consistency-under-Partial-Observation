"""Batch-0 分析（0.5）：错误转移的双向统计。

退化率（full 正确 → 部分错误）只讲了一半的故事：如果模型在部分观测下
"错变对"的比例也很高，那么净变化和"退化"是两个不同的量。这里同时报：

* degradation：P(部分错 | full 对)
* recovery：   P(部分对 | full 错)
* net：        R@1(部分) − R@1(full)

三者都用 **scene-cluster bootstrap**（按场景有放回）给 95% 区间。

用法：python scripts/error_transition.py
产出：outputs/tables/error_transition_{v3b,bpartial_a}.json/.csv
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
from t3sr.conditions import STAGE_TAGS, stage_key  # noqa: E402

OUT = ROOT / "outputs" / "tables"
CAPTIONS = 10


def main() -> None:
    rows = []
    for tag, dumpname in (("v3b", "dump_unified_v3b.npz"),
                          ("bpartial_a", "dump_unified_bpartial_a.npz")):
        d = np.load(ROOT / "outputs" / "distill" / dumpname, allow_pickle=True)
        gallery = [str(s) for s in d["gallery_scenes"]]
        qf = np.asarray(d["queries_full"], dtype=int)
        rf = np.asarray(d["ranks_full"], float)
        idx_f = {int(q): i for i, q in enumerate(qf)}
        out = {}
        for st in STAGE_TAGS:
            cond = stage_key(d, st)
            if f"ranks_{cond}" not in d:
                continue
            qs = np.asarray(d[f"queries_{cond}"], dtype=int)
            rs = np.asarray(d[f"ranks_{cond}"], float)
            idx_s = {int(q): i for i, q in enumerate(qs)}
            common = [int(q) for q in qf if int(q) in idx_s]
            scene = np.array([gallery[q // CAPTIONS] for q in common])
            fc = np.array([rf[idx_f[q]] < 1 for q in common])
            sc = np.array([rs[idx_s[q]] < 1 for q in common])
            scenes = sorted(set(scene.tolist()))
            grp = {s: np.flatnonzero(scene == s) for s in scenes}

            def stats(pick: list[str]) -> tuple[float, float, float]:
                idx = np.concatenate([grp[s] for s in pick])
                den_d = int(fc[idx].sum())
                den_r = int((~fc[idx]).sum())
                deg = 100.0 * float((fc[idx] & ~sc[idx]).sum()) / max(den_d, 1)
                rec = 100.0 * float((~fc[idx] & sc[idx]).sum()) / max(den_r, 1)
                net = 100.0 * (float(sc[idx].mean()) - float(fc[idx].mean()))
                return deg, rec, net

            rng = np.random.default_rng(20261010)
            point = stats(scenes)
            boot = np.array([stats([scenes[j] for j in rng.integers(0, len(scenes), len(scenes))])
                             for _ in range(1000)])
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            out[st] = {
                "n_query": len(common), "n_full_correct": int(fc.sum()),
                "n_full_wrong": int((~fc).sum()),
                "degradation_pct": point[0], "degradation_ci95": [float(lo[0]), float(hi[0])],
                "recovery_pct": point[1], "recovery_ci95": [float(lo[1]), float(hi[1])],
                "net_pct": point[2], "net_ci95": [float(lo[2]), float(hi[2])],
            }
            rows.append([tag, st, len(common)] +
                        [f"{point[k]:.2f}" for k in range(3)] +
                        [f"{lo[k]:.2f}" for k in range(3)] + [f"{hi[k]:.2f}" for k in range(3)])
        (OUT / f"error_transition_{tag}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{tag}] " + " ".join(
            f"{s}:deg={v['degradation_pct']:.1f},rec={v['recovery_pct']:.1f},net={v['net_pct']:+.1f}"
            for s, v in out.items()))
    with (OUT / "error_transition.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "stage", "n_query", "degradation", "recovery", "net",
                    "deg_lo", "rec_lo", "net_lo", "deg_hi", "rec_hi", "net_hi"])
        w.writerows(rows)
    print(f"写入 {OUT / 'error_transition.csv'}")


if __name__ == "__main__":
    main()
