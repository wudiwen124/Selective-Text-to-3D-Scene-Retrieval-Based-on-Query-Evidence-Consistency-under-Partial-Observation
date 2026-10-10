"""Batch-0 分析（0.1）：查询证据覆盖率 V_q(t)。

为什么需要：我们此前只能说明"**全局**几何覆盖率解释不了错误"（RQ2 里覆盖率系数不显著），
但这**不能**推出"语义可见性不重要"——一条 query 要的证据（它提到的那些物体）
可能在全局覆盖率很高时仍然没被看到（例：看到很多墙面，但钢琴还没出现）。

V_q(t) 把"场景被看到多少"换成"**这条 query 需要的证据被看到多少**"：

    V_q(t) = mean_{u in U(q)} visibility_ratio(u, t)

其中 U(q) 是 query 审计映射出的物体单位（ScanNet 标签），
visibility_ratio 来自每个实例在当前观测里的可见体素比例（同标签多实例取均值）。

三项产出：
1. 每 query × 每 stage 的 V_q 表（覆盖率 100%，无需新数据）；
2. **同一 stage（≈同全局覆盖率）内按 V_q 中位数分组**，比较真实轨迹 partial 的 R@1，
   并额外限定"完整场景能对"的 query，排除"这组场景本来就更容易"的混淆；
3. 嵌套 logistic 回归：全局覆盖率 vs V_q vs 歧义（与 RQ2 同口径可比），
   看加入 V_q 后 Δpseudo-R² 与系数是否显著。

用法：python scripts/query_evidence_coverage.py
产出：outputs/tables/query_evidence_coverage.json/.csv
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
sys.path.insert(0, str(ROOT / "src"))
from t3sr.conditions import stage_key  # noqa: E402

OUT = ROOT / "outputs" / "tables"
CAPTIONS = 10
STAGES = [(20, "stage20"), (40, "stage40"), (60, "stage60"), (80, "stage80"),
          (100, "final")]
SEED = 20261010
BOOT = 300


def load_visibility() -> dict:
    """(scene, coverage%, label) -> 该标签所有实例的平均 visibility_ratio。"""
    acc = collections.defaultdict(list)
    with (OUT / "partial_instance_visibility_main.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cov = int(round(float(r["target_absolute_coverage"]) * 100))
            acc[(r["scene_id"], cov, r["label"])].append(float(r["visibility_ratio"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main() -> None:
    vis = load_visibility()
    audit = list(csv.DictReader((OUT / "query_mapping_audit.csv").open(encoding="utf-8")))
    usable = {int(r["query_id"]): r for r in audit
              if r["all_mapped_units_present_in_gt"] == "1"}
    print(f"usable query: {len(usable)}")

    rows = []
    per_query = {}
    for tag, dumpname in (("v3b", "dump_unified_v3b.npz"),
                          ("bpartial_a", "dump_unified_bpartial_a.npz")):
        d = np.load(ROOT / "outputs" / "distill" / dumpname, allow_pickle=True)
        gallery = [str(s) for s in d["gallery_scenes"]]
        rf = np.asarray(d["ranks_full"], float)
        qf = np.asarray(d["queries_full"], dtype=int)
        idx_f = {int(q): i for i, q in enumerate(qf)}

        samples = []
        for cov, st in STAGES:
            dkey = stage_key(d, st)
            qs = np.asarray(d[f"queries_{dkey}"], dtype=int)
            rs = np.asarray(d[f"ranks_{dkey}"], float)
            idx_s = {int(q): i for i, q in enumerate(qs)}
            for q, row in usable.items():
                if q not in idx_s:
                    continue
                scene = row["scene_id"]
                units = [u for u in row["mapped_units"].split("|") if u]
                vals = [vis[(scene, cov, u)] for u in units
                        if (scene, cov, u) in vis]
                if not vals:
                    continue
                vq = float(np.mean(vals))
                samples.append({
                    "model": tag, "query_id": q, "scene": scene, "stage": st,
                    "cov": cov / 100.0, "vq": vq,
                    "wrong": int(rs[idx_s[q]] >= 1),
                    "full_wrong": int(rf[idx_f[q]] >= 1),
                    "M": int(row["M"]),
                    "c_ann": float(np.log1p(float(row["candidate_count_20"]))),
                    "d_pct": float(row["D_pct_train"]),
                })
                per_query.setdefault((tag, st), []).append(vq)
        rows.append((tag, samples))
        print(f"[{tag}] 样本 {len(samples)}")

    out = {}
    csv_rows = []
    for tag, samples in rows:
        scenes = sorted({s["scene"] for s in samples})
        grp_idx = collections.defaultdict(list)
        for i, s in enumerate(samples):
            grp_idx[s["scene"]].append(i)
        rng = np.random.default_rng(SEED)

        # ---- (2) 同 stage 内按 V_q 中位数分组 ----
        strat = {}
        for cov, st in STAGES:
            sub = [i for i, s in enumerate(samples) if s["stage"] == st]
            if len(sub) < 30:
                continue
            med = float(np.median([samples[i]["vq"] for i in sub]))
            hi = [i for i in sub if samples[i]["vq"] > med]
            lo = [i for i in sub if samples[i]["vq"] <= med]
            entry = {}
            for name, ids in (("high", hi), ("low", lo)):
                r1 = 100 * float(np.mean([1 - samples[i]["wrong"] for i in ids]))
                # 限定"完整场景能对"的 query：排除场景难度混淆
                ids_fc = [i for i in ids if samples[i]["full_wrong"] == 0]
                r1_fc = (100 * float(np.mean([1 - samples[i]["wrong"] for i in ids_fc]))
                         if ids_fc else float("nan"))
                entry[name] = {"n": len(ids), "r1": r1,
                               "n_full_correct": len(ids_fc), "r1_full_correct": r1_fc}
            # scene-cluster bootstrap：高 − 低
            diffs, diffs_fc = [], []
            for _ in range(BOOT):
                pick = rng.integers(0, len(scenes), len(scenes))
                ids = np.concatenate([np.array(grp_idx[scenes[j]]) for j in pick])
                sel_hi = np.intersect1d(ids, np.array(hi))
                sel_lo = np.intersect1d(ids, np.array(lo))
                if len(sel_hi) and len(sel_lo):
                    diffs.append(100 * (np.mean([1 - samples[i]["wrong"] for i in sel_hi])
                                        - np.mean([1 - samples[i]["wrong"] for i in sel_lo])))
                hi_fc = np.intersect1d(ids, np.array([i for i in hi if samples[i]["full_wrong"] == 0]))
                lo_fc = np.intersect1d(ids, np.array([i for i in lo if samples[i]["full_wrong"] == 0]))
                if len(hi_fc) and len(lo_fc):
                    diffs_fc.append(100 * (np.mean([1 - samples[i]["wrong"] for i in hi_fc])
                                           - np.mean([1 - samples[i]["wrong"] for i in lo_fc])))
            lo_ci, hi_ci = np.percentile(diffs, [2.5, 97.5])
            lo_fc, hi_fc = (np.percentile(diffs_fc, [2.5, 97.5]) if diffs_fc
                            else (np.nan, np.nan))
            strat[st] = {"median_vq": med, "high": entry["high"], "low": entry["low"],
                         "delta_r1": float(entry["high"]["r1"] - entry["low"]["r1"]),
                         "delta_ci95": [float(lo_ci), float(hi_ci)],
                         "delta_r1_full_correct": float(entry["high"]["r1_full_correct"]
                                                        - entry["low"]["r1_full_correct"]),
                         "delta_full_correct_ci95": [float(lo_fc), float(hi_fc)]}
            csv_rows.append([tag, st, f"{med:.3f}", f"{entry['low']['r1']:.2f}",
                             f"{entry['high']['r1']:.2f}", f"{strat[st]['delta_r1']:+.2f}",
                             f"[{lo_ci:+.2f},{hi_ci:+.2f}]",
                             f"{strat[st]['delta_r1_full_correct']:+.2f}",
                             f"[{lo_fc:+.2f},{hi_fc:+.2f}]"])
        out[f"{tag}_stratified"] = strat

        # ---- (3) 嵌套回归 ----
        X_raw = np.array([[s["cov"], s["vq"], s["M"], s["c_ann"], s["d_pct"]]
                          for s in samples], float)
        X_raw[:, 2] = np.log1p(X_raw[:, 2])
        mu, sd = X_raw.mean(0), X_raw.std(0) + 1e-9
        X = (X_raw - mu) / sd
        y = np.array([s["wrong"] for s in samples], int)
        sc = np.array([s["scene"] for s in samples])
        blocks = [("cov", [0]), ("+V_q", [0, 1]), ("+length+ambiguity", [0, 1, 2, 3, 4])]

        def fit_block(idx_rows, cols, need_coef=False):
            from sklearn.linear_model import LogisticRegression
            clf = LogisticRegression(max_iter=3000, C=0.5).fit(X[idx_rows][:, cols], y[idx_rows])
            from sklearn.metrics import log_loss
            p = clf.predict_proba(X[idx_rows][:, cols])[:, 1]
            base = y[idx_rows].mean()
            ll = log_loss(y[idx_rows], p, labels=[0, 1])
            ll0 = log_loss(y[idx_rows], np.full(len(idx_rows), base), labels=[0, 1])
            r2 = 1 - ll / ll0
            return (r2, clf.coef_[0].copy()) if need_coef else r2

        all_rows = np.arange(len(samples))
        r2s = [fit_block(all_rows, cols) for _, cols in blocks]
        incr = [r2s[0], r2s[1] - r2s[0], r2s[2] - r2s[1]]
        coef_full = fit_block(all_rows, blocks[-1][1], need_coef=True)[1]
        rng2 = np.random.default_rng(SEED)
        boot_inc = {"cov": [], "+V_q": [], "+length+ambiguity": []}
        boot_coef = collections.defaultdict(list)
        for _ in range(BOOT):
            pick = rng2.integers(0, len(scenes), len(scenes))
            ids = np.concatenate([np.array(grp_idx[scenes[j]]) for j in pick])
            rr = [fit_block(ids, cols) for _, cols in blocks]
            boot_inc["cov"].append(rr[0])
            boot_inc["+V_q"].append(rr[1] - rr[0])
            boot_inc["+length+ambiguity"].append(rr[2] - rr[1])
            c = fit_block(ids, blocks[-1][1], need_coef=True)[1]
            for cname, v in zip(["coverage", "V_q", "log1p_M", "log1p_c_ann", "d_pct"], c):
                boot_coef[cname].append(float(v))
        out[f"{tag}_regression"] = {
            "n_samples": len(samples), "base_error_rate": float(y.mean()),
            "blocks": [{"block": nm, "delta_pseudo_r2": float(incr[i]),
                        "delta_ci95": [float(np.percentile(boot_inc[nm], 2.5)),
                                       float(np.percentile(boot_inc[nm], 97.5))]}
                       for i, (nm, _) in enumerate(blocks)],
            "coefs": {k: float(v) for k, v in zip(
                ["coverage", "V_q", "log1p_M", "log1p_c_ann", "d_pct"], coef_full)},
            "coef_ci95": {k: [float(np.percentile(boot_coef[k], 2.5)),
                              float(np.percentile(boot_coef[k], 97.5))] for k in boot_coef},
        }
        for k, v in out[f"{tag}_regression"]["coefs"].items():
            ci = out[f"{tag}_regression"]["coef_ci95"][k]
            print(f"  [{tag}] coef {k:12s} {v:+.3f} [{ci[0]:+.2f},{ci[1]:+.2f}] "
                  f"{'SIG' if (ci[0] > 0 or ci[1] < 0) else 'n.s.'}")

    (OUT / "query_evidence_coverage.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with (OUT / "query_evidence_coverage.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "stage", "median_Vq", "R1_low_Vq", "R1_high_Vq", "delta",
                    "delta_ci95", "delta_full_correct_only", "delta_fc_ci95"])
        w.writerows(csv_rows)
    print(f"写入 {OUT / 'query_evidence_coverage.json'} / .csv")


if __name__ == "__main__":
    main()
