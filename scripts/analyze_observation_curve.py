"""分析 `build_retrieval_dump.py` 的产出：观测曲线 + 条件风险 + error-first audit。

任务（研究计划的"生死实验 1/2"）：
1. **Performance–Observation Curve**：`full` / `stageXX`(轨迹观测) / `cleanXX`(同区域干净点)
   / `randXX`(同覆盖率随机区域) 四组条件的 R@K 随覆盖率变化；
2. **Conditional Risk**：按置信度（top-1 相似度 / top1-top2 margin / 负熵）做选择性预测，
   报告 Risk@50、Risk@70 与 AURC，看每个 stage 的"可信度"；
3. **Error-first audit**：找出"完整观测能对、部分观测错"的 query，与它们的标注侧元数据
   （$M$、$|C_{\\rm ann}|$、$D_{\\rm abs}$）对照，并检查"假自信"（错但高置信）比例。

用法：
    python scripts/analyze_observation_curve.py --dump outputs/distill/dump_v3b.npz \
      --audit outputs/tables/query_mapping_audit.csv --out-dir outputs/tables
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t3sr.conditions import confs, draw_keys, hits, stage_key  # noqa: E402

CAPTIONS_PER_SCENE = 10


def condition_plan(d) -> list[tuple[str, object]]:
    """(落盘名, dump 条件)。散点/连续对照按 5 抽取均值；旧 dump 的 rand 自动回退。"""
    plan: list[tuple[str, object]] = [("full", "full")]
    for st in ("20", "40", "60", "80", "final"):
        plan.append((f"stage{st}", stage_key(d, st)))
        if f"ranks_clean{st}" in d:
            plan.append((f"clean{st}", f"clean{st}"))
        scat = draw_keys(d, "scat", st)
        if scat:
            plan.append((f"scat{st}", scat))
        contig = draw_keys(d, "contig", st)
        if contig:
            plan.append((f"contig{st}", contig))
    return plan


def load_dump(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def aurc(err: np.ndarray, conf: np.ndarray) -> float:
    """Area under the risk–coverage curve（按置信度降序选择）。"""
    order = np.argsort(-conf, kind="stable")
    cum_err = np.cumsum(err[order]) / (np.arange(len(order)) + 1)
    return float(cum_err.mean())


def risk_at(err: np.ndarray, conf: np.ndarray, coverage: float) -> float:
    order = np.argsort(-conf, kind="stable")
    k = max(1, int(round(coverage * len(order))))
    return float(err[order][:k].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--audit", default=str(ROOT / "outputs" / "tables" / "query_mapping_audit.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "tables"))
    ap.add_argument("--tag", default="", help="输出文件名前缀（例如模型名），避免多次运行互相覆盖")
    args = ap.parse_args()

    d = load_dump(Path(args.dump))
    gallery = [str(s) for s in d["gallery_scenes"]]
    plan = condition_plan(d)

    def metrics(cond) -> dict:
        """R@K 与中位名次；多抽次条件按抽次取均值（名次不能平均，故先取均值再取中位）。"""
        keys = [cond] if isinstance(cond, str) else list(cond)
        qids = np.asarray(d[f"queries_{keys[0]}"], dtype=int)
        stack = []
        for k in keys:
            r = np.asarray(d[f"ranks_{k}"], dtype=float)
            q = np.asarray(d[f"queries_{k}"], dtype=int)
            if not np.array_equal(q, qids):
                pos = {int(x): i for i, x in enumerate(q)}
                r = r[[pos[int(x)] for x in qids]]
            stack.append(r)
        R = np.stack(stack)
        return {"n_query": int(len(qids)),
                "R@1": 100 * float((R < 1).mean()),
                "R@5": 100 * float((R < 5).mean()),
                "R@10": 100 * float((R < 10).mean()),
                "median_rank": float(np.median(R.mean(0)) + 1)}

    # ---------- 1. 曲线 ----------
    rows = []
    for name, cond in plan:
        rows.append({"condition": name, **metrics(cond)})
    prefix = f"{args.tag}_" if args.tag else ""
    out_curve = Path(args.out_dir) / f"{prefix}observation_curve.csv"
    out_curve.parent.mkdir(parents=True, exist_ok=True)
    with out_curve.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"{'条件':12s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s} {'中位名次':>8s}")
    for r in rows:
        print(f"{r['condition']:12s} {r['R@1']:6.1f} {r['R@5']:6.1f} {r['R@10']:6.1f} "
              f"{r['median_rank']:8.0f}")
    print(f"\n→ {out_curve}")

    # ---------- 2. 条件风险 ----------
    risk_rows = []
    for name, cond in plan:
        err = 1.0 - hits(d, cond)                 # 多抽次取命中率均值
        confs_all = [("top1_sim", confs(d, cond))]
        keys = [cond] if isinstance(cond, str) else list(cond)
        if all(f"margin_{k}" in d for k in keys):
            confs_all.append(("margin", np.mean(
                [np.asarray(d[f"margin_{k}"], float) for k in keys], axis=0)))
        if all(f"entropy_{k}" in d for k in keys):
            confs_all.append(("neg_entropy", -np.mean(
                [np.asarray(d[f"entropy_{k}"], float) for k in keys], axis=0)))
        for cname, conf in confs_all:
            risk_rows.append({"condition": name, "confidence": cname,
                              "Risk@50": 100 * risk_at(err, conf, 0.5),
                              "Risk@70": 100 * risk_at(err, conf, 0.7),
                              "AURC": 100 * aurc(err, conf)})
    out_risk = Path(args.out_dir) / f"{prefix}conditional_risk.csv"
    with out_risk.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(risk_rows[0].keys()))
        w.writeheader(); w.writerows(risk_rows)
    print(f"→ {out_risk}")
    print(f"\n{'条件':12s} {'置信度':12s} {'Risk@50':>8s} {'Risk@70':>8s} {'AURC':>7s}")
    for r in risk_rows:
        if r["confidence"] == "top1_sim":
            print(f"{r['condition']:12s} {r['confidence']:12s} {r['Risk@50']:8.1f} "
                  f"{r['Risk@70']:8.1f} {r['AURC']:7.1f}")

    # ---------- 3. error-first audit ----------
    ref = "full"
    q_ref = d[f"queries_{ref}"]
    err_ref = (d[f"ranks_{ref}"] >= 1)
    audit_rows = []
    for nm, c in [(n, c) for n, c in plan if n.startswith("stage")]:
        q = d[f"queries_{c}"]
        idx = {int(x): i for i, x in enumerate(q)}
        common = [int(x) for x in q_ref if int(x) in idx]
        ref_pos = {int(x): i for i, x in enumerate(q_ref)}
        e_ref = np.array([err_ref[ref_pos[x]] for x in common])
        e_now = np.array([d[f"ranks_{c}"][idx[x]] >= 1 for x in common])
        degraded = (~e_ref) & e_now          # 完整能对、部分观测错
        survived = (~e_ref) & (~e_now)
        audit_rows.append({"condition": nm, "n_common": len(common),
                           "full_correct": int((~e_ref).sum()),
                           "degraded_failures": int(degraded.sum()),
                           "degradation_rate_pct": 100 * float(degraded.sum()) / max((~e_ref).sum(), 1),
                           "survivors": int(survived.sum()),
                           "false_conf_top1_mean_degraded": float(d[f"top1_{c}"][np.array(
                               [idx[x] for x in common])][degraded].mean()) if degraded.any() else float("nan"),
                           "false_conf_top1_mean_survived": float(d[f"top1_{c}"][np.array(
                               [idx[x] for x in common])][survived].mean()) if survived.any() else float("nan")})
    out_audit = Path(args.out_dir) / f"{prefix}error_first_audit.csv"
    with out_audit.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audit_rows[0].keys()))
        w.writeheader(); w.writerows(audit_rows)
    print(f"\n→ {out_audit}")
    print(f"\n{'条件':10s} {'共同query':>8s} {'完整能对':>8s} {'部分退化错':>10s} {'退化率%':>8s} "
          f"{'错但top1均值':>12s} {'对且top1均值':>12s}")
    for r in audit_rows:
        print(f"{r['condition']:10s} {r['n_common']:8d} {r['full_correct']:8d} "
              f"{r['degraded_failures']:10d} {r['degradation_rate_pct']:8.1f} "
              f"{r['false_conf_top1_mean_degraded']:12.3f} {r['false_conf_top1_mean_survived']:12.3f}")

    # ---------- 4. 与标注侧元数据关联（M / |C_ann| / D_abs）----------
    audit_path = Path(args.audit)
    if audit_path.exists():
        meta: dict[tuple[str, str], dict] = {}
        for row in csv.DictReader(audit_path.open(encoding="utf-8")):
            meta[(row["scene_id"], row["description"][:80])] = row
        # 需要 description：从 SceneDepict 文本里按 gallery×10 恢复
        caps_by_scene: dict[str, list[str]] = {}
        for split in ("train", "val"):
            data = json.loads((ROOT / "data" / "scenedepict" /
                               f"3D_Text_Retrv_{split}_final_sorted.json").read_text(encoding="utf-8"))
            for i in range(0, len(data), CAPTIONS_PER_SCENE):
                caps_by_scene[data[i]["scene_id"]] = [x["description"] for x in
                                                      data[i:i + CAPTIONS_PER_SCENE]]
        joined = []
        for nm, c in [(n, c) for n, c in plan if n.startswith("stage")]:
            q = d[f"queries_{c}"]
            ranks = d[f"ranks_{c}"]
            for pos, qi in enumerate(q):
                gi, j = int(qi) // CAPTIONS_PER_SCENE, int(qi) % CAPTIONS_PER_SCENE
                scene = gallery[gi]
                desc = caps_by_scene[scene][j]
                m = meta.get((scene, desc[:80]))
                if m is None:
                    continue
                joined.append({"condition": nm, "scene_id": scene, "query_pos": int(qi),
                               "correct": int(ranks[pos] < 1), "M": m["M"],
                               "C_ann": m["candidate_count_20"], "D_abs": m["D_abs_20"],
                               "usable": m["all_mapped_units_present_in_gt"]})
        out_join = Path(args.out_dir) / f"{prefix}error_audit_with_meta.csv"
        with out_join.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(joined[0].keys()))
            w.writeheader(); w.writerows(joined)
        print(f"\n→ {out_join}（{len(joined)} 行；可与 M / |C_ann| / D_abs 做分组统计）")


if __name__ == "__main__":
    main()
