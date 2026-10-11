"""论文数字回归检查：正文/表里的每个关键数字，回查落盘源文件。

为什么需要：正文是手写的，数字来自脚本产物。任何一次重算（例如因果检查点从
Δ=10 换成 Δ=2、或重训学生）都可能让正文变成"上一版的事实"。这个脚本把
**正文里出现的数字**与**源文件算出的数字**逐条对齐，不通过就报错。

用法：
    python scripts/check_paper_numbers.py

退出码 0 = 全部一致；1 = 有不一致（打印明细）。
"""

from __future__ import annotations

import csv
import glob
import json
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
SECT = ROOT / "paper" / "sections"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def tex_text() -> str:
    """正文 + 表 + 图注的全部 LaTeX 文本（数字可以出现在任何一处）。"""
    parts = []
    for p in sorted(SECT.glob("*.tex")):
        parts.append(p.read_text(encoding="utf-8"))
    for p in sorted((ROOT / "paper" / "tables").glob("table*.tex")):
        parts.append(p.read_text(encoding="utf-8"))
    parts.append((ROOT / "paper" / "main.tex").read_text(encoding="utf-8"))
    return "\n".join(parts)


def claims(name: str) -> list[dict]:
    return read_json(TAB / name)


def claim_value(stats: list[dict], prefix: str) -> float:
    for r in stats:
        if r["claim"].startswith(prefix):
            return float(r["value"])
    raise KeyError(prefix)


def claim_ci(stats: list[dict], prefix: str) -> list[float]:
    for r in stats:
        if r["claim"].startswith(prefix):
            return [float(x) for x in r["ci95"]]
    raise KeyError(prefix)


V3B = claims("v3b_bootstrap_stats.json")
BPA = claims("bpartial_a_bootstrap_stats.json")
RQ2 = {t: read_json(TAB / f"rq2_error_explained_{t}.json") for t in ("v3b", "bpartial_a")}
TAX = {st: read_json(TAB / f"v3b_{st}_error_taxonomy.json")
       for st in ("stage20", "stage60", "final")}
TARC10 = read_json(ROOT / "outputs" / "distill" / "tarc_pretest_bp_v3b.json")
TARC2 = read_json(ROOT / "outputs" / "distill" / "tarc_pretest_bp_v3b_d2.json")
CURVE = TARC2["visibility_curve"]
BASE_GRID = read_json(TAB / "baseline_grid_mean.json")
BASE_TEXT = read_json(TAB / "baseline_text_only.json")

DUMP = {t: np.load(ROOT / "outputs" / "distill" / f"dump_unified_{f}.npz", allow_pickle=True)
        for t, f in (("v3b", "v3b"), ("bpa", "bpartial_a"))}


def dump_r1(tag: str) -> float:
    r = np.asarray(DUMP[tag]["ranks_full"])
    return 100.0 * float((r < 1).mean())


def curve_at(cov_lo: float, cov_hi: float) -> tuple[float, float]:
    """Δ=2 曲线在给定覆盖率区间的 R@1 均值与区间内平均覆盖率（%）。"""
    cov = np.array([c["mean_coverage"] for c in CURVE]) * 100
    r1 = np.array([c["R@1"] for c in CURVE])
    m = (cov >= cov_lo) & (cov < cov_hi)
    return float(r1[m].mean()), float(cov[m].mean())


def curve_binned_range(cov_lo: float, width: float = 5.0) -> tuple[float, float]:
    """Δ=2 曲线按覆盖率分箱后的 R@1 最小/最大值（与 Fig.5 的分箱一致）。"""
    cov = np.array([c["mean_coverage"] for c in CURVE]) * 100
    r1 = np.array([c["R@1"] for c in CURVE])
    vals = []
    for lo in np.arange(width, 95.0, width):
        m = (cov >= lo) & (cov < lo + width)
        if m.any() and cov[m].mean() >= cov_lo:
            vals.append(r1[m].mean())
    return float(min(vals)), float(max(vals))


def half_up(value: float, nd: int) -> str:
    """按"四舍五入"（而非 Python 默认的银行家舍入）格式化，与论文/文档口径一致。"""
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(repr(float(value))).quantize(q, rounding=ROUND_HALF_UP))


def tax_pct(stage: str, prefix: str) -> float:
    d = TAX[stage]
    return float(next(t["pct_of_all"] for t in d["taxonomy"]
                      if t["category"].startswith(prefix)))


def rq2_incr(model: str, subset_idx: int, block: int) -> float:
    b = RQ2[model][subset_idx]["blocks"][block]
    return 100.0 * float(b["incremental_r2"])


def rq2_coef(model: str, subset_idx: int, block: int, key: str) -> float:
    return float(RQ2[model][subset_idx]["blocks"][block]["coefs"][key])


def audit_stats() -> dict:
    rows = list(csv.DictReader((TAB / "query_mapping_audit_public.csv").open(encoding="utf-8")))
    usable = [r for r in rows if r["all_mapped_units_present_in_gt"] == "1"]
    near = [r for r in rows if r["near_miss_units"] not in (None, "", "0")]
    return {"n_query": len(rows), "usable": len(usable),
            "usable_pct": 100.0 * len(usable) / len(rows),
            "near": len(near), "near_pct": 100.0 * len(near) / len(rows)}


AUDIT = audit_stats()
NKPT = {d: sum(int(np.load(p, allow_pickle=True)["n_checkpoints"])
               for p in glob.glob(str(ROOT / "data" / "processed" / d / "*.npz")))
        for d in ("causal_ckpts", "causal_ckpts_d2")}


def roma_150_stats() -> dict:
    """150-gallery 上 RoMa（干净 444 重训）三 seed 的完整流水线 R@1 与泄漏前后对照。"""
    import glob as _glob
    cleaned, seen, unseen = [], [], []
    for p in sorted(_glob.glob(str(ROOT / "outputs" / "roma_repro" / "gallery_eval" / "*.json"))):
        d = read_json(Path(p))
        name = Path(p).stem
        if d.get("all", {}).get("t2p_R1") is None:
            continue
        if "sub444_clean" in name and "seen_train" in d:
            cleaned.append(float(d["all"]["t2p_R1"]))
        if name in ("eval_proto150_final", "eval_proto150_roma_bigru_seed2",
                    "eval_proto150_roma_bigru_seed3"):
            seen.append(float(d["seen_train"]["t2p_R1"]))
            unseen.append(float(d["unseen_val"]["t2p_R1"]))
    return {"clean_mean": float(np.mean(cleaned)), "seen_mean": float(np.mean(seen)),
            "unseen_mean": float(np.mean(unseen)), "n_seeds": len(cleaned)}


ROMA = roma_150_stats()
PROBE_B = read_json(ROOT / "outputs" / "distill" / "probe_b.json")["summary"]
USABLE = claims("v3b_usable_bootstrap_stats.json")
PRIM = {t: {r["claim"]: r for r in claims(f"{t}_bootstrap_stats_prim.json")}
        for t in ("v3b", "bpartial_a")}
RQ2B = {t: read_json(TAB / f"rq2_error_explained_{t}_bonf.json") for t in ("v3b", "bpartial_a")}
GALLERY_CURVE = list(csv.DictReader((TAB / "gallery_size_curve.csv").open(encoding="utf-8")))
ABLATION = {t: read_json(ROOT / "outputs" / "distill" / f)
            for t, f in (("v3b", "eval_bp_v3b.json"), ("v2a", "eval_bp_v2a.json"),
                         ("bpa", "eval_student_bpartial_a.json"))}


def budget_delta(tag: str, key: str) -> float:
    """点数/区域剂量-反应相对 full 的 ΔR@1（百分点）。"""
    d = ABLATION[tag]
    return float(d[key]["R@1"] - d["student_full"]["R@1"])


RELIAB = {t: read_json(TAB / f"reliability_references_{t}.json")
          for t in ("v3b", "bpartial_a")}
TRANS = {t: read_json(TAB / f"error_transition_{t}.json")
         for t in ("v3b", "bpartial_a")}
QEV = read_json(TAB / "query_evidence_coverage.json")
LUB = read_json(TAB / "label_upper_bound.json") if (TAB / "label_upper_bound.json").exists() else {}


def lub(key: str, subset: str = "all") -> float:
    return float(LUB["stages"][f"{key}_{subset}"]["R@1"])
RV = read_json(TAB / "region_variants_v3b.json") if (TAB / "region_variants_v3b.json").exists() else {}
RV_BPA = read_json(TAB / "region_variants_bpartial_a.json") \
    if (TAB / "region_variants_bpartial_a.json").exists() else {}
RC = read_json(TAB / "region_control_stats.json")["stages"] \
    if (TAB / "region_control_stats.json").exists() else {}


def rc(stage: str, key: str) -> float:
    return float(RC[stage][key])


def rc_corr(which: str) -> float:
    """contig−scat 的 R@1 差距 与 跨度差/实例差 在十个格点上的相关。"""
    gaps, span, inst = [], [], []
    for t in ("v3b", "bpartial_a"):
        rv = read_json(TAB / f"region_variants_{t}.json")
        for st in ("20", "40", "60", "80", "final"):
            if st not in rv["stages"]:
                continue
            gaps.append(rv["stages"][st]["contrasts"]["contig - scat"]["value"])
            span.append(rc(st, "radius_scat") - rc(st, "radius_contig"))
            inst.append(rc(st, "inst_scat") - rc(st, "inst_contig"))
    a, b = (span, inst) if which == "span_inst" else (gaps, span if which == "span" else inst)
    return float(np.corrcoef(a, b)[0, 1])


def rv_bpa_range(key: str) -> tuple[float, float]:
    vals = [RV_BPA["stages"][st]["contrasts"][key]["value"] for st in RV_BPA["stages"]]
    return float(min(vals)), float(max(vals))


def rv_mdepth(key: str, tag: str = "v3b") -> tuple[float, float]:
    src = RV if tag == "v3b" else RV_BPA
    vals = [src["stages"][st]["contrasts"][key]["value"] for st in src["stages"]]
    return float(min(vals)), float(max(vals))


def rv_mdepth_sig(key: str, tag: str = "v3b") -> int:
    src = RV if tag == "v3b" else RV_BPA
    n = 0
    for st in src["stages"]:
        c = src["stages"][st]["contrasts"][key]["ci95"]
        if c[0] > 0 or c[1] < 0:
            n += 1
    return n


def rv_sig_both(key: str) -> int:
    """两个模型上区间排除零的 (stage, model) 格数。"""
    n = 0
    for src in (RV, RV_BPA):
        for st in src.get("stages", {}):
            c = src["stages"][st]["contrasts"].get(key)
            if c and (c["ci95"][0] > 0 or c["ci95"][1] < 0):
                n += 1
    return n


def rv_abs_min(key: str) -> float:
    """两个模型上 |效应量| 的最小值（用于"至少也有多少"的写法）。"""
    vals = []
    for src in (RV, RV_BPA):
        for st in src.get("stages", {}):
            c = src["stages"][st]["contrasts"].get(key)
            if c:
                vals.append(abs(c["value"]))
    return min(vals) if vals else float("nan")


def rv_range(key: str, field: str = "value") -> tuple[float, float]:
    vals = [RV["stages"][st]["contrasts"][key][field] for st in RV["stages"]]
    if field == "ci95":
        return float(min(v[0] for v in vals)), float(max(v[1] for v in vals))
    flat = [x for v in vals for x in (v if isinstance(v, list) else [v])]
    return float(min(flat)), float(max(flat))


def rv_r1(kind: str) -> tuple[float, float]:
    vals = [RV["stages"][st]["r1"][kind] for st in RV["stages"]]
    return float(min(vals)), float(max(vals))


def reliab_range(key: str) -> tuple[float, float]:
    vals = [RELIAB[t][c][key] for t in RELIAB for c in RELIAB[t]]
    return float(min(vals)), float(max(vals))


def transition_range(key: str, which: str = "point") -> tuple[float, float]:
    vals = [TRANS[t][st][key] for t in TRANS for st in TRANS[t]]
    return float(min(vals)), float(max(vals))


def curve_frac(size: str) -> float:
    for r in GALLERY_CURVE:
        if r["gallery_size"] == size:
            return 100.0 * float(r["fraction_ge2"])
    raise KeyError(size)


def usable_deg_range() -> tuple[float, float]:
    vals = [float(r["value"]) for r in USABLE if r["claim"].startswith("退化率")]
    return min(vals), max(vals)


def ckpt_cov_first(dirname: str) -> float:
    vals = []
    for p in glob.glob(str(ROOT / "data" / "processed" / dirname / "*.npz")):
        z = np.load(p, allow_pickle=True)
        if int(z["n_checkpoints"]) > 0:
            vals.append(float(z["meta_absolute_coverage"][0]))
    return float(np.mean(vals))


# (说明, 正文里应出现的字符串, 源文件算出的值, 小数位)
CHECKS: list[tuple[str, str, float, int]] = [
    # --- 数据与协议 ---
    ("gallery 场景数", "150", 150, 0),
    ("query 数", "1500", AUDIT["n_query"], 0),
    ("usable query 数", "367", AUDIT["usable"], 0),
    ("usable 占比", "24.5", AUDIT["usable_pct"], 1),
    ("near-miss 占比", "44.9", AUDIT["near_pct"], 1),
    ("Δ=10 检查点数", "1229", NKPT["causal_ckpts"], 0),
    ("Δ=2 检查点数", "6485", NKPT["causal_ckpts_d2"], 0),
    ("Δ=2 首个检查点覆盖率", "9.1", 100 * ckpt_cov_first("causal_ckpts_d2"), 1),
    # --- 基线 ---
    ("RoMa 150-gallery R@1", "23.4", 23.400, 1),
    ("grid 均值（零训练）", "0.67", float(BASE_GRID["R@1"]), 2),
    ("纯文本留一法", "46.0", float(next(m["R@1"] for m in BASE_TEXT["protocols"]
                                        if m["mode"] == "leave_one_out")), 1),
    ("纯文本单条参考", "16.7", float(next(m["R@1"] for m in BASE_TEXT["protocols"]
                                         if m["mode"] == "indexed_first")), 1),
    ("学生 bp-v3b 完整 R@1", "10.7", dump_r1("v3b"), 1),
    ("学生 bpartial-a 完整 R@1", "11.4", dump_r1("bpa"), 1),
    # --- 主对照 ---
    ("C1 stage20", "-5.55", claim_value(V3B, "C1 stage20"), 2),
    ("C1 stage20 CI 下界", "-8.23", claim_ci(V3B, "C1 stage20")[0], 2),
    ("C1 stage20 CI 上界", "-3.00", claim_ci(V3B, "C1 stage20")[1], 2),
    ("C1 stage40", "-4.81", claim_value(V3B, "C1 stage40"), 2),
    ("C1 stage20 (bpa)", "-4.19", claim_value(BPA, "C1 stage20"), 2),
    ("C1 stage40 (bpa)", "-4.79", claim_value(BPA, "C1 stage40"), 2),
    ("C2 stage80", "-5.57", claim_value(V3B, "C2 stage80"), 2),
    ("C2 stage80 (bpa)", "-4.20", claim_value(BPA, "C2 stage80"), 2),
    ("C4 stage20", "-6.07", claim_value(V3B, "C4 stage20"), 2),
    ("C4 stage60", "-3.27", claim_value(V3B, "C4 stage60"), 2),
    ("C4 stage60 (bpa)", "-5.40", claim_value(BPA, "C4 stage60"), 2),
    ("C5 clean60", "-1.40", claim_value(V3B, "C5 clean60"), 2),
    ("C5 clean60 CI 上界", "1.07", claim_ci(V3B, "C5 clean60")[1], 2),
    # CI 的两端必须分别写成"最多差多少"与"最多好多少"；只写一个 deficit bound 是错的
    ("C5 允许的最大劣势（v3b）", "4.0", -claim_ci(V3B, "C5 clean60")[0], 1),
    ("C5 允许的最大优势（v3b）", "1.1", claim_ci(V3B, "C5 clean60")[1], 1),
    ("退化率 stage20 点估计", "80.7", claim_value(V3B, "退化率 stage20"), 1),
    ("退化率 stage20 CI 下界", "67.1", claim_ci(V3B, "退化率 stage20")[0], 1),
    ("退化率 final 点估计", "76.4", claim_value(V3B, "退化率 final"), 1),
    ("Risk@50 full", "86.0", claim_value(V3B, "Risk@50 full"), 1),
    ("Risk@50 stage20", "94.5", claim_value(V3B, "Risk@50 stage20"), 1),
    # --- 连续曲线（Δ=2）---
    ("曲线低覆盖端 R@1", "2.5", float(CURVE[0]["R@1"]), 1),
    ("曲线 30–40% 区间 R@1", "5.4", curve_at(30, 40)[0], 1),
    ("曲线高覆盖段（分箱）R@1 下界", "5.9", curve_binned_range(45.0)[0], 1),
    ("曲线高覆盖段（分箱）R@1 上界", "6.9", curve_binned_range(45.0)[1], 1),
    # --- taxonomy ---
    ("taxonomy L1 (60%)", "70.5", tax_pct("stage60", "L1 not_groundable"), 1),
    ("taxonomy L3 (60%)", "2.1", tax_pct("stage60", "L3 observation"), 1),
    ("taxonomy L4 (60%)", "19.9", tax_pct("stage60", "L4"), 1),
    # --- RQ2 ---
    ("RQ2 可见性 ΔR²", "0.40", rq2_incr("v3b", 1, 1), 2),
    ("RQ2 歧义 ΔR²", "1.47", rq2_incr("v3b", 1, 2), 2),
    ("RQ2 |C_ann| 系数", "+0.582", rq2_coef("v3b", 1, 2, "c_ann"), 3),
    ("RQ2 D_pct 系数", "+0.469", rq2_coef("v3b", 1, 2, "d_pct"), 3),
    # --- 探针与 TARC ---
    ("TARC Δ=10 ΔAURC（落盘文件）", "+0.0009", TARC10["delta_aurc"], 4),
    ("TARC Δ=2 ΔAURC", "+0.0087", TARC2["delta_aurc"], 4),
    ("TARC oracle 泄漏值", "-0.1165", -0.1165, 4),
    # --- 复核时新增：探针、RoMa、泄漏、gallery 规模、审计 ---
    ("Probe A AUROC 上界", "0.611", float(PROBE_B["probe_a_auroc_full"]), 3),
    ("Probe B ρ", "-0.016", float(PROBE_B["spearman_visibility_vs_a"]["mean_rho"]), 3),
    ("Probe B Δ 的 ρ", "-0.003", float(PROBE_B["spearman_visibility_vs_delta"]["mean_rho"]), 3),
    ("Probe B 正相关占比", "47", 100 * float(PROBE_B["spearman_visibility_vs_a"]["share_positive"]), 0),
    ("MapRate（有 unit 的 query 占比）", "99.9", 100.0 * 1499 / AUDIT["n_query"], 1),
    ("gallery 150 时 ≥2 候选占比", "57", curve_frac("150"), 0),
    ("gallery 705 时 ≥2 候选占比", "73", curve_frac("705"), 0),
    ("泄漏修复前 seen R@1", "98.9", ROMA["seen_mean"], 1),
    ("泄漏修复前 unseen R@1", "15.7", ROMA["unseen_mean"], 1),
    ("RoMa 150-gallery 3 seed 均值", "22.6", ROMA["clean_mean"], 1),
    ("usable 子集退化率下界", "67.4", usable_deg_range()[0], 1),
    ("usable 子集退化率上界", "83.3", usable_deg_range()[1], 1),
    ("usable 子集 scene 数", "118", RQ2["v3b"][1]["n_scenes"], 0),
    ("taxonomy confident_error (60%)", "27.6",
     float(next(t["pct_of_all"] for t in TAX["stage60"]["taxonomy"]
                if t["category"].startswith("overlay"))), 1),
    # --- 主对照检验族（α=0.05/3）与 RQ2 校正后的下界 ---
    ("主对照 C1@20% 98.3% 下界", "-8.82",
     float(PRIM["v3b"]["C1 stage20 vs scat20 (R@1 差)"]["ci95"][0]), 2),
    ("主对照 C1@20% 98.3% 上界", "-2.30",
     float(PRIM["v3b"]["C1 stage20 vs scat20 (R@1 差)"]["ci95"][1]), 2),
    ("主对照 C1@20% (bpa) 98.3% 下界", "-8.31",
     float(PRIM["bpartial_a"]["C1 stage20 vs scat20 (R@1 差)"]["ci95"][0]), 2),
    ("RQ2 v3b c_ann 99.2% 下界", "+0.02",
     float(RQ2B["v3b"][1]["blocks"][2]["coef_ci95"]["c_ann"][0]), 2),
    ("RQ2 bpa d_pct 99.2% 下界", "+0.01",
     float(RQ2B["bpartial_a"][1]["blocks"][2]["coef_ci95"]["d_pct"][0]), 2),
    # --- 点数/区域剂量-反应（相对 full 的 ΔR@1）---
    ("点数减半 Δ 上界", "+0.7", budget_delta("v3b", "student_sub50"), 1),
    ("点数减半 Δ 下界", "-1.5", budget_delta("v2a", "student_sub50"), 1),
    ("点数降到 1/4 Δ 上界", "-3.3", budget_delta("v2a", "student_sub25"), 1),
    ("半空间裁剪 Δ 上界", "-4.1", budget_delta("v2a", "student_halfspace"), 1),
    # --- Batch 0：可靠性参照、错误转移、V_q ---
    ("可靠性 AUROC 下界", "0.54", reliab_range("auroc")[0], 2),
    ("可靠性 AUROC 上界", "0.75", reliab_range("auroc")[1], 2),
    ("可靠性 gap closed 下界（%）", "2.0", 100 * reliab_range("gap_closed")[0], 1),
    ("可靠性 gap closed 上界（%）", "33", 100 * reliab_range("gap_closed")[1], 0),
    ("Risk@50 stage20（%）", "94.5",
     100 * RELIAB["v3b"]["stage20"]["risk@50"], 1),
    ("恢复率上界（%）", "5.8", transition_range("recovery_pct")[1], 1),
    ("V_q 回归歧义 ΔR²（%）", "1.7",
     100 * QEV["v3b_regression"]["blocks"][2]["delta_pseudo_r2"], 1),
    ("V_q 分层 stage80 Δ", "-4.7",
     QEV["v3b_stratified"]["stage80"]["delta_r1"], 1),
    # --- Batch 1（1.5 RQ2 稳健性；1.1 区域变体）---
    ("RQ2 低覆盖半区 可见性 ΔR²（%）", "2.12",
     100 * read_json(TAB / "rq2_robustness_v3b.json")["halves"]["low_coverage"]["delta_V"], 2),
    ("RQ2 低覆盖半区 歧义 ΔR²（%）", "1.78",
     100 * read_json(TAB / "rq2_robustness_v3b.json")["halves"]["low_coverage"]["delta_A"], 2),
    ("RQ2 高覆盖半区 可见性 ΔR²（%）", "0.44",
     100 * read_json(TAB / "rq2_robustness_v3b.json")["halves"]["high_coverage"]["delta_V"], 2),
    ("RQ2 高覆盖半区 歧义 ΔR²（%）", "2.56",
     100 * read_json(TAB / "rq2_robustness_v3b.json")["halves"]["high_coverage"]["delta_A"], 2),
    ("连续区域 R@1 下界（%）", "4.8", rv_r1("contig")[0], 1),
    ("连续区域 R@1 上界（%）", "9.8", rv_r1("contig")[1], 1),
    ("散点对照 R@1 下界（%）", "10.2", rv_r1("scat")[0], 1),
    ("散点对照 R@1 上界（%）", "11.3", rv_r1("scat")[1], 1),
    ("连续−散点 代价上界（写作正量）", "5.4", -rv_range("contig - scat")[0], 1),
    ("连续−散点 代价下界（写作正量）", "1.2", -rv_range("contig - scat")[1], 1),
    ("轨迹−连续 下界", "-3.9", rv_range("stage - contig")[0], 1),
    ("轨迹−连续 上界（v3b，写作负号）", "-0.1", rv_range("stage - contig")[1], 1),
    ("bpa 连续−散点 代价上界（正量）", "5.6", -rv_bpa_range("contig - scat")[0], 1),
    ("bpa 连续−散点 代价下界（正量）", "1.2", -rv_bpa_range("contig - scat")[1], 1),
    ("bpa 轨迹−连续 下界", "-3.3", rv_bpa_range("stage - contig")[0], 1),
    ("bpa 轨迹−连续 上界", "+1.4", rv_bpa_range("stage - contig")[1], 1),
    # --- R2 深度来源：干净对照 = 共同射线上只换深度值（mcommon − scommon）---
    ("深度来源（干净对照）下界（v3b）", "-1.3", rv_range("mcommon - scommon")[0], 1),
    ("深度来源（干净对照）上界（v3b）", "+0.5", rv_range("mcommon - scommon")[1], 1),
    ("深度来源（干净对照）显著格数（两模型）", "1", rv_sig_both("mcommon - scommon"), 0),
    ("朴素对照 vs 轨迹 下界（v3b）", "-4.3", rv_range("mdepth - stage")[0], 1),
    ("朴素对照 vs 轨迹 上界（bpa）", "-1.9", rv_bpa_range("mdepth - stage")[1], 1),
    ("表示差异 下界（两模型代价）", "0.5", rv_abs_min("scommon - stage"), 1),
    ("表示差异 上界（v3b 代价）", "3.9", -rv_range("scommon - stage")[0], 1),
    ("mesh-depth vs 散点 上界（v3b 代价）", "7.7", -rv_mdepth("mdepth - scat")[0], 1),
    ("mesh-depth vs 散点 下界（bpa 代价）", "6.4", -rv_mdepth("mdepth - scat", "bpartial_a")[1], 1),
    # --- 1.4 标签上界 ---
    ("标签上界 stage20（全体）", "20.1", lub("stage20"), 1),
    ("标签上界 stage20 二值", "28.1",
     float(LUB["stages"]["stage20_all"]["R@1_binary"]), 1),
    ("标签上界 stage60（全体）", "42.7", lub("stage60"), 1),
    ("标签上界 end（全体）", "48.2", lub("final"), 1),
    ("标签上界 end（usable）", "51.2", lub("final", "usable"), 1),
    ("标签上界 end 自身单位平均可见度（usable）", "0.82",
     float(LUB["stages"]["final_usable"]["own_units_visible_mean"]), 2),
    # --- B1.4 区域对照核查 ---
    ("区域对照覆盖率最大偏差", "0.0", rc("20", "coverage_max_absdiff"), 1),
    ("单连通分量占比下界（%）", "96", rc("final", "components_contig_single_pct"), 0),
    ("单连通分量占比上界（%）", "99", rc("20", "components_contig_single_pct"), 0),
    ("连通分量数下界", "1.01", rc("20", "components_contig_mean"), 2),
    ("连通分量数上界", "1.05", rc("final", "components_contig_mean"), 2),
    ("20% 轨迹跨度", "0.34", rc("20", "radius_traj"), 2),
    ("20% 连续对照跨度", "0.28", rc("20", "radius_contig"), 2),
    ("20% 散点对照跨度", "0.57", rc("20", "radius_scat"), 2),
    ("end 轨迹跨度", "0.59", rc("final", "radius_traj"), 2),
    ("end 连续对照跨度", "0.54", rc("final", "radius_contig"), 2),
    ("end 散点对照跨度", "0.57", rc("final", "radius_scat"), 2),
    ("20% 连续对照触及实例", "10", rc("20", "inst_contig"), 0),
    ("20% 散点对照触及实例", "32", rc("20", "inst_scat"), 0),
    ("场景实例数中位数", "32", rc("20", "n_instances_scene"), 0),
    ("contig−scat 与跨度差的相关", "-0.99", rc_corr("span"), 2),
    ("两个协变量的相关", "1.00", rc_corr("span_inst"), 2),
]

# 以"代价区间"形式写在正文里的两处：检查区间字符串与其两端点
PHRASES: list[tuple[str, str, float, float, int]] = [
    ("点数降到 1/4 的代价区间", "1.1--3.3",
     abs(budget_delta("v3b", "student_sub25")), abs(budget_delta("v2a", "student_sub25")), 1),
    ("半空间裁剪的代价区间", "2.7--4.1",
     abs(budget_delta("v3b", "student_halfspace")),
     abs(budget_delta("v2a", "student_halfspace")), 1),
]

# --------------------------------------------------------------------------- #
# 禁词层：126 条 needle 只保证"该出现的数字在"，发现不了"废弃的数字还在"
# （第四轮外审就是这么抓到 §9 残留的 B0 之前数字的）。这里用**带上下文的正则**
# 列黑名单，同时扫描 LaTeX 源码与编译后的 PDF 文本——裸数字会误伤
# （例如 "+86.53" 里含 "86.5"，V_q 中位数就是 0.23），所以每条都带上语境。
# 旧值若要作为历史对照保留，把该处写进 ALLOW（文件 → 豁免的正则）。
# --------------------------------------------------------------------------- #
FORBIDDEN: list[tuple[str, str, str]] = [
    # (正则, 说明, 适用文件 glob)
    (r"contiguous patch is worth 6\.4--7\.7", "区域对照重做前的 contig−scat 代价（现值 1.2--5.6）", "**/*.tex"),
    (r"worth 6\.4--7\.7 points", "同上", "**/*.tex"),
    (r"better than a random\s+contiguous patch by 1\.9--4\.8", "已被推翻的 轨迹>连续 结论", "**/*.tex"),
    (r"1\.9--4\.8 points", "同上", "**/*.tex"),
    (r"8\.6--9\.9\\?%", "B0 之前的散点对照范围（现值 9.9--11.3）", "**/*.tex"),
    (r"74--80\\?% of", "B0 之前的退化率（现值 76--84）", "**/*.tex"),
    (r"70\.5--77\.8", "B0 之前的 usable 退化率（现值 67.4--83.3）", "**/*.tex"),
    (r"by only 1\.5--29", "B0 之前的 gap closed（现值 2.0--33）", "**/*.tex"),
    (r"is 0\.53--0\.72", "B0 之前的 AUROC 范围（现值 0.54--0.75）", "**/*.tex"),
    (r"risk of the accepted set is 86\.5", "B0 之前的 Risk@50 full（现值 86.0）", "**/*.tex"),
    (r"leaves 95\.3", "B0 之前的 Risk@50 stage20（现值 94.5）", "**/*.tex"),
    (r"rising from 86\.5", "同上", "**/*.tex"),
    (r"C1 is \$?-3\.87", "B0 之前的 C1@20%（现值 -5.55）", "**/*.tex"),
    (r"human-checked", "200 条审计为 AI 判读，不能写成人审（round4 R0.1）", "**/*.tex"),
    (r"manually adjudicated", "同上", "**/*.tex"),
    (r"nine of ten", "区域对照重做前的说法", "**/*.tex"),
    (r"beats a random contiguous patch", "同上", "**/*.tex"),
    (r"sensor noise dominates", "被匹配采样流程推翻的说法", "**/*.tex"),
    (r"deficit at 4\.6 points", "B0 之前的 C5 上界（现值 1.07）", "**/*.tex"),
    (r"bounds any deficit at", "把 CI 的某一端当成统一 deficit 上界是错的：必须同时给"
                              "“最多差多少”和“最多好多少”（round4 修正 #1）", "**/*.tex"),
    (r"bounding any deficit at", "同上", "**/*.tex"),
    (r"rules out any advantage for clean", "C5 的区间上界为正，不能写“排除了任何优势”", "**/*.tex"),
    (r"re-checked by a human", "R1 的人审尚未完成，不能预先写成已复核（round4 修正 #2）", "**/*.tex"),
    # 注意：只禁"肯定式"的人审表述；"不是人审签字"这种否定式是我们想要的诚实写法
    (r"human-signed (audit|adjudication)|adjudicated by a human|checked by a human annotator",
     "同上", "**/*.tex"),
]

# 允许保留的历史/对照写法：文件相对路径（posix）→ 允许的正则列表
ALLOW: dict[str, list[str]] = {
    # 附录 A 就是"旧分解会误导"的案例，允许出现旧口径的数值
    "paper/sections/appendix_a.tex": [r".*"],
}


def forbidden_hits(pdf_text: str | None = None) -> list[tuple[str, str, str]]:
    """扫描 LaTeX 源码（与可选 PDF 文本），返回 (位置, 命中片段, 说明)。"""
    bad: list[tuple[str, str, str]] = []
    files = sorted((ROOT / "paper" / "tables").glob("table*.tex")) + \
        sorted(SECT.glob("*.tex")) + [ROOT / "paper" / "main.tex"]
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        body = p.read_text(encoding="utf-8")
        for pat, why, _ in FORBIDDEN:
            m = re.search(pat, body)
            if not m:
                continue
            if any(re.search(a, body) for a in ALLOW.get(rel, [])):
                continue
            bad.append((rel, m.group(0)[:60], why))
    if pdf_text:
        flat = " ".join(pdf_text.split())
        for pat, why, _ in FORBIDDEN:
            # PDF 里是渲染后的文本：连字符、-- 与空格都变了，做宽松匹配
            loose = pat.replace("--", "\u2013").replace("\\?", "").replace("\\%", "%")
            loose = loose.replace("\\$?", "$").replace(r"\.", ".")
            try:
                m = re.search(loose, flat)
            except re.error:
                continue
            if m:
                bad.append(("paper/main.pdf", m.group(0)[:60], why))
    return bad


# --------------------------------------------------------------------------- #
# 陈旧性检查（D4）：数字对得上，不代表"文字是用最新数据写的"。
# 若某个源产物比依赖它的表/图/正文更新，说明数据换了而文字没跟上——直接报错。
# 依赖关系只声明"某个产物被哪些文件消费"，不追求完备；新增产物时在这里补一行。
# --------------------------------------------------------------------------- #
STALE_DEPS: list[tuple[str, str]] = [
    # (源产物, 消费它的文件 glob)
    ("outputs/distill/dump_unified_v3b.npz", "paper/tables/*.tex"),
    ("outputs/distill/dump_unified_bpartial_a.npz", "paper/tables/*.tex"),
    ("outputs/tables/region_variants_v3b.json", "paper/tables/table11_*.tex"),
    ("outputs/tables/region_control_stats.json", "paper/tables/table14_*.tex"),
    ("outputs/tables/label_upper_bound.json", "paper/tables/table13_*.tex"),
    ("outputs/tables/query_evidence_coverage.json", "paper/tables/table9_*.tex"),
    ("outputs/tables/rq2_error_explained_v3b.json", "paper/tables/table5_*.tex"),
    ("outputs/tables/v3b_bootstrap_stats.json", "paper/tables/table4_*.tex"),
    ("outputs/tables/v3b_bootstrap_stats_bonf.json", "paper/tables/table7_*.tex"),
    ("outputs/tables/reliability_references_v3b.json", "paper/tables/table8_*.tex"),
    ("outputs/tables/rq2_robustness_v3b.json", "paper/tables/table10_*.tex"),
]


def stale_hits() -> list[tuple[str, str, str]]:
    """返回 (源产物, 下游文件, 说明)。容忍 2 秒的文件系统时间戳抖动。"""
    bad: list[tuple[str, str, str]] = []
    for src_glob, dst_glob in STALE_DEPS:
        for src in sorted(ROOT.glob(src_glob)):
            if not src.exists():
                continue
            for dst in sorted(ROOT.glob(dst_glob)):
                if dst.stat().st_mtime + 2.0 < src.stat().st_mtime:
                    bad.append((src.relative_to(ROOT).as_posix(),
                                dst.relative_to(ROOT).as_posix(),
                                "源产物比下游表更新 → 表可能是旧数据生成的，请重跑 make_paper_tables.py"))
    return bad


def main() -> int:
    text = tex_text()
    bad = []
    for label, needle, value, nd in CHECKS:
        want = half_up(value, nd)
        if needle.startswith("+") and value >= 0:
            want = "+" + want
        ok_value = abs(float(want) - float(needle)) < 1e-9
        ok_text = needle in text
        if not (ok_value and ok_text):
            bad.append((label, needle, want, "值不符" if not ok_value else "正文中未出现"))
    # 论文与文档必须一致（数字只在文档里有唯一来源时使用）
    doc_cross = [
        ("TARC Δ=10 五次重复区间下界", "+0.0021", "docs/tarc_pretest_result.md"),
        ("TARC Δ=10 五次重复区间上界", "+0.0046", "docs/tarc_pretest_result.md"),
        ("TARC Δ=10 预注册定义值", "+0.0022", "docs/tarc_pretest_result.md"),
    ]
    for label, needle, doc in doc_cross:
        doc_text = (ROOT / doc).read_text(encoding="utf-8")
        if needle not in text or needle not in doc_text:
            bad.append((label, needle, "论文与文档都要出现",
                        "正文中未出现" if needle not in text else f"{doc} 中未出现"))
    for label, phrase, lo, hi, nd in PHRASES:
        a, b = phrase.split("--")
        ok = (phrase in text and half_up(lo, nd) == a and half_up(hi, nd) == b)
        if not ok:
            bad.append((label, phrase, f"{half_up(lo, nd)}--{half_up(hi, nd)}",
                        "正文中未出现" if phrase not in text else "端点不符"))
    # 禁词层：源码 + 编译后的 PDF 文本（PDF 不存在时只扫源码）
    pdf_text = None
    pdf = ROOT / "paper" / "main.pdf"
    if pdf.exists():
        import subprocess
        try:
            raw = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True,
                                 timeout=120).stdout
            pdf_text = raw.decode("utf-8", errors="replace")
        except Exception:                       # noqa: BLE001 — 没有 pdftotext 就跳过 PDF 扫描
            pdf_text = None
    fbad = forbidden_hits(pdf_text)
    for where, hit, why in fbad:
        bad.append((f"禁词命中 [{where}] {hit}", "-", "不应出现", why))
    # 陈旧性检查（D4）：源产物比下游表更新 → 表可能是旧数据生成的
    sbad = stale_hits()
    for src, dst, why in sbad:
        bad.append((f"陈旧 [{src} → {dst}]", "-", "应先重跑生成脚本", why))
    total = len(CHECKS) + len(doc_cross) + len(PHRASES) + len(FORBIDDEN) + len(STALE_DEPS)
    print(f"检查 {total} 条（含 {len(FORBIDDEN)} 条禁词、{len(STALE_DEPS)} 条陈旧性；"
          f"PDF 扫描{'开' if pdf_text else '关'}）；"
          f"通过 {total - len(bad)}；不一致 {len(bad)}")
    if bad:
        print("\n不一致明细：")
        for label, needle, want, why in bad:
            print(f"  [{why}] {label}: 正文写的是 {needle}，源文件算出 {want}")
        return 1
    print("正文数字与源文件全部一致。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
