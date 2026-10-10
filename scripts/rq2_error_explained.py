"""RQ2 的正式版本：**控制 query 长度后，可见性与 gallery 歧义各能解释多少错误？**

设计（对应研究计划 RQ2 与风险 3：$D_{\\rm abs}$ 与 $M$ 强耦合，必须做长度校正）：

* 样本 = (query, stage) 对，stage ∈ {20,40,60,80,最后}，场景侧统一用**真实轨迹 partial**；
* 因变量 y = 该 query 在当前 stage 是否被检索错（top-1 ≠ 目标场景）；
* 三个变量块：
    L（长度）：$M$（可映射物体数）、描述词数
    V（可见性）：该场景在该 stage 的 absolute mesh coverage（连续量）
    A（歧义）：$\\lvert C_{\\rm ann}\\rvert$（对数）与 train-frozen 的 $D_{\\rm pct}$
* 嵌套 logistic 回归 L → L+V → L+V+A（特征标准化，弱 L2）；
* 用 **scene 为 cluster 的 bootstrap** 给系数与 McFadden pseudo-$R^2$ 增量做区间；
* 同时在全部 query 与 object-groundable 子集（367 条）上各做一遍。

输出：`outputs/tables/rq2_error_explained.json`

用法：python scripts/rq2_error_explained.py --dump outputs/distill/dump_v3b.npz --tag v3b
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t3sr.conditions import stage_key  # noqa: E402

CAPTIONS_PER_SCENE = 10
STAGES = ("stage20", "stage40", "stage60", "stage80", "final")
COV_KEY = {"stage20": 0.2, "stage40": 0.4, "stage60": 0.6, "stage80": 0.8, "final": 1.0}


def read_list(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split()[0])
    return out


def loglik(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def pseudo_r2(y: np.ndarray, p: np.ndarray) -> float:
    base = np.full_like(p, y.mean(), dtype=float)
    return 1.0 - loglik(y, p) / loglik(y, base)


def load_samples(dump_path: Path, audit_path: Path, partial_json_dir: Path,
                 gallery_path: Path) -> list[dict]:
    """构造 (query, stage) 样本。被 `rq2_robustness.py` 复用，保证两者同口径。"""
    d = np.load(dump_path, allow_pickle=True)
    gallery = [str(s) for s in d["gallery_scenes"]]
    audit = {(r["scene_id"], r["description"][:80]): r
             for r in csv.DictReader(audit_path.open(encoding="utf-8"))}
    caps_by_scene: dict[str, list[str]] = {}
    for split in ("train", "val"):
        data = json.loads((ROOT / "data" / "scenedepict" /
                           f"3D_Text_Retrv_{split}_final_sorted.json").read_text(encoding="utf-8"))
        for i in range(0, len(data), CAPTIONS_PER_SCENE):
            caps_by_scene[data[i]["scene_id"]] = [x["description"] for x in
                                                  data[i:i + CAPTIONS_PER_SCENE]]
    # 每个场景在每个 stage 的真实覆盖率
    coverage: dict[tuple[str, str], float] = {}
    for scene in gallery:
        p = partial_json_dir / f"{scene}.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for row in data["stages"]:
            key = f"stage{int(round(row['target_absolute_coverage'] * 100))}"
            coverage[(scene, key)] = float(row["absolute_mesh_coverage"])
        coverage[(scene, "final")] = float(data["stages"][-1]["absolute_mesh_coverage"])

    rows = []
    for st in STAGES:
        dkey = stage_key(d, st)          # 统一 dump 里最后一段叫 stagefinal
        if f"ranks_{dkey}" not in d:
            continue
        qids = d[f"queries_{dkey}"]
        ranks = d[f"ranks_{dkey}"]
        for pos, q in enumerate(qids):
            gi, j = int(q) // CAPTIONS_PER_SCENE, int(q) % CAPTIONS_PER_SCENE
            scene = gallery[gi]
            desc = caps_by_scene[scene][j]
            a = audit.get((scene, desc[:80]))
            if a is None:
                continue
            cov = coverage.get((scene, st))
            if cov is None:
                continue
            rows.append({"scene": scene, "stage": st, "y": int(ranks[pos] >= 1),
                         "M": float(a["M"]), "words": len(desc.split()),
                         "coverage": float(cov), "target_cov": float(COV_KEY[st]),
                         "c_ann": float(a["candidate_count_20"]),
                         "d_pct": float(a["D_pct_train"]) if a["D_pct_train"] not in ("", None) else 0.0,
                         "usable": int(a["all_mapped_units_present_in_gt"])})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--tag", default="v3b")
    ap.add_argument("--audit", default=str(ROOT / "outputs" / "tables" / "query_mapping_audit.csv"))
    ap.add_argument("--partial-json-dir", default=str(ROOT / "outputs" / "partial" / "main"))
    ap.add_argument("--gallery", default=str(ROOT / "configs" / "prototype_scenes.txt"))
    ap.add_argument("--bootstrap", type=int, default=300)
    ap.add_argument("--alpha", type=float, default=0.05,
                    help="区间置信水平；做多重比较校正时传 0.05/对照数（如 0.05/6）")
    ap.add_argument("--suffix", default="", help="输出文件名后缀，例如 _bonf")
    ap.add_argument("--seed", type=int, default=20261010)
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "tables"))
    args = ap.parse_args()

    rows = load_samples(Path(args.dump), Path(args.audit), Path(args.partial_json_dir),
                        Path(args.gallery))
    print(f"样本 {len(rows)}（{len({r['scene'] for r in rows})} 场景 × {len(STAGES)} stage）", flush=True)

    blocks = {
        "L 长度": ["M", "words"],
        "V 可见性": ["target_cov", "coverage"],
        "A 歧义": ["c_ann", "d_pct"],
    }
    order = ["L 长度", "V 可见性", "A 歧义"]

    def build(rs: list[dict], upto: int):
        cols: list[str] = []
        for b in order[: upto + 1]:
            cols += blocks[b]
        X = np.array([[r[c] for c in cols] for r in rs], float)
        X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
        y = np.array([r["y"] for r in rs], int)
        return X, y, cols

    def fit_predict(rs: list[dict], upto: int):
        X, y, cols = build(rs, upto)
        clf = LogisticRegression(max_iter=3000, C=1e3)
        clf.fit(X, y)
        return clf, X, y, cols

    def run(rs: list[dict], label: str) -> dict:
        rng = np.random.default_rng(args.seed)
        scenes = sorted({r["scene"] for r in rs})
        by_scene = {s: [r for r in rs if r["scene"] == s] for s in scenes}
        out = {"subset": label, "n_samples": len(rs), "n_scenes": len(scenes),
               "base_error_rate": float(np.mean([r["y"] for r in rs])), "blocks": []}
        prev_r2 = 0.0
        for k in range(len(order)):
            clf, X, y, cols = fit_predict(rs, k)
            p = clf.predict_proba(X)[:, 1]
            r2 = pseudo_r2(y, p)
            out["blocks"].append({"block": order[k], "pseudo_r2": r2,
                                  "incremental_r2": r2 - prev_r2,
                                  "coefs": {c: float(v) for c, v in zip(cols, clf.coef_[0])}})
            prev_r2 = r2
        # cluster bootstrap（scene 为 cluster）：对 ΔR² 与系数给区间
        boot = {c: [] for b in order for c in blocks[b]}
        boot_delta = {b: [] for b in order}
        for _ in range(args.bootstrap):
            pick = [scenes[i] for i in rng.integers(0, len(scenes), len(scenes))]
            sample = [r for s in pick for r in by_scene[s]]
            prev = 0.0
            for k in range(len(order)):
                clf, X, y, cols = fit_predict(sample, k)
                r2b = pseudo_r2(y, clf.predict_proba(X)[:, 1])
                boot_delta[order[k]].append(r2b - prev)
                prev = r2b
                for c, v in zip(cols, clf.coef_[0]):
                    boot[c].append(float(v))
        for blk in out["blocks"]:
            b = blk["block"]
            lo_p, hi_p = 100 * args.alpha / 2, 100 * (1 - args.alpha / 2)
            blk["incremental_r2_ci95"] = [float(np.percentile(boot_delta[b], lo_p)),
                                          float(np.percentile(boot_delta[b], hi_p))]
            blk["coef_ci95"] = {c: [float(np.percentile(boot[c], lo_p)),
                                    float(np.percentile(boot[c], hi_p))]
                                for c in blk["coefs"]}
        return out

    all_res = [run(rows, "全部 query")]
    usable_rows = [r for r in rows if r["usable"] == 1]
    if len(usable_rows) > 200:
        all_res.append(run(usable_rows, "object-groundable 子集"))

    out = Path(args.out_dir) / f"rq2_error_explained_{args.tag}{args.suffix}.json"
    out.write_text(json.dumps(all_res, ensure_ascii=False, indent=1), encoding="utf-8")
    for res in all_res:
        print(f"\n=== {res['subset']}（n={res['n_samples']}，错误率 "
              f"{100*res['base_error_rate']:.1f}%）===")
        print(f"{'model (blocks added)':22s} {'pseudo-R2':>10s} {'dR2':>8s} {'dR2 95% CI':>18s}")
        for blk in res["blocks"]:
            lo, hi = blk["incremental_r2_ci95"]
            print(f"{blk['block']:22s} {blk['pseudo_r2']:10.4f} {blk['incremental_r2']:+8.4f} "
                  f"[{lo:+.4f},{hi:+.4f}]")
        print("  系数（对数几率，标准化；含 95% CI）：")
        for blk in res["blocks"]:
            for c, v in blk["coefs"].items():
                lo, hi = blk["coef_ci95"][c]
                sig = "*" if (lo > 0 or hi < 0) else " "
                print(f"    {c:10s} {v:+.3f} [{lo:+.3f},{hi:+.3f}] {sig}")
    print(f"\n写入 {out}")


if __name__ == "__main__":
    main()
