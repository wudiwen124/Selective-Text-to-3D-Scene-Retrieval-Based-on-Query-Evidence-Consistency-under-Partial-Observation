"""主结论的统计显著性：paired scene-cluster bootstrap。

为什么必须这样算：同一个 scene 有 10 条描述、且这些描述共享同一份场景表示，
不是独立样本。正确做法是**以 scene 为 cluster**：有放回地抽 scene，
每个被抽中的 scene 带上它的全部 query，重算统计量，B 次后取 2.5/97.5 分位。

检验的主张（每条都用同一个检验框架）：
  C1 stage vs scat   ：轨迹观测 vs **同覆盖率散点子集**（干净点）—— 轨迹是否更差
  C2 stage vs clean  ：轨迹观测 vs **同区域干净点** —— 传感器噪声的代价
  C3 clean vs scat   ：同覆盖率下"轨迹区域 vs 散点子集"（干净点口径）
  C4 stage vs full   ：部分观测 vs 完整点云（同点数 2048）
  C5 clean vs full   ：同轨迹区域干净点 vs 完整点云
附加：退化率（完整能对→部分错）与 Risk@50 的 CI。

两套口径：
  * `--protocol unified`（默认，自动识别）：读 `dump_unified_*.npz`，同覆盖率对照是
    **scat**（每场景 5 抽，逐 query 取命中率均值，等于该条件下的期望 R@1）；
  * `--protocol legacy`：读旧的 `dump_*.npz`，对照是 `rand`（覆盖率口径有误，
    仅用于复现历史数字，论文不再引用）。

用法：
    python scripts/ablation_stats_bootstrap.py --dump outputs/distill/dump_unified_v3b.npz --tag v3b
    python scripts/ablation_stats_bootstrap.py --dump outputs/distill/dump_unified_bpartial_a.npz --tag bpartial_a
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAPTIONS_PER_SCENE = 10
STAGES = ("stage20", "stage40", "stage60", "stage80", "final")


def read_list(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split()[0])
    return out


def r1(ranks: np.ndarray) -> float:
    return 100.0 * float((ranks < 1).mean()) if ranks.size else float("nan")


def risk_at(ranks: np.ndarray, conf: np.ndarray, cov: float) -> float:
    if ranks.size == 0:
        return float("nan")
    order = np.argsort(-conf, kind="stable")
    k = max(1, int(round(cov * len(order))))
    err = (np.asarray(ranks, float) < 0.5).astype(float)   # ranks 此处是 R@1 命中率
    return float(err[order][:k].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.05,
                    help="区间置信水平；做多重比较校正时传 0.05/对照数（如 0.05/14）")
    ap.add_argument("--suffix", default="", help="输出文件名后缀，例如 _bonf")
    ap.add_argument("--seed", type=int, default=20261010)
    ap.add_argument("--protocol", choices=("auto", "unified", "legacy"), default="auto",
                    help="unified = scat 作为同覆盖率对照（须读 dump_unified_*.npz）；"
                         "legacy = 旧的 rand 对照")
    ap.add_argument("--draws", type=int, default=5, help="contig/scat 的抽样次数")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "tables"))
    ap.add_argument("--only-usable", action="store_true",
                    help="只用 object-groundable 的 query（audit 的 all_mapped_units_present_in_gt=1）")
    args = ap.parse_args()

    d = np.load(args.dump, allow_pickle=True)
    gallery = [str(s) for s in d["gallery_scenes"]]
    rng = np.random.default_rng(args.seed)
    # 可选：只看良构 query（需要与 audit 关联）
    keep_q: set[int] | None = None
    if args.only_usable:
        audit = {}
        for row in csv.DictReader(Path(ROOT / "outputs" / "tables" /
                                       "query_mapping_audit.csv").open(encoding="utf-8")):
            audit[(row["scene_id"], row["description"][:80])] = row
        caps_by_scene: dict[str, list[str]] = {}
        for split in ("train", "val"):
            data = json.loads((ROOT / "data" / "scenedepict" /
                               f"3D_Text_Retrv_{split}_final_sorted.json").read_text(encoding="utf-8"))
            for i in range(0, len(data), CAPTIONS_PER_SCENE):
                caps_by_scene[data[i]["scene_id"]] = [
                    x["description"] for x in data[i:i + CAPTIONS_PER_SCENE]]
        keep_q = set()
        qids_all = d["queries_full"]
        for q in qids_all:
            gi, j = int(q) // CAPTIONS_PER_SCENE, int(q) % CAPTIONS_PER_SCENE
            scene = gallery[gi]
            row = audit.get((scene, caps_by_scene[scene][j][:80]))
            if row is not None and row["all_mapped_units_present_in_gt"] == "1":
                keep_q.add(int(q))
        print(f"[--only-usable] 保留 {len(keep_q)} / {len(qids_all)} 条 query", flush=True)
    results: list[dict] = []

    protocol = args.protocol
    if protocol == "auto":
        protocol = "unified" if "ranks_scat1_20" in d else "legacy"
    print(f"[protocol] {protocol}  ({Path(args.dump).name})", flush=True)

    def sources(cond) -> list[str]:
        return [cond] if isinstance(cond, str) else list(cond)

    def access(cond):
        """返回 (qids, hits, conf)。

        hits 是逐 query 的 **R@1 命中率**：单条件为 0/1；contig/scat 有 5 个抽次，
        取均值 → 该条件下该 query 的期望命中率，于是 R@1 = hits.mean()，
        而配对差分的抽样波动被抽次平均吸收（比单抽次更稳）。
        conf 同样对抽次取均值，只给 Risk@50 用。
        """
        names = sources(cond)
        qids = np.asarray(d[f"queries_{names[0]}"], dtype=int)
        hits = np.zeros(len(qids))
        conf = np.zeros(len(qids))
        for n in names:
            q = np.asarray(d[f"queries_{n}"], dtype=int)
            r = np.asarray(d[f"ranks_{n}"], dtype=float)
            c = np.asarray(d[f"top1_{n}"], dtype=float)
            if not np.array_equal(q, qids):
                pos = {int(x): i for i, x in enumerate(q)}
                take = [pos[int(x)] for x in qids]
                r, c = r[take], c[take]
            hits += (r < 1)
            conf += c
        return qids, hits / len(names), conf / len(names)

    def cond_arrays(cond):
        """返回 (qids, hits, conf, {scene: 该 scene 在 qids/hits 里的列位置})。"""
        qids, hits, conf = access(cond)
        by_scene: dict[str, list[int]] = {}
        for i, q in enumerate(qids):
            if keep_q is not None and int(q) not in keep_q:
                continue
            by_scene.setdefault(gallery[int(q) // CAPTIONS_PER_SCENE], []).append(i)
        return qids, hits, conf, {s: np.array(v) for s, v in by_scene.items()}

    def paired(a, b, label: str) -> dict:
        qa, ha, _, sa = cond_arrays(a)
        qb, hb, _, sb = cond_arrays(b)
        common = sorted(set(sa) & set(sb))
        if not common:
            return {}

        def stat(scenes: list[str]) -> float:
            va = ha[np.concatenate([sa[s] for s in scenes])]
            vb = hb[np.concatenate([sb[s] for s in scenes])]
            return 100.0 * (float(va.mean()) - float(vb.mean()))

        point = stat(common)
        boot = np.empty(args.bootstrap)
        n = len(common)
        for i in range(args.bootstrap):
            boot[i] = stat([common[j] for j in rng.integers(0, n, n)])
        q = 100 * np.array([args.alpha / 2, 1 - args.alpha / 2])
        lo, hi = np.percentile(boot, q)
        return {"claim": label, "n_scenes": n, "value": point, "ci95": [float(lo), float(hi)],
                "significant": bool(lo > 0 or hi < 0)}

    # C1–C5：R@1 差值（A − B，单位：百分点）
    stage_tags = ("20", "40", "60", "80", "final")

    def stage_cond(t: str) -> str:
        """stage 侧的键名：unified dump 用 stagefinal，legacy dump 用 final。"""
        return f"stage{t}" if f"ranks_stage{t}" in d else t

    if protocol == "unified":
        scat = lambda t: [f"scat{r}_{t}" for r in range(1, args.draws + 1)]
        pairs = [(stage_cond(t), scat(t), f"C1 stage{t} vs scat{t} (R@1 差)")
                 for t in stage_tags]
        pairs += [(stage_cond(t), f"clean{t}", f"C2 stage{t} vs clean{t}（噪声代价）")
                  for t in ("20", "60", "80")]
        pairs += [(f"clean{t}", scat(t), f"C3 clean{t} vs scat{t}（区域偏置）")
                  for t in ("20", "60", "80")]
        pairs += [(stage_cond(t), "full", f"C4 stage{t} vs full") for t in ("20", "60")]
        pairs += [("clean60", "full", "C5 clean60 vs full")]
    else:
        pairs = [("stage20", "rand20", "C1 stage20 vs rand20 (R@1 差)"),
                 ("stage40", "rand40", "C1 stage40 vs rand40"),
                 ("stage60", "rand60", "C1 stage60 vs rand60"),
                 ("stage80", "rand80", "C1 stage80 vs rand80"),
                 ("final", "randfinal", "C1 final vs randfinal"),
                 ("stage20", "clean20", "C2 stage20 vs clean20（噪声代价）"),
                 ("stage60", "clean60", "C2 stage60 vs clean60"),
                 ("stage80", "clean80", "C2 stage80 vs clean80"),
                 ("clean20", "rand20", "C3 clean20 vs rand20（区域偏置）"),
                 ("clean60", "rand60", "C3 clean60 vs rand60"),
                 ("clean80", "rand80", "C3 clean80 vs rand80"),
                 ("stage20", "full", "C4 stage20 vs full"),
                 ("stage60", "full", "C4 stage60 vs full"),
                 ("clean60", "full", "C5 clean60 vs full")]
    for a, b, label in pairs:
        if any(f"ranks_{n}" not in d for n in sources(a) + sources(b)):
            continue
        res = paired(a, b, label)
        if res:
            results.append(res)

    # 退化率：full 能对 → 该 stage 错
    qa, ha, _, sa = cond_arrays("full")
    pos_a = {int(q): i for i, q in enumerate(qa)}
    for st in STAGES:
        cond = stage_cond(st)
        if f"ranks_{cond}" not in d:
            continue
        qs, hs, _, ss = cond_arrays(cond)
        pos_s = {int(q): i for i, q in enumerate(qs)}
        common = sorted(set(sa) & set(ss))
        # 每个 scene 下配好 (full 是否命中, 该 stage 是否命中)，避免 bootstrap 里重复查表
        per_scene_pairs: dict[str, list[tuple[float, float]]] = {}
        for sc in common:
            per_scene_pairs[sc] = [(ha[pos_a[int(qs[i])]], hs[i]) for i in ss[sc]
                                   if int(qs[i]) in pos_a]

        def degrade(scenes: list[str]) -> float:
            num = den = 0
            for sc in scenes:
                for full_hit, part_hit in per_scene_pairs.get(sc, []):
                    if full_hit >= 0.5:               # full 时正确
                        den += 1
                        if part_hit < 0.5:            # 部分观测下错
                            num += 1
            return 100.0 * num / max(den, 1)

        scenes_all = sorted(set(sa) & set(ss))
        point = degrade(scenes_all)
        boot = np.array([degrade([scenes_all[j] for j in rng.integers(0, len(scenes_all), len(scenes_all))])
                         for _ in range(args.bootstrap)])
        q = 100 * np.array([args.alpha / 2, 1 - args.alpha / 2])
        lo, hi = np.percentile(boot, q)
        results.append({"claim": f"退化率 {st}（full 正确→此时错）", "n_scenes": len(scenes_all),
                        "value": point, "ci95": [float(lo), float(hi)],
                        "significant": bool(lo > 0)})

    # Risk@50（条件粒度，CI 用 scene bootstrap）
    if protocol == "unified":
        risk_conds = [("full", "full"), ("stage20", "stage20"), ("stage60", "stage60"),
                      ("stage80", "stage80"), ("clean60", "clean60"), ("scat20", "scat1_20")]
    else:
        risk_conds = [(c, c) for c in ("full", "stage20", "stage60", "stage80",
                                       "clean60", "rand20")]
    for label, cond in risk_conds:
        if f"ranks_{sources(cond)[0]}" not in d:
            continue
        _, hits, c, s = cond_arrays(cond)
        scenes_all = sorted(s)

        def stat_risk(scenes: list[str]) -> float:
            idx = np.concatenate([np.array(s[sc]) for sc in scenes])
            return risk_at(hits[idx], c[idx], 0.5)

        point = stat_risk(scenes_all)
        boot = np.array([stat_risk([scenes_all[j] for j in rng.integers(0, len(scenes_all), len(scenes_all))])
                         for _ in range(args.bootstrap)])
        q = 100 * np.array([args.alpha / 2, 1 - args.alpha / 2])
        lo, hi = np.percentile(boot, q)
        results.append({"claim": f"Risk@50 {label}", "n_scenes": len(scenes_all),
                        "value": 100 * point, "ci95": [100 * float(lo), 100 * float(hi)],
                        "significant": False})

    out = Path(args.out_dir) / f"{args.tag}_bootstrap_stats{args.suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'主张':38s} {'值':>8s} {'95% CI':>20s} {'显著':>5s}")
    for r in results:
        print(f"{r['claim']:38s} {r['value']:8.2f} "
              f"[{r['ci95'][0]:7.2f},{r['ci95'][1]:7.2f}] {str(r['significant']):>5s}")
    print(f"\n写入 {out}")


if __name__ == "__main__":
    main()
