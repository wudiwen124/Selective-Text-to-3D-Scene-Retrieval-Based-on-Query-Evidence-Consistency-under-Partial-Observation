"""错误 taxonomy：模型在部分观测下**错在哪一类**（带计数与占比）。

分层设计（先判"这条 query 本身是否良构"，再判"错误是否由观测造成"，最后才是真正的检索失败）：

  L1 `not_groundable`   query 的可映射物体未全部出现在 GT 标注里
                        （含 near-miss：用词与 ScanNet 标注粒度不一致）
  L2 `annotation_ambig` 预测到的场景**也在** C_ann 里（且 |C_ann|≥2）——
                        "错"的答案与标注其实一致
  L3 `observation_induced`  完整观测能对、此处错（退化）
       └ `noise_driven`   同区域干净点（clean）能对 → 触发因素是**传感器噪声**
       └ `region_driven`  同覆盖率随机区域（rand）能对 → 触发因素是**轨迹选的区域**
  L4 `genuine_retrieval`    以上都不是：query 良构、预测不在 C_ann、且完整观测也错
  另有 overlay：`confident_error`（错误但 top-1 相似度高于"正确样本的中位数"）

用法：
    python scripts/error_taxonomy.py --dump outputs/distill/dump_v3b.npz --tag v3b --stage stage60
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAPTIONS_PER_SCENE = 10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--stage", default="stage60")
    ap.add_argument("--audit", default=str(ROOT / "outputs" / "tables" / "query_mapping_audit.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "tables"))
    args = ap.parse_args()

    d = np.load(args.dump, allow_pickle=True)
    gallery = [str(s) for s in d["gallery_scenes"]]
    st = args.stage
    tag_num = st.replace("stage", "")
    cond_rand = f"rand{tag_num}"
    cond_clean = f"clean{tag_num}"

    # audit：按 (scene_id, description) 关联
    audit = {}
    for row in csv.DictReader(Path(args.audit).open(encoding="utf-8")):
        audit[(row["scene_id"], row["description"][:80])] = row
    caps_by_scene: dict[str, list[str]] = {}
    for split in ("train", "val"):
        data = json.loads((ROOT / "data" / "scenedepict" /
                           f"3D_Text_Retrv_{split}_final_sorted.json").read_text(encoding="utf-8"))
        for i in range(0, len(data), CAPTIONS_PER_SCENE):
            caps_by_scene[data[i]["scene_id"]] = [x["description"] for x in
                                                  data[i:i + CAPTIONS_PER_SCENE]]

    idx = {c: {int(q): i for i, q in enumerate(d[f"queries_{c}"])} for c in
           ("full", st, cond_clean, cond_rand) if f"queries_{c}" in d}
    common = sorted(set(idx["full"]) & set(idx[st]))
    if cond_clean in idx:
        common = [q for q in common if q in idx[cond_clean]]
    if cond_rand in idx:
        common = [q for q in common if q in idx[cond_rand]]

    def wrong(cond: str, q: int) -> bool:
        return bool(d[f"ranks_{cond}"][idx[cond][q]] >= 1)

    rows = []
    for q in common:
        gi, j = q // CAPTIONS_PER_SCENE, q % CAPTIONS_PER_SCENE
        scene = gallery[gi]
        desc = caps_by_scene[scene][j]
        a = audit.get((scene, desc[:80]))
        if a is None:
            continue
        pred = int(np.argmax(d[f"sims_{st}"][:, idx[st][q]]))
        c_ann = set(a["candidate_scenes_20"].split("|")) if a["candidate_scenes_20"] else set()
        rows.append({
            "q": q, "scene": scene, "desc": desc,
            "wrong": wrong(st, q), "wrong_full": wrong("full", q),
            "wrong_clean": wrong(cond_clean, q) if cond_clean in idx else None,
            "wrong_rand": wrong(cond_rand, q) if cond_rand in idx else None,
            "usable": int(a["all_mapped_units_present_in_gt"]),
            "near_miss": bool(a["near_miss_units"].strip()),
            "M": int(a["M"]), "c_ann": int(a["candidate_count_20"]),
            "pred": gallery[pred], "pred_in_cann": gallery[pred] in c_ann,
            "conf": float(d[f"top1_{st}"][idx[st][q]]),
        })

    n = len(rows)
    errs = [r for r in rows if r["wrong"]]
    med_conf_ok = float(np.median([r["conf"] for r in rows if not r["wrong"]])) if any(
        not r["wrong"] for r in rows) else float("nan")

    def count(pred) -> int:
        return sum(1 for r in errs if pred(r))

    tax = [
        ("L1 not_groundable（query 与标注粒度不一致）", count(lambda r: r["usable"] == 0)),
        ("L1a └ 其中含 near-miss 用词", count(lambda r: r["usable"] == 0 and r["near_miss"])),
        ("L2 annotation_ambig（预测也在 C_ann 内）", count(lambda r: r["usable"] == 1 and r["pred_in_cann"] and r["c_ann"] >= 2)),
        ("L3 observation_induced（完整能对·此处错）", count(lambda r: r["usable"] == 1 and not r["wrong_full"])),
        ("L3a └ noise_driven（clean 能对）", count(lambda r: r["usable"] == 1 and not r["wrong_full"] and r["wrong_clean"] is False)),
        ("L3b └ region_driven（rand 能对）", count(lambda r: r["usable"] == 1 and not r["wrong_full"] and r["wrong_rand"] is False)),
        ("L4 genuine_retrieval（良构但完整也错）", count(lambda r: r["usable"] == 1 and r["wrong_full"])),
        ("overlay confident_error（错但比正确样本更自信）", count(lambda r: r["conf"] > med_conf_ok)),
    ]
    summary = {
        "tag": args.tag, "stage": st, "n_query_total": n,
        "n_correct": n - len(errs), "n_error": len(errs),
        "R@1": 100.0 * (n - len(errs)) / max(n, 1),
        "median_conf_correct": med_conf_ok,
        "usable_share": 100.0 * sum(r["usable"] for r in rows) / max(n, 1),
        "taxonomy": [{"category": k, "n": v, "pct_of_all": 100.0 * v / max(n, 1),
                      "pct_of_errors": 100.0 * v / max(len(errs), 1)} for k, v in tax],
    }
    out = Path(args.out_dir) / f"{args.tag}_{st}_error_taxonomy.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{args.tag} @ {st}: query {n}，R@1 {summary['R@1']:.1f}%，错误 {len(errs)} 条")
    print(f"（正确样本 top-1 相似度中位数 {med_conf_ok:.3f}）\n")
    print(f"{'分类':44s} {'n':>5s} {'占全部':>7s} {'占错误':>7s}")
    for item in summary["taxonomy"]:
        print(f"{item['category']:44s} {item['n']:5d} {item['pct_of_all']:6.1f}% {item['pct_of_errors']:6.1f}%")
    print(f"\n写入 {out}")


if __name__ == "__main__":
    main()
