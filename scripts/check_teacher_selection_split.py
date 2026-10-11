"""R3.6 补救：主对照是否由"参与过教师选点"的那 30 个 gallery 场景驱动？

背景（见 `docs/evaluation_isolation_audit.md`）：学生侧的 gallery 已从训练与选点中排除，
但**教师（RoMa 复现）的 checkpoint 是按官方 val 的 `model_best` 准则选的**，
而官方 val 的 141 个场景里有 **30** 个属于我们的 gallery。也就是说 gallery 里有 20% 的场景
可能因教师选点而偏乐观。

本脚本把 150 个场景按 `configs/prototype_scenes.txt` 的 split 字段分成两组
  * `val`（30 个，参与过教师选点）
  * `train`（120 个，未参与）
分别重算核心对照（C1 stage−scat、C4 stage−full、contig−scat），带场景级 bootstrap 区间，
看两组是否一致。若一致 → 结论不是由这 30 个场景驱动；若不一致 → 必须在论文里分层报告。

用法：python scripts/check_teacher_selection_split.py
产出：outputs/tables/_trial/teacher_selection_split.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.conditions import CAPTIONS_PER_SCENE, confs, draw_keys, hits, stage_key  # noqa: E402

BOOT = 2000
SEED = 20261011


def read_groups() -> tuple[list[str], list[str], list[str]]:
    rows = [l.split() for l in (ROOT / "configs" / "prototype_scenes.txt")
            .read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    gallery = [r[0] for r in rows]
    return gallery, [r[0] for r in rows if r[1] == "val"], [r[0] for r in rows if r[1] == "train"]


def contrast(d, a, b, scenes, gallery, rng) -> dict | None:
    """A − B 的 R@1 差（百分点）+ 组内场景 bootstrap 区间。"""
    # query 集取 A 侧（stage80 只有 1310 条，不能拿 stage20 的 1500 条去对齐）
    first = a if isinstance(a, list) else [a]
    qids = np.asarray(d[f"queries_{first[0]}"], dtype=int)
    ha, hb = hits(d, a, qids), hits(d, b, qids)
    scene_of = np.array([gallery[int(q) // CAPTIONS_PER_SCENE] for q in qids])
    keep = np.isin(scene_of, scenes)
    if keep.sum() < 30:
        return None
    sub_scenes = sorted(set(scene_of[keep]))
    idx = {sc: np.flatnonzero((scene_of == sc) & keep) for sc in sub_scenes}
    point = 100 * float(ha[keep].mean() - hb[keep].mean())
    boot = np.empty(BOOT)
    n = len(sub_scenes)
    for i in range(BOOT):
        pick = [sub_scenes[j] for j in rng.integers(0, n, n)]
        ii = np.concatenate([idx[s] for s in pick])
        boot[i] = 100 * float(ha[ii].mean() - hb[ii].mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n_scenes": n, "n_query": int(keep.sum()), "value": round(point, 2),
            "ci95": [round(float(lo), 2), round(float(hi), 2)],
            "significant": bool(lo > 0 or hi < 0)}


def main() -> None:
    gallery, val_scenes, train_scenes = read_groups()
    out: dict = {"note": "TRIAL (R3.6): gallery split by whether the scene was in the "
                         "teacher's model-selection val (SceneDepict official val)",
                 "n_gallery": len(gallery), "n_in_teacher_val": len(val_scenes),
                 "n_not_in_teacher_val": len(train_scenes), "models": {}}
    for tag, fname in (("v3b", "dump_unified_v3b.npz"),
                       ("bpartial_a", "dump_unified_bpartial_a.npz")):
        d = np.load(ROOT / "outputs" / "distill" / fname, allow_pickle=True)
        rec = {}
        for st in ("20", "40", "60", "80", "final"):
            rng = np.random.default_rng(SEED)
            op = {"stage": stage_key(d, st),
                  "scat": draw_keys(d, "scat", st),
                  "contig": draw_keys(d, "contig", st)}
            if not op["scat"]:
                continue
            entry = {}
            for label, (a, b) in {"C1 stage-scat": (op["stage"], op["scat"]),
                                  "C4 stage-full": (op["stage"], "full"),
                                  "contig-scat": (op["contig"], op["scat"])}.items():
                if a is None or (isinstance(b, str) and f"ranks_{b}" not in d):
                    continue
                entry[label] = {
                    "in_teacher_val_30": contrast(d, a, b, val_scenes, gallery, rng),
                    "not_in_teacher_val_120": contrast(d, a, b, train_scenes, gallery, rng)}
            rec[st] = entry
        out["models"][tag] = rec
        print(f"== {tag}")
        for st, entry in rec.items():
            for label, g in entry.items():
                a, b = g["in_teacher_val_30"], g["not_in_teacher_val_120"]
                if not a or not b:
                    continue
                print(f"  {st:>5s} {label:16s} | 30 场景(参与教师选点) {a['value']:+6.2f} "
                      f"[{a['ci95'][0]:+.2f},{a['ci95'][1]:+.2f}] "
                      f"| 120 场景 {b['value']:+6.2f} "
                      f"[{b['ci95'][0]:+.2f},{b['ci95'][1]:+.2f}]")
    outdir = ROOT / "outputs" / "tables" / "_trial"
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "teacher_selection_split.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写入 {path}（试跑）")


if __name__ == "__main__":
    main()
