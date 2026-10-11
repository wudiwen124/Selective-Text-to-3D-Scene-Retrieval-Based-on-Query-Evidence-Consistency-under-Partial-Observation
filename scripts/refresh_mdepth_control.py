"""R2 收尾：把**三角形渲染**的 mdepth 条件并回统一 dump，并归档旧（顶点投影）结果。

步骤：
  1. 归档旧的 `region_variants_<tag>.json/csv` → `*_vertexzbuffer.json/csv`
     （旧口径的结果本身是 R2 的证据，必须留档，不能直接删）；
  2. 把 `dump_mdepth2_<tag>.npz`（`make_mesh_depth_clouds_v2.py` + `eval_region_variants.py --only mdepth*`
     的产物）里的 `mdepth*` 条件**替换**进 `dump_unified_<tag>.npz`，写出 `dump_unified2_<tag>.npz`；
  3. 打印新旧 mdepth 的 R@1 对照，便于先肉眼确认方向。

之后手动跑（或由本脚本提示）：
    python scripts/analyze_region_variants.py --tag v3b --dump outputs/distill/dump_unified2_v3b.npz
  它会覆盖 `outputs/tables/region_variants_v3b.json`，接着重跑 `make_paper_tables.py`
  （陈旧性检查会保证没有"新数据旧表"）。

用法：python scripts/refresh_mdepth_control.py [--tag v3b] [--tag bpartial_a]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DISTILL = ROOT / "outputs" / "distill"
TABLE = ROOT / "outputs" / "tables"
STAGES = ("20", "40", "60", "80", "final")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", action="append", default=None)
    args = ap.parse_args()
    tags = args.tag or ["v3b", "bpartial_a"]
    for tag in tags:
        unified = DISTILL / f"dump_unified_{tag}.npz"
        fresh = DISTILL / f"dump_mdepth2_{tag}.npz"
        if not fresh.exists():
            print(f"[{tag}] 缺 {fresh.name}，先跑 eval_region_variants.py --only mdepth*")
            continue
        # 1) 归档旧对照结果
        for ext in ("json", "csv"):
            old = TABLE / f"region_variants_{tag}.{ext}"
            arch = TABLE / f"region_variants_{tag}_vertexzbuffer.{ext}"
            if old.exists() and not arch.exists():
                shutil.copy2(old, arch)
                print(f"[{tag}] 归档旧结果 → {arch.name}")
        # 2) 合并 mdepth 条件
        d = {k: v for k, v in np.load(unified, allow_pickle=True).items()}
        f = {k: v for k, v in np.load(fresh, allow_pickle=True).items()}
        mdepth_keys = [k for k in f if k.startswith(("ranks_mdepth", "queries_mdepth",
                                                     "top1_mdepth", "pred_mdepth"))]
        if not mdepth_keys:
            print(f"[{tag}] {fresh.name} 里没有 mdepth 条件，跳过")
            continue
        old_r1 = {}
        for st in STAGES:
            key = f"ranks_mdepth{st}"
            if key in d:
                old_r1[st] = round(100 * float((np.asarray(d[key]) < 1).mean()), 2)
            d.pop(key, None)
            d.pop(f"queries_mdepth{st}", None)
            d.pop(f"top1_mdepth{st}", None)
        new_r1 = {}
        for key in mdepth_keys:
            d[key] = f[key]
            if key.startswith("ranks_mdepth"):
                st = key.replace("ranks_mdepth", "")
                new_r1[st] = round(100 * float((np.asarray(f[key]) < 1).mean()), 2)
        out = DISTILL / f"dump_unified2_{tag}.npz"
        np.savez_compressed(out, **d)
        print(f"[{tag}] 写入 {out.name}（mdepth 条件 {len(mdepth_keys)} 个）")
        print(f"    mdepth R@1 旧(顶点投影) → 新(三角形渲染)：")
        for st in STAGES:
            if st in old_r1 or st in new_r1:
                print(f"      {st:>5s}: {old_r1.get(st, '--')} → {new_r1.get(st, '--')}")


if __name__ == "__main__":
    raise SystemExit(main())
