"""把 R2 的新条件并入统一 dump，产出 `dump_unified2_<tag>.npz`（正式统计的新来源）。

并入两类条件：
  1. **mdepth（三角形渲染版）** 替换旧的顶点投影版 —— `dump_mdepth2_<tag>.npz`；
  2. **共同有效射线对照** `scommon<stage>`（传感器深度）/ `mcommon<stage>`（网格深度）
     —— `dump_common_<tag>.npz`，两者由同一段代码、同一批像素、同一采样规则产出，
     唯一差别是深度值来源，因此 `mcommon − scommon` 是**唯一干净的深度来源对照**。

⚠️ 同时要记住（写论文时必须交代）：`stage` 条件用的是 pipeline 自己的表示
（**观测体素中心**、含自由空间、体素平均 mesh 色），而 scommon/mcommon/mdepth 是
**表面反投影点**（最近 mesh 顶点色）。所以 `mdepth − stage` / `scommon − stage`
这类跨表示的比较混合了"表示差异"，不能解读成深度来源效应。

用法：python scripts/merge_unified2.py
产出：outputs/distill/dump_unified2_{v3b,bpartial_a}.npz
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DISTILL = ROOT / "outputs" / "distill"


def main() -> None:
    for tag in ("v3b", "bpartial_a"):
        base = {k: v for k, v in np.load(DISTILL / f"dump_unified_{tag}.npz",
                                         allow_pickle=True).items()}
        added, replaced = 0, 0
        for extra in (f"dump_mdepth2_{tag}.npz", f"dump_common_{tag}.npz"):
            path = DISTILL / extra
            if not path.exists():
                print(f"[{tag}] 缺 {extra}，跳过")
                continue
            d = {k: v for k, v in np.load(path, allow_pickle=True).items()}
            for key, val in d.items():
                if key.startswith("ranks_mdepth") or key.startswith("queries_mdepth") \
                        or key.startswith("top1_mdepth"):
                    if key not in base:
                        added += 1
                    else:
                        replaced += 1
                else:
                    added += 1
                base[key] = val
        out = DISTILL / f"dump_unified2_{tag}.npz"
        np.savez_compressed(out, **base)
        print(f"[{tag}] → {out.name}（新增/替换条件键 {added + replaced} 个，"
              f"其中 mdepth 替换 {replaced}）")


if __name__ == "__main__":
    main()
