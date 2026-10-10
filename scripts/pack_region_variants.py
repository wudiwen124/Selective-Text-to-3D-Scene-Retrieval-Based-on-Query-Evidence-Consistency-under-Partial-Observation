"""把逐场景的 region_variants 打成一个 mmap 大数组，供评测脚本按条件切片。

为什么需要：逐场景 npz 里各有 50 朵云，评测时"按条件"读会反复解压同一个文件
（150 场景 × 56 条件 ≈ 20 GB 解压），实测把 15 分钟的编码拖成 1 小时。
打成 (n_scenes, n_conditions, 2048, 6) 的 float32 大数组后，评测用
`np.load(..., mmap_mode="r")` 秒开、按条件切片即可，内存也不再需要缓存全部点云。

用法：python scripts/pack_region_variants.py --draws 5
产出：data/processed/region_variants_packed.npy + .keys.json（条件键顺序）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STAGE_TAGS = ("20", "40", "60", "80", "final")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def read_list(path: Path) -> list[str]:
    return [l.split()[0] for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants-dir", default=str(ROOT / "data" / "processed" / "region_variants"))
    ap.add_argument("--gallery", default=str(ROOT / "configs" / "prototype_scenes.txt"))
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "region_variants_packed.npy"))
    args = ap.parse_args()
    gallery = read_list(Path(args.gallery))
    keys = [f"{kind}{r}_{tag}" for r in range(1, args.draws + 1)
            for kind in ("contig", "scat") for tag in STAGE_TAGS]
    arr = np.zeros((len(gallery), len(keys), 2048, 6), np.float32)
    started = time.perf_counter()
    missing = 0
    for gi, scene in enumerate(gallery):
        z = np.load(Path(args.variants_dir) / f"{scene}.npz")
        for ki, key in enumerate(keys):
            xk = f"{key}_xyz"
            if xk not in z:
                missing += 1
                continue
            pts = np.concatenate([z[xk], z[f"{key}_rgb"]], -1)
            arr[gi, ki, : len(pts)] = pts[:2048]        # 全部为 2048，保险起见截断
        if (gi + 1) % 50 == 0:
            print(f"  {gi + 1}/{len(gallery)}", flush=True)
    out = Path(args.out)
    np.save(out, arr)
    out.with_suffix(".keys.json").write_text(
        json.dumps({"keys": keys, "scenes": gallery}, ensure_ascii=False), encoding="utf-8")
    print(f"打包完成 {arr.shape}（{arr.nbytes / 1e6:.0f} MB），缺 {missing} 个条件，"
          f"用时 {(time.perf_counter() - started) / 60:.1f} min")
    print(f"写入 {out}")


if __name__ == "__main__":
    main()
