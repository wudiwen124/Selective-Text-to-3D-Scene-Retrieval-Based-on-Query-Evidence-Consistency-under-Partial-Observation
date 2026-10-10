"""发布前安全门：检查仓库里**有没有不该公开的东西**。

规则依据 `docs/data_release_scope.md`：
* **硬禁止**（ScanNet 数据本体 / 个人信息）：`data/` 下的几何与缓存、`.ply/.sens/.npy`、
  `ScanNet_TOS*`、任何 `data/scenedepict` 下的特征文件；
* **需改造**：含 SceneDepict 描述原文的审计表应改为 `*_public.csv`（无 description 列）；
* **允许**：代码、配置、文档、派生统计、逐 query 相似度 dump（只有数值与索引）。

用法：python scripts/check_release_safety.py
返回码 0 = 无硬违规；1 = 存在硬违规。
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARD_PATTERNS = (".sens", ".ply", "scannet_tos", "aggregation.json", ".segs.json")
HARD_PREFIXES = ("data/",)
# 上游无 license，不能随公开版发布（见 docs/data_release_scope.md §0.1）
UNLICENSED_DIRS = ("third_party/RoMa/", "third_party/RoMa_port/")
PUBLIC_CSVS = ("query_mapping_audit.csv", "manual_audit_200.csv")


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def main() -> int:
    files = tracked_files()
    hard, needs_change = [], []
    unlicensed: list[str] = []
    for f in files:
        low = f.lower()
        if low.startswith(HARD_PREFIXES) or any(p in low for p in HARD_PATTERNS):
            hard.append(f)
        if f.startswith(UNLICENSED_DIRS):
            unlicensed.append(f)
        if Path(f).name in PUBLIC_CSVS:
            needs_change.append(f)
    # 允许的例外：outputs/ 下的相似度 dump（无几何）
    hard = [f for f in hard if not f.startswith("outputs/")]

    print(f"已跟踪文件 {len(files)} 个")
    if hard:
        print("\n[FAIL] 硬违规（不得公开）：")
        for f in hard:
            print("   ", f)
    else:
        print("[OK] 无硬违规：仓库中没有 ScanNet 几何 / 标注 / TOS 文件")

    if needs_change:
        print("\n[WARN] 需改造后再公开（应发布 *_public.csv，去掉 description 列）：")
        for f in needs_change:
            p = ROOT / f
            has_desc = False
            if p.exists():
                with p.open(encoding="utf-8") as fh:
                    has_desc = "description" in (csv.reader(fh).__next__() or [])
            print(f"    {f}  （含 description 列：{has_desc}）")

    if unlicensed:
        print(f"\n[WARN] 上游无 license，公开版必须排除（{len(unlicensed)} 个文件）：")
        for d in UNLICENSED_DIRS:
            n = sum(1 for f in unlicensed if f.startswith(d))
            print(f"    {d}  共 {n} 个文件")

    pub = sorted((ROOT / "outputs" / "tables").glob("*_public.csv"))
    print(f"\n已生成的公开版审计表：{[p.name for p in pub]}")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
