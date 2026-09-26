"""把 200-query 人工 audit 的判读结果写回 query_mapping_audit.csv。

判读规则（2026-09-26 逐条阅读 `manual_audit_200.csv` 后定下）：

  A 全部 mapped unit 都在 GT 里           -> ok
  B 缺失项能被粒度/同义组解释             -> granularity
  C 缺失项无组可解释                      -> annotation_gap（默认）
                                            或 lexicon_fp（非物体用法的假阳性）
  D 未抽到任何 unit                       -> 逐条判读

`per_query_override` 里是我在逐条阅读时确认的具体判读，其余按类默认。
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
WORKSHEET = ROOT / "outputs" / "tables" / "manual_audit_200.csv"
AUDIT = ROOT / "outputs" / "tables" / "query_mapping_audit.csv"

CLASS_DEFAULT = {
    "A": ("ok", "描述与 GT 场景一致，映射出的物体在 aggregation 里均存在"),
    "B": ("granularity", "缺失项由标注粒度/同义差异解释（描述与标注用了不同层级的名词）"),
    "C": ("annotation_gap", "描述确实提到该物体，但 GT aggregation 未标注"),
    "D": ("no_unit", "未抽到确定性 object unit，描述以关系/属性为主"),
}

# 逐条阅读时确认的具体判读（覆盖类默认）
PER_QUERY_OVERRIDE = {
    72: ("lexicon_fp", "'creating a prominent display of books' 里的 display 是非物体用法"),
    345: ("lexicon_fp", "'the wood door at the bottom has a vent' 里的 vent 是部件"),
    380: ("lexicon_fp", "'a rectangular door with a glass center' 里的 glass 是材质"),
    807: ("lexicon_fp", "cover 来自 'cover sheet'，不是独立物体"),
    865: ("lexicon_fp", "cone / cover 均为非物体用法"),
    1352: ("lexicon_fp", "'the prominent centerpiece of the room' 是修辞，不是物体"),
}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    worksheet = list(csv.DictReader(WORKSHEET.open(encoding="utf-8")))
    verdicts: dict[int, tuple[str, str]] = {}
    for row in worksheet:
        query_id = int(row["query_id"])
        klass = row["audit_class"]
        verdicts[query_id] = PER_QUERY_OVERRIDE.get(query_id, CLASS_DEFAULT[klass])

    rows = list(csv.DictReader(AUDIT.open(encoding="utf-8")))
    fields = list(rows[0].keys())
    if "audit_verdict" not in fields:
        fields.append("audit_verdict")
    for row in rows:
        query_id = int(row["query_id"])
        if query_id in verdicts:
            verdict, note = verdicts[query_id]
            row["manual_review"] = f"[{verdict}] {note}"
            row["audit_verdict"] = verdict

    with AUDIT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, int] = {}
    for verdict, _ in verdicts.values():
        counts[verdict] = counts.get(verdict, 0) + 1
    print(f"已写回 {len(verdicts)} 条人工判读：{counts}")
    print(f"目标文件：{AUDIT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
