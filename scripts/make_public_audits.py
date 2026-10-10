"""生成可公开发布的审计表：**去掉 SceneDepict 描述原文**，加 `query_index` 供 join。

为什么要这样做
--------------
SceneDepict-3D2T 的描述文本由 RoMa 作者在 Google Drive 公开发布，但**没有明确许可**
（其仓库也没有 LICENSE），所以我们的仓库不适合**转发**这些文本。
ScanNet 的 Terms of Use 同理：派生的审计标签可以发，"数据本体"不转发。

做法：把 `description` 列删掉，改为 `(scene_id, query_index)`——
`query_index` 是该描述在"该场景 10 条描述块"里的位置（0–9），
与官方 `3D_Text_Retrv_{split}_final_sorted.json` 的块结构一一对应
（官方 dataloader 的 `img_id = index // 10` 就是这条约定）。
读者拿官方 JSONL 就能自行 join。

用法：python scripts/make_public_audits.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAPTIONS_PER_SCENE = 10
TARGETS = {
    "query_mapping_audit.csv": "query_mapping_audit_public.csv",
    "manual_audit_200.csv": "manual_audit_200_public.csv",
}


def main() -> None:
    # (scene_id, description[:80]) -> query_index
    index_of: dict[tuple[str, str], int] = {}
    for split in ("train", "val"):
        data = json.loads((ROOT / "data" / "scenedepict" /
                           f"3D_Text_Retrv_{split}_final_sorted.json").read_text(encoding="utf-8"))
        for i, item in enumerate(data):
            index_of[(item["scene_id"], item["description"][:80])] = i % CAPTIONS_PER_SCENE

    for src_name, dst_name in TARGETS.items():
        src = ROOT / "outputs" / "tables" / src_name
        rows = list(csv.DictReader(src.open(encoding="utf-8")))
        out_fields = ["query_id", "scene_id", "query_index"] + \
            [k for k in rows[0] if k not in ("description",)]
        missing = 0
        out_rows = []
        for r in rows:
            qi = index_of.get((r["scene_id"], r.get("description", "")[:80]))
            if qi is None:
                missing += 1
                qi = -1
            nr = {k: r.get(k, "") for k in out_fields}
            nr["query_index"] = qi
            out_rows.append(nr)
        dst = ROOT / "outputs" / "tables" / dst_name
        with dst.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=out_fields)
            w.writeheader()
            w.writerows(out_rows)
        print(f"{src_name} → {dst_name}：{len(out_rows)} 行，去掉 description；"
              f"无法定位 query_index 的 {missing} 行（记为 -1）")


if __name__ == "__main__":
    main()
