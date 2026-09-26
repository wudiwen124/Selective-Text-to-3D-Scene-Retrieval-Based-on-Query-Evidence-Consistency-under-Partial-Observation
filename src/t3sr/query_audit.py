"""Gate-0 的 object-groundable query audit 与 gallery 判别性统计。

把 2026-09-25 的 30-query 三场景 pilot 升级成面向 20-scene prototype 的正式版本，
对应研究计划里 Gate 0 的最后一块交付：

  * query object noun -> ScanNet raw category 的确定性映射与 MapRate
  * query object count $M$ 的分布
  * annotation-level gallery ambiguity $|\\mathcal C_{\\rm ann}(q)|$ 与 $D_{\\rm abs}$
  * 用 train split 冻结 $\\widehat F^{\\rm train}_s$ 的查表变换（$s\\in\\{1,2,\\ge3\\}$）

四条设计约束：

1. **词典来自外部本体表**（``scannetv2-labels.combined.tsv`` 的 ``raw_category``），
   不从被评测数据里反推，避免循环定义；
2. **同义归一只做确定性那一层**；上下位／粒度歧义（armchair vs chair、
   ottoman vs coffee table、closet vs cabinet）不静默合并，记为 ``near_miss``
   交人工 audit 判定；
3. **单复数视为同一对象**：ScanNet 本体表里 ``cabinet`` 与 ``cabinets``、
   ``curtain`` 与 ``curtains`` 是彼此独立的类别，而自然语言里只是数差别，
   因此做等价类闭包，命中任意一种拼写即视为对象存在；
4. **剔除同形词与结构词**：本体表里存在 ``can`` / ``light`` / ``stand`` / ``seat``
   / ``wood`` 这类与常用英文非名词同形的类别，直接从描述里匹配会制造大量假阳性
   （例如把 "you can find" 的 can 当成易拉罐），因此列入停用表。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math
import re


# 结构性标签：几乎出现在每个室内场景，不构成 query object unit。沿用 30-query
# pilot 的定义，保证两轮结果可直接比较。
EXCLUDED_CANONICAL = {"wall", "floor", "ceiling", "doorframe", "object"}

_STRUCTURAL = re.compile(
    r"(?:^|\s)(?:wall|walls|ceiling|ceilings|floor|floors|doorframe|doorframes|object)(?:\s|$)"
)

# 同形词 / 泛称停用表。每条都在 2026-09-25 的 200-query audit 里被实测为 100%
# 或接近 100% 的假阳性来源，括号里是触发它的常见上下文。
HOMOGRAPH_STOPLIST = {
    "can",        # 情态动词 "you can find"（40/40 缺失）
    "light",      # 形容词 "light blue / light wood"（23/23）
    "stand",      # 动词 "stands next to"（20/20）
    "seat",       # 泛称 "seat cushion"，且与 seating 重复（17/17）
    "seating",    # 泛称，无区分度（7/7）
    "wood",       # 材质形容词 "wooden/wood"（17/17）
    "hanging",    # 分词 "hanging on the wall"（20/20）
    "legs",       # 部件而非实例（14/14）
    "furniture",  # 泛称（8/8）
    "frame",      # 部件 "wooden frame"（5/5）
    "paper",      # 材质，且 "paper towel" 等长词已单独覆盖（6/6）
    "machine",    # 泛称，且 "washing machine" 等长词已单独覆盖（8/13）
    # 2026-09-26 人工 audit 新增：这四类在 200-query 抽查中实测 100% 缺失，
    # 且逐条读原文确认是"非物体用法"或材质形容词，不是漏标。
    "display",    # "creating a prominent display of books"（5/5 缺失）
    "cover",      # "seat cover sheet"（11/11 缺失）
    "vent",       # "the wood door at the bottom has a vent"（9/9 缺失）
    "glass",      # "a rectangular door with a glass center"（37/37 缺失，几乎都是材质）
    "centerpiece",  # "the bed itself is the prominent centerpiece of the room"（修辞用法）
}

# 确定性同义归一：surface form -> ScanNet raw_category。只放"同一个东西的不同叫法"。
DEFAULT_ALIASES = {
    "sofa": "couch",
    "television": "tv",
    "television set": "tv",
    "tv set": "tv",
    "flat screen tv": "tv",
    "flat screen television": "tv",
    "fridge": "refrigerator",
    "refrigerator freezer": "refrigerator",
    "fridge freezer": "refrigerator",
    "night stand": "nightstand",
    "garbage can": "trash can",
    "garbage bin": "trash can",
    "trash bin": "trash can",
    "trashcan": "trash can",
    "waste basket": "trash can",
    "wastebasket": "trash can",
    "bookshelf": "shelf",
    "book shelf": "shelf",
    "bookcase": "shelf",
    "bookshelves": "shelf",
    "bookshelve": "shelf",
    "bike": "bicycle",
    "computer desk": "desk",
    "dining table": "table",
    "kitchen table": "table",
    "countertop": "counter",
    "microwave oven": "microwave",
    "standing lamp": "lamp",
    "desk lamp": "lamp",
    "floor lamp": "lamp",
}

# 上下位 / 粒度歧义组：某个 unit 在 GT 缺失、但同组别的标签在 GT 存在时记为
# near_miss（标注粒度问题），不是简单映射错误。
# 每组都由 2026-09-25 的 200-query audit 实测支撑，注释里给出触发例子。
AMBIGUITY_GROUPS = [
    ["chair", "armchair", "stool", "beanbag chair", "office chair", "desk chair"],
    ["cabinet", "cupboard", "closet", "wardrobe", "kitchen cabinets", "bathroom cabinet",
     "dresser", "chest of drawers"],
    ["shelf", "bookcase", "shelving"],
    ["bag", "backpack", "purse", "handbag"],
    ["shoes", "shoe"],
    # 上下位/粒度：描述说 end table / round table，标注往往只写 table
    ["table", "desk", "coffee table", "side table", "end table", "round table",
     "dining table", "kitchen table"],
    # 描述说 "bin"，标注写成 "storage bin"（scene0002_00 实测）
    ["bin", "storage bin", "plastic bin", "plastic storage bin", "trash bin",
     "recycling bin", "compost bin", "mail bin", "basket", "laundry basket"],
    ["trash can", "recycling bin"],
    ["curtain", "blinds", "shower curtain"],
    ["tv", "monitor", "screen"],
    ["counter", "kitchen counter", "bathroom counter", "bathroom vanity"],
    ["ottoman", "footstool", "coffee table"],
    ["bed", "bunk bed", "mattress", "headboard"],
    ["lamp", "ceiling lamp", "ceiling light", "light switch", "table lamp",
     "floor lamp", "desk lamp", "standing lamp"],
    ["sink", "bathroom sink", "kitchen sink"],
    # 描述说 stairs，标注只有 staircase / stair rail（scene0357_00 实测）
    ["stair", "stairs", "staircase", "stair rail"],
    # 坐垫与抱枕在标注里合并为 pillow（scene0002_00、scene0330_00 实测）
    ["cushion", "couch cushions", "pillow"],
    ["rug", "carpet"],
    ["heater", "radiator"],
    # 扶手/栏杆：描述说 handrail，标注写 rail 或 stair rail
    ["rail", "handrail", "stair rail", "railing"],
    # 容器类粒度：pitcher / bowl 常被标成 bottle / cup
    ["bottle", "water bottle", "pitcher", "cup", "bowl", "soda can", "can"],
    # 衣架与衣物
    ["clothes", "clothes hanger", "hanger", "coat hanger"],
    # 描述说 board，标注常写 whiteboard / bulletin board
    ["board", "whiteboard", "bulletin board", "chalkboard", "blackboard"],
]

_UNIT_TO_GROUP: dict[str, int] = {}
for _index, _group in enumerate(AMBIGUITY_GROUPS):
    for _label in _group:
        _UNIT_TO_GROUP.setdefault(_label, _index)


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _plural_variants(label: str) -> set[str]:
    """一个名词标签可能的单复数写法（粗糙但确定性的英文规则）。"""
    variants: set[str] = set()
    if label.endswith("ves"):
        # 不规则复数：shelf→shelves、wolf→wolves、knife→knives
        variants.add(label[:-3] + "f")
        variants.add(label[:-3] + "fe")
    elif label.endswith("ies"):
        variants.add(label[:-3] + "y")
    elif label.endswith("es") and label.endswith(("ses", "xes", "ches", "shes")):
        variants.add(label[:-2])
    if label.endswith("s"):
        variants.add(label[:-1])
    else:
        variants.add(label + "s")
        if label.endswith("y"):
            variants.add(label[:-1] + "ies")
        elif label.endswith(("s", "x", "ch", "sh")):
            variants.add(label + "es")
    return variants


def build_label_equivalence(canonical: set[str]) -> dict[str, frozenset[str]]:
    """把本体表里互为单复数的类别并成一个等价类，返回 代表元 -> 全部写法。"""
    parent = {label: label for label in canonical}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    for label in canonical:
        for variant in _plural_variants(label):
            if variant in canonical:
                union(label, variant)

    groups: dict[str, set[str]] = defaultdict(set)
    for label in canonical:
        groups[find(label)].add(label)

    # 代表元取"最短 + 字典序最前"，即优先单数形式
    representative = {
        label: min(groups[find(label)], key=lambda item: (len(item), item))
        for label in canonical
    }
    return {
        representative[label]: frozenset(groups[find(label)]) for label in canonical
    }


@dataclass(frozen=True)
class Lexicon:
    """确定性的短语 -> object unit 映射。"""

    phrase_map: dict[str, str]
    pattern: re.Pattern[str]
    rep_of: dict[str, str]
    equivalence: dict[str, frozenset[str]]
    dropped_homographs: tuple[str, ...]

    @classmethod
    def build(cls, ontology: set[str], aliases: dict[str, str] | None = None) -> "Lexicon":
        aliases = dict(DEFAULT_ALIASES if aliases is None else aliases)
        canonical = {label for label in ontology if not _STRUCTURAL.search(label)}
        canonical -= EXCLUDED_CANONICAL
        dropped = tuple(sorted(canonical & HOMOGRAPH_STOPLIST))
        canonical -= HOMOGRAPH_STOPLIST

        equivalence = build_label_equivalence(canonical)
        rep_of = {
            label: representative
            for representative, group in equivalence.items()
            for label in group
        }

        phrase_map: dict[str, str] = {}
        for label in canonical:
            phrase_map[label] = label
        for label in sorted(canonical, key=len, reverse=True):
            for variant in _plural_variants(label):
                if variant in canonical:
                    phrase_map[variant] = variant
        for surface, target in aliases.items():
            if target in canonical:
                phrase_map[surface] = target

        ordered = sorted(phrase_map, key=len, reverse=True)
        pattern = re.compile(
            r"(?<!\w)(" + "|".join(re.escape(phrase) for phrase in ordered) + r")(?!\w)"
        )
        return cls(
            phrase_map=phrase_map,
            pattern=pattern,
            rep_of=rep_of,
            equivalence=equivalence,
            dropped_homographs=dropped,
        )

    def extract(self, text: str) -> list[str]:
        normalized = normalize_text(text)
        matched = {m.group(1) for m in self.pattern.finditer(normalized)}
        # 先经 phrase_map 落到 ScanNet 原始类别，再经 rep_of 归到单复数代表元；
        # 两步都不能省：别名（fridge->refrigerator）只在第一步生效。
        canonical = {self.phrase_map[m] for m in matched}
        return sorted({self.rep_of.get(label, label) for label in canonical})

    def spellings(self, unit: str) -> frozenset[str]:
        representative = self.rep_of.get(unit, unit)
        return self.equivalence.get(representative, frozenset({representative}))


def load_ontology(tsv_path: Path) -> set[str]:
    with tsv_path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return {
            row["raw_category"].strip().lower()
            for row in reader
            if row.get("raw_category", "").strip()
        }


def load_scene_labels(scan_root: Path, scenes: list[str]) -> dict[str, set[str]]:
    """从每个场景的 .aggregation.json 取 instance 级 label 集合。"""
    labels: dict[str, set[str]] = {}
    for scene in scenes:
        payload = json.loads(
            (scan_root / scene / f"{scene}.aggregation.json").read_text(encoding="utf-8")
        )
        labels[scene] = {group["label"].strip().lower() for group in payload["segGroups"]}
    return labels


def build_unit_masks(
    scene_labels: dict[str, set[str]], lexicon: Lexicon
) -> dict[str, int]:
    """unit -> 含该对象（任意单复数写法）的场景位掩码。"""
    scene_bit = {scene: 1 << index for index, scene in enumerate(sorted(scene_labels))}
    masks: dict[str, int] = {}
    for scene, labels in scene_labels.items():
        for unit in {lexicon.rep_of.get(l, l) for l in labels}:
            masks[unit] = masks.get(unit, 0) | scene_bit[scene]
    return masks


def scene_has_unit(unit: str, labels: set[str], lexicon: Lexicon) -> bool:
    return bool(lexicon.spellings(unit) & labels)


def candidate_count(units: list[str], masks: dict[str, int], total: int) -> int:
    if not units:
        return 0
    mask = (1 << total) - 1
    for unit in units:
        present = masks.get(unit)
        if not present:
            return 0
        mask &= present
    return bin(mask).count("1")


def d_abs(candidate_n: int, gallery_n: int) -> float | str:
    if candidate_n <= 0 or gallery_n <= 1:
        return ""
    return math.log(gallery_n / candidate_n) / math.log(gallery_n)


def near_miss_units(missing: list[str], gt_labels: set[str]) -> list[str]:
    """缺失 unit 所属歧义组内、GT 里确实存在的标签。"""
    hits: set[str] = set()
    for unit in missing:
        group_index = _UNIT_TO_GROUP.get(unit)
        if group_index is None:
            continue
        hits |= {label for label in AMBIGUITY_GROUPS[group_index] if label in gt_labels}
    return sorted(hits)


def audit_queries(
    records: list[dict],
    scene_labels: dict[str, set[str]],
    lexicon: Lexicon,
    gallery_masks: dict[str, int],
    reference_masks: dict[str, int] | None = None,
    reference_size: int = 705,
) -> list[dict]:
    """逐条 query 计算映射、缺失 unit 与 gallery 判别性。"""
    gallery_n = len(scene_labels)
    rows: list[dict] = []
    for query_id, item in enumerate(records):
        scene_id = item["scene_id"]
        gt_labels = scene_labels[scene_id]
        units = lexicon.extract(item["description"])
        missing = sorted(u for u in units if not scene_has_unit(u, gt_labels, lexicon))
        unit_set = set(units)
        candidate_scenes = [
            sid
            for sid in sorted(scene_labels)
            if unit_set and all(scene_has_unit(u, scene_labels[sid], lexicon) for u in unit_set)
        ]
        candidates = candidate_count(units, gallery_masks, gallery_n)
        assert candidates == len(candidate_scenes), (candidates, candidate_scenes)
        ref_count = (
            candidate_count(units, reference_masks, reference_size)
            if reference_masks
            else ""
        )
        rows.append(
            {
                "query_id": query_id,
                "scene_id": scene_id,
                "M": len(units),
                "description": item["description"],
                "mapped_units": "|".join(units),
                "all_mapped_units_present_in_gt": int(bool(units) and not missing),
                "missing_units": "|".join(missing),
                "near_miss_units": "|".join(near_miss_units(missing, gt_labels)),
                "candidate_count_20": candidates,
                "D_abs_20": d_abs(candidates, gallery_n),
                "candidate_count_ref": ref_count,
                "D_abs_ref": d_abs(ref_count, reference_size)
                if isinstance(ref_count, int)
                else "",
                "candidate_scenes_20": "|".join(candidate_scenes),
                "manual_review": "",
            }
        )
    return rows


def freeze_d_pct(rows: list[dict], train_scenes: set[str]) -> dict[str, list[float]]:
    """只用 train split 的 query 估计各长度分层的经验 CDF（保存排序取值）。"""
    strata: dict[str, list[float]] = {"M=1": [], "M=2": [], "M>=3": []}
    for row in rows:
        if row["scene_id"] not in train_scenes or row["D_abs_20"] == "":
            continue
        key = "M=1" if row["M"] == 1 else "M=2" if row["M"] == 2 else "M>=3"
        strata[key].append(float(row["D_abs_20"]))
    return {key: sorted(values) for key, values in strata.items()}


def d_pct(value: float | str, sorted_train: list[float]) -> float | str:
    """固定查表：value 在 train 经验分布里的分位（右连续）。"""
    if value == "" or not sorted_train:
        return ""
    return sum(1 for v in sorted_train if v <= float(value)) / len(sorted_train)


# 计划里的 controlled object-query fallback 模板。unit 数量固定，保证可审计。
CONTROLLED_TEMPLATES = {
    1: "a room containing a {0}",
    2: "a room containing a {0} and a {1}",
    3: "a room containing a {0}, a {1}, and a {2}",
}


def build_controlled_queries(
    scene_labels: dict[str, set[str]],
    lexicon: Lexicon,
    masks: dict[str, int],
    per_bin: int = 60,
    bins: tuple[int, ...] = (2, 5, 10),
    unit_counts: tuple[int, ...] = (1, 2, 3),
    seed: int = 20260925,
) -> list[dict]:
    """构造 annotation-driven 的 controlled object query 子集。

    计划中这个子集的作用是做机制验证与保底 benchmark：query 由标注对象组合 +
    固定模板生成，因此 100% 可映射、100% 在 GT 场景中存在，且 candidate count
    可以被精确控制到指定档位（用于 Probe C 的 hard candidate 分析）。

    抽样规则：对每个目标 candidate count 档位，在 gallery 里随机抽场景与对象组合，
    只保留实际落在该档位的结果，凑满 per_bin 条为止。固定 seed，可复现。
    """
    import random

    rng = random.Random(seed)
    gallery = sorted(scene_labels)
    # 每个场景可用的对象 unit（限定为本场景确实标注、且属于词典 canonical 的类别）
    scene_units = {
        scene: sorted(
            {
                lexicon.rep_of.get(label, label)
                for label in labels
                if not _STRUCTURAL.search(label)
            }
            - EXCLUDED_CANONICAL
            - HOMOGRAPH_STOPLIST
        )
        for scene, labels in scene_labels.items()
    }
    rows: list[dict] = []
    query_id = 0
    for target in bins:
        found = 0
        attempts = 0
        while found < per_bin and attempts < per_bin * 400:
            attempts += 1
            m = rng.choice(unit_counts)
            scene = rng.choice(gallery)
            pool = scene_units[scene]
            if len(pool) < m:
                continue
            units = sorted(rng.sample(pool, m))
            count = candidate_count(units, masks, len(gallery))
            if count != target:
                continue
            text = CONTROLLED_TEMPLATES[m].format(*units)
            candidates = [
                sid
                for sid in gallery
                if all(scene_has_unit(u, scene_labels[sid], lexicon) for u in units)
            ]
            rows.append(
                {
                    "query_id": query_id,
                    "scene_id": scene,
                    "template_M": m,
                    "target_candidate_count": target,
                    "candidate_count": count,
                    "D_abs": d_abs(count, len(gallery)),
                    "mapped_units": "|".join(units),
                    "candidate_scenes": "|".join(candidates),
                    "description": text,
                    "source": "controlled_annotation_template",
                }
            )
            query_id += 1
            found += 1
        print(f"  target |C_ann|={target}: 生成 {found} 条（尝试 {attempts} 次）")
    return rows
