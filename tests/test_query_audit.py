"""query_audit 的回归测试。

这里的用例全部来自 2026-09-25 的 200-query audit 里实测踩到的坑：
别名目标词没被解析、单复数在 ScanNet 里是两个独立类别、本体表里的同形词
（can / light / stand）被当成物体。
"""

from __future__ import annotations

import sys
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.query_audit import (  # noqa: E402
    Lexicon,
    build_label_equivalence,
    d_abs,
    near_miss_units,
)


ONTOLOGY = {
    "couch", "sofa", "cabinet", "cabinets", "curtain", "curtains",
    "bin", "storage bin", "recycling bin", "trash can", "trash bin",
    "chair", "armchair", "office chair", "stool",
    "can", "light", "stand", "seat", "wood", "hanging", "legs",
    "wall", "floor", "ceiling", "doorframe", "object",
    "stairs", "staircase", "stair rail",
    "cushion", "pillow",
}


class LexiconTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lexicon = Lexicon.build(ONTOLOGY)

    def test_alias_target_is_resolved_to_canonical_label(self):
        # 别名 fridge -> refrigerator 曾经因为只查 rep_of(surface) 而漏掉
        self.assertIn("couch", self.lexicon.extract("a grey sofa"))

    def test_plural_and_singular_merge_to_one_unit(self):
        self.assertEqual(self.lexicon.extract("two wooden cabinets"), ["cabinet"])
        self.assertEqual(self.lexicon.extract("white curtain and curtains"), ["curtain"])
        self.assertIn("cabinet", self.lexicon.spellings("cabinet"))
        self.assertIn("cabinets", self.lexicon.spellings("cabinet"))

    def test_homograph_categories_are_dropped(self):
        # "you can find" 里的 can 曾被当成易拉罐
        self.assertEqual(self.lexicon.extract("you can find the light blue seat"), [])
        for dropped in ("can", "light", "stand", "seat", "wood"):
            self.assertNotIn(dropped, self.lexicon.phrase_map)

    def test_longer_phrase_wins_over_shorter_one(self):
        self.assertEqual(self.lexicon.extract("a blue storage bin"), ["storage bin"])
        self.assertEqual(self.lexicon.extract("a brown bin"), ["bin"])

    def test_structural_labels_are_not_units(self):
        self.assertEqual(self.lexicon.extract("the wall, floor and ceiling"), [])

    def test_equivalence_groups_are_symmetric(self):
        equivalence = build_label_equivalence({"cabinet", "cabinets", "couch"})
        self.assertEqual(equivalence["cabinet"], frozenset({"cabinet", "cabinets"}))
        self.assertEqual(equivalence["couch"], frozenset({"couch"}))


class StatisticsTests(unittest.TestCase):
    def test_d_abs_endpoints(self):
        self.assertAlmostEqual(d_abs(1, 20), 1.0)
        self.assertAlmostEqual(d_abs(20, 20), 0.0)
        self.assertEqual(d_abs(0, 20), "")

    def test_near_miss_reports_group_member_present_in_gt(self):
        self.assertEqual(near_miss_units(["bin"], {"storage bin"}), ["storage bin"])
        self.assertEqual(near_miss_units(["stairs"], {"staircase"}), ["staircase"])
        self.assertEqual(near_miss_units(["sofa"], {"couch"}), [])


if __name__ == "__main__":
    unittest.main()
