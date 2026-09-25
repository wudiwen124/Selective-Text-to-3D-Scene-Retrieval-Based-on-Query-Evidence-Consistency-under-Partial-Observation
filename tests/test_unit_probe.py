"""unit_probe 统计实现的回归测试。"""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.unit_probe import (  # noqa: E402
    OracleEmbeddingBackbone,
    RandomScoreBackbone,
    average_precision,
    auroc,
    probe_a,
    probe_c,
    spearman,
)


class MetricTests(unittest.TestCase):
    def test_auroc_endpoints_and_ties(self):
        labels = np.array([1, 1, 0, 0], dtype=bool)
        self.assertEqual(auroc(np.array([4.0, 3.0, 2.0, 1.0]), labels), 1.0)
        self.assertEqual(auroc(np.array([1.0, 2.0, 3.0, 4.0]), labels), 0.0)
        self.assertEqual(auroc(np.array([1.0, 1.0, 1.0, 1.0]), labels), 0.5)

    def test_auroc_returns_nan_without_both_classes(self):
        self.assertTrue(np.isnan(auroc(np.array([1.0, 2.0]), np.array([True, True]))))

    def test_average_precision_perfect_and_baseline(self):
        labels = np.array([1, 1, 0, 0], dtype=bool)
        self.assertEqual(average_precision(np.array([4.0, 3.0, 2.0, 1.0]), labels), 1.0)
        # 正例被排到最后两位：命中处 precision 为 1/3 与 2/4，AP = (1/3 + 1/2)/2
        self.assertAlmostEqual(
            average_precision(np.array([1.0, 2.0, 3.0, 4.0]), labels),
            (1 / 3 + 2 / 4) / 2,
        )

    def test_spearman_monotone_and_reversed(self):
        self.assertAlmostEqual(spearman([1, 2, 3, 4, 5], [2, 4, 6, 8, 10]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4, 5], [10, 8, 6, 4, 2]), -1.0)


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenes = [f"scene{i:04d}_00" for i in range(12)]
        cls.units = ["chair", "table", "sofa", "lamp"]
        # chair 出现在前 6 个场景，table 前 4 个，sofa 前 3 个，lamp 前 5 个
        cls.labels = {}
        for index, scene in enumerate(cls.scenes):
            present = set()
            if index < 6:
                present.add("chair")
            if index < 4:
                present.add("table")
            if index < 3:
                present.add("sofa")
            if index < 5:
                present.add("lamp")
            cls.labels[scene] = present

    def test_oracle_backbone_passes_probe_a(self):
        backbone = OracleEmbeddingBackbone(self.labels, self.units)
        _, macro = probe_a(backbone, self.units, self.scenes, self.labels, min_positives=2)
        self.assertEqual(macro["macro_auroc"], 1.0)
        self.assertEqual(macro["macro_ap"], 1.0)

    def test_random_backbone_is_at_chance(self):
        backbone = RandomScoreBackbone(self.scenes, self.units, seed=7)
        _, macro = probe_a(backbone, self.units, self.scenes, self.labels, min_positives=2)
        self.assertLess(abs(macro["macro_auroc"] - 0.5), 0.25)

    def test_probe_a_skips_low_variance_units(self):
        labels = dict(self.labels)
        labels[self.scenes[0]] = labels[self.scenes[0]] | {"tv"}
        units = self.units + ["tv"]
        backbone = OracleEmbeddingBackbone(labels, units)
        rows, macro = probe_a(backbone, units, self.scenes, labels, min_positives=2)
        tv_row = next(r for r in rows if r["unit"] == "tv")
        self.assertEqual(tv_row["status"], "skipped_low_variance")
        self.assertEqual(macro["units_skipped"], 1)

    def test_probe_c_pair_accuracy_bounds(self):
        # 构造一个 query：GT 是唯一候选时不做比较，多候选时必须落在 [0,1]
        queries = [
            {"query_id": 0, "scene_id": self.scenes[1], "units": ["chair", "table"],
             "candidates": [self.scenes[0], self.scenes[1]]},
        ]
        backbone = RandomScoreBackbone(self.scenes, self.units, seed=3)
        result = probe_c(backbone, queries, self.scenes)
        self.assertEqual(result["queries_used"], 1)
        self.assertEqual(result["pair_comparisons"], 1)
        self.assertGreaterEqual(result["pair_accuracy"], 0.0)
        self.assertLessEqual(result["pair_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
