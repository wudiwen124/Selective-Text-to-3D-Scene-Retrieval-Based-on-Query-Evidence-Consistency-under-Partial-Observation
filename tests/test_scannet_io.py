from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t3sr.scannet_io import pack_voxels, unpack_voxels, voxel_indices  # noqa: E402


class VoxelPackingTests(unittest.TestCase):
    def test_round_trip_signed_coordinates(self):
        values = np.asarray([[-100, 0, 12], [1, 2, 3], [999, -500, 0]], dtype=np.int32)
        packed = pack_voxels(values)
        restored = unpack_voxels(packed)
        self.assertEqual({tuple(row) for row in values}, {tuple(row) for row in restored})

    def test_voxelization_floor_for_negative_values(self):
        points = np.asarray([[-0.01, 0.0, 0.049], [0.05, 0.10, 0.11]], dtype=np.float32)
        actual = voxel_indices(points, 0.05)
        expected = np.asarray([[-1, 0, 0], [1, 2, 2]], dtype=np.int32)
        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()

