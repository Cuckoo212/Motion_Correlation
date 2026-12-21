import unittest

import numpy as np

from cable_pointcloud.first_grasp import next_grasp_offsets


class NextGraspTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((60, 120), dtype=bool)
        self.mask[30, 20:81] = True
        self.depth = np.full(self.mask.shape, 1000, dtype=np.uint16)
        self.matrix = np.array([[1000, 0, 50], [0, 1000, 30], [0, 0, 1]])
        self.point = np.array([0., 0., 1.])
        self.grasp_mask = np.zeros_like(self.mask)
        self.grasp_mask[30, 45:56] = True

    def offsets(self):
        return next_grasp_offsets(
            self.mask, self.depth, self.matrix, self.point, self.grasp_mask)

    def test_alternates_and_keeps_tip_clearance(self):
        candidates = self.offsets()
        self.assertEqual([c['offset_cm'] for c in candidates], [1, -1, 2, -2])
        np.testing.assert_allclose(
            [c['point'] for c in candidates],
            [[-.01, 0, 1], [.01, 0, 1], [-.02, 0, 1], [.02, 0, 1]])

    def test_invalid_depth_stops_only_affected_direction(self):
        self.depth[30, 36:40] = 0
        self.assertEqual([c['offset_cm'] for c in self.offsets()], [-1, -2])

    def test_seed_on_a_crossing_has_no_offsets(self):
        self.mask[15:46, 50] = True
        self.assertEqual(self.offsets(), [])
