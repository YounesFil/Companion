import unittest

import numpy as np

from companion.occlusion import Order, depth_order


class OrderingTests(unittest.TestCase):
    def test_hand_and_chest_can_have_opposite_order_in_one_frame(self):
        depth = [[0.55, 1.2, 1.2, 0.55]]
        body = [[0.8, 0.8, 0.8, np.inf]]
        np.testing.assert_array_equal(
            depth_order(depth, body, 0.02),
            [[Order.REAL_IN_FRONT, Order.CREATURE_IN_FRONT,
              Order.CREATURE_IN_FRONT, Order.OUTSIDE]],
        )

    def test_same_hand_crosses_near_then_far(self):
        y, x = np.indices((720, 1280), dtype=np.float32)
        disc = (x - 640) ** 2 + (y - 360) ** 2 <= 48 ** 2
        shell = np.where(disc, 0.8, np.inf).astype(np.float32)
        for distance, expected in [(0.6, Order.REAL_IN_FRONT), (1.0, Order.CREATURE_IN_FRONT)]:
            for center in (600, 640, 680):
                hand = (np.abs(x - center) < 12) & (np.abs(y - 360) <= 50)
                scene = np.where(hand, distance, 1.3)
                result = depth_order(scene, shell, 0.01)
                self.assertTrue(np.any(hand & disc))
                self.assertTrue(np.all(result[hand & disc] == expected))
                self.assertTrue(np.all(result[disc & ~hand] == Order.CREATURE_IN_FRONT))
                self.assertTrue(np.all(result[~disc] == Order.OUTSIDE))

    def test_per_pixel_depth_of_curved_body(self):
        result = depth_order([[1, 1, 1]], [[1.1, 0.8, 1.1]], [[0.02, 0.03, 0.2]])
        np.testing.assert_array_equal(
            result, [[Order.REAL_IN_FRONT, Order.CREATURE_IN_FRONT, Order.UNKNOWN]]
        )

    def test_missing_and_ambiguous_are_not_free_space(self):
        real = [[np.nan, 0, -1, np.inf, 1, 0.875, 1.125, 0.2]]
        error = np.full((1, 8), 0.125)
        error[0, -1] = np.inf
        self.assertTrue(np.all(depth_order(real, np.ones((1, 8)), error) == Order.UNKNOWN))

    def test_receding_probe_cannot_uncover_itself(self):
        real = np.linspace(0.25, 2, 200).reshape(10, 20)
        blocked = np.zeros_like(real, dtype=bool)
        for z in np.linspace(0.1, 2.2, 40):
            current = depth_order(real, np.full_like(real, z), 0.015) == Order.REAL_IN_FRONT
            self.assertTrue(np.all(current[blocked]))
            blocked = current
        self.assertTrue(blocked.all())

    def test_no_implicit_resampling(self):
        for creature, error in [([[1, 1]], 0), ([[1]], -1), ([[1]], [0.1])]:
            with self.assertRaises(ValueError):
                depth_order([[1]], creature, error)
