import unittest

import numpy as np

from companion.camera import Pinhole


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.view = Pinhole(1280, 720, 800, 780, 639.5, 359.5)

    def test_reference_axis_and_distance(self):
        points = [(0, 0, 1), (0.1, -0.1, 1), (0.1, -0.1, 2)]
        expected = [(639.5, 359.5), (719.5, 281.5), (679.5, 320.5)]
        np.testing.assert_allclose(self.view.project(points), expected)
        np.testing.assert_allclose(self.view.unproject(expected, [1, 1, 2]), points)

    def test_unclipped_grid_round_trip(self):
        uv = np.array([[[-200, 0], [0, 0]], [[639.5, 359.5], [1280, 720]]])
        points = self.view.unproject(uv, 1.2)
        np.testing.assert_allclose(self.view.project(points), uv, atol=1e-10)

    def test_asymmetric_crop_and_nonuniform_resize(self):
        resized = self.view.crop_resize((80, 20, 1000, 600), (500, 150))
        self.assertEqual(resized, Pinhole(500, 150, 400, 195, 279.5, 84.5))
        xyz = self.view.unproject((80.5, 21.5), 0.97)
        np.testing.assert_allclose(resized.project(xyz), (0, 0), atol=1e-10)

    def test_reject_invalid_projection(self):
        for z in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                self.view.project((1, 1, z))
            with self.assertRaises(ValueError):
                self.view.unproject((0, 0), z)
        with self.assertRaises(ValueError):
            self.view.crop_resize((10, 10, 1280, 720), (640, 360))
        with self.assertRaises(ValueError):
            Pinhole(1, 1, 0, 1, 0, 0)
