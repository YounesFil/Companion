import unittest
from types import SimpleNamespace

import numpy as np

from companion.temporal import SceneRange, Temporal
from tests.score_rgbd import compare, read_run


class SceneDepthTests(unittest.TestCase):
    def test_frame_composition_does_not_renormalize_distance(self):
        scale = SceneRange()
        first = scale.encode(np.array([2., 2., 2., 4., np.nan]))
        later = scale.encode(np.array([4., 4., 4., 2., 0.]))
        self.assertEqual(first[0], 143)
        self.assertEqual(first[3], later[0])
        self.assertAlmostEqual(185 / (float(later[0]) + 42), 2, delta=.02)
        self.assertEqual(later[3], first[0])
        self.assertEqual(first[4], 0)
        self.assertEqual(later[4], 0)

    def test_reset_discards_scale_and_invalid_data_cannot_seed_it(self):
        model = Temporal.__new__(Temporal)
        model.metric = True
        model.video = SimpleNamespace()
        model.reset()
        with self.assertRaises(ValueError):
            model.scale.encode(np.array([-1., np.inf, 1.]))
        self.assertIsNone(model.scale.reference)
        codes = model.scale.encode(np.array([.01, 2., 100.]))
        self.assertEqual(codes.tolist(), [255, 143, 1])
        model.reset()
        self.assertEqual(model.scale.encode(np.array([100.])).item(), 143)

    def test_score_only_common_pixels_and_source_times(self):
        truth = np.full((31, 9, 12), 2.)
        truth[30] = 4
        truth[0, 0, 0] = 0

        def row(ms, scene, value):
            return [0, ms] + [None] * 10 + [scene, [value] * 108, 50]

        baseline = read_run([row(0, False, 143), row(1000, False, 143)], truth.shape)
        rows = [row(0, True, 143), row(33, True, 143), row(1000, True, 50)]
        rows[2][13][1] = 0
        scene = read_run(rows, truth.shape)
        a, b = compare(truth, [baseline, scene])
        self.assertEqual(a["temporal"]["pairs"], 106)
        self.assertEqual(a["temporal"]["ordered"], 0)
        self.assertEqual(b["temporal"]["stable"], 0)
        self.assertIsNone(b["temporal"]["stable_error"])
        self.assertEqual(b["temporal"]["change_error"], b["temporal"]["error"])
        self.assertEqual(b["boundary"], 0)
        self.assertEqual(b["temporal"]["resolved"], 106)
        self.assertLess(b["temporal"]["error"], .01)
        self.assertEqual(b["spatial"]["pairs"], 106)
        self.assertEqual(b["frames"], 3)
