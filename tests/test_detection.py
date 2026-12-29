import unittest

import numpy as np

from companion.detection import GRID, LABELS, appearance, decode


class DetectionTests(unittest.TestCase):
    def test_appearance_uses_interior_and_excludes_tiny_crops(self):
        rgb = np.zeros((20, 20, 3), dtype=np.uint8)
        box = dict(left=0, top=0, right=1, bottom=1)
        rgb[4:16, 4:16, 0] = 255
        signature = appearance(rgb, box)
        self.assertEqual(len(signature), 64)
        self.assertEqual(signature[48], 1)
        self.assertEqual(sum(signature), 1)
        self.assertIsNone(appearance(rgb[:2, :2], box))

    def test_letterbox_and_per_category_suppression(self):
        rows = np.zeros((len(GRID), 85), np.float32)
        for i, name in enumerate(["cup", "cup", "bottle", "person"]):
            rows[i, :2] = (40-i, 20)
            rows[i, 2:4] = np.log((8, 8))
            rows[i, 4] = .95
            rows[i, 5+LABELS.index(name)] = .96
        out = decode(rows, 640, 320)
        self.assertCountEqual([p["label"] for p in out], ["cup", "bottle"])
        self.assertAlmostEqual(out[0]["left"], .45)
        self.assertAlmostEqual(out[0]["bottom"], .6)

    def test_padding_and_low_confidence_do_not_create_objects(self):
        rows = np.zeros((len(GRID), 85), np.float32)
        rows[0, :2] = (40, 70)
        rows[0, 2:4] = np.log((8, 8))
        rows[0, [4, 7]] = 1
        rows[1, [4, 7]] = .4
        self.assertEqual(decode(rows, 640, 320), [])

    def test_weak_people_only_reach_the_explicit_tracking_lane(self):
        rows = np.zeros((len(GRID), 85), np.float32)
        for i, label in enumerate(["person", "cup"]):
            rows[i, :2] = (40-i, 20)
            rows[i, 2:4] = np.log((8, 8))
            rows[i, 4] = .5
            rows[i, 5+LABELS.index(label)] = .5
        self.assertEqual(decode(rows, 640, 320), [])
        bodies = decode(rows, 640, 320, people=True)
        self.assertEqual([p["label"] for p in bodies], ["person"])
        self.assertEqual(bodies[0]["confidence"], .25)
