"""Synthetic rooms and numerical plane tests. No sensor or setup required."""

import json
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import cv2
import numpy as np

from companion.room import MODEL, Room, desk_candidate, normalize_inverse


def synthetic_room():
    """RGB 960 × 540 with a cylinder left of center on a warm tabletop."""
    rgb = np.empty((540, 960, 3), np.uint8)
    rgb[:] = [89, 160, 180]
    rgb[315:] = [179, 115, 71]
    cv2.rectangle(rgb, (231, 220), (330, 395), (200, 200, 255), -1)
    cv2.ellipse(rgb, (280, 220), (50, 11), 0, 0, 360, (180, 110, 140), -1)
    cv2.ellipse(rgb, (280, 395), (50, 11), 0, 0, 360, (200, 200, 255), -1)
    return rgb


def sloped_patch():
    y, x = np.indices((90, 160))
    offset = y - 50 - .08 * (x - 80)
    z = np.where(offset >= 0, 67 + 4 * offset, 20).astype(np.uint8)
    rgb = np.repeat(np.where(offset >= 0, 177, 70)[:, :, None], 3, axis=2).astype(np.uint8)
    return z, rgb


class RoomTests(unittest.TestCase):
    def test_inverse_order_and_small_outlier(self):
        depth = np.tile(np.arange(1, 161, dtype=np.float32), (90, 1))
        depth[0, 0] = 1e8
        grid = normalize_inverse(depth)
        self.assertEqual(grid.dtype, np.uint8)
        self.assertLess(grid[10, 30], 60)
        self.assertGreater(grid[10, 130], 195)
        self.assertLess(np.ptp(normalize_inverse(1 + depth[1:] * 1e-6)), 2)
        with self.assertRaises(ValueError):
            normalize_inverse(np.array([np.nan]))

    def test_tilted_support_clear_of_obstacle(self):
        z, rgb = sloped_patch()
        z[38:86, 63:96] = 255
        desk = desk_candidate(z, rgb)
        self.assertIsNotNone(desk)
        self.assertAlmostEqual(desk["slope"], .08, delta=.015)
        self.assertGreater(abs(desk["x"] - .5), .19)
        self.assertGreater(desk["y"], .60)
        self.assertGreater(desk["confidence"], .6)
        json.dumps(desk, allow_nan=False)

    def test_rejects_wall_unbounded_ramp_and_thin_strip(self):
        z, rgb = sloped_patch()
        wall = np.full_like(z, 115)
        ramp = np.broadcast_to(np.arange(90, dtype=np.uint8)[:, None] * 2, z.shape)
        thin = z.copy()
        thin[60:] = 30
        for candidate in (wall, ramp, thin, 255 - z):
            self.assertIsNone(desk_candidate(candidate, rgb))

    def test_missing_weights_fail_without_fetching(self):
        with patch("companion.room.MODEL", MODEL.with_suffix(".missing")):
            with self.assertRaises(FileNotFoundError):
                Room()


@unittest.skipUnless(MODEL.is_file() and find_spec("onnxruntime"), "Optional depth setup absent")
class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.room = Room()

    def test_actual_model_orders_cylinder_before_background(self):
        depth, desk = self.room.infer(synthetic_room())
        self.assertEqual(depth.shape, (90, 160))
        self.assertGreater(int(depth[45, 46]), int(depth[45, 110]) + 80)
        self.assertGreater(int(depth[84, 110]), int(depth[60, 110]) + 60)
        self.assertIsNotNone(desk)
        self.assertGreater(desk["y"], .6)
        self.assertGreater(abs(desk["x"] - .29), .14)

    def test_portrait_and_blank_inputs(self):
        rgb = synthetic_room()[:, :450]
        self.assertEqual(self.room.infer(rgb)[0].shape, (192, 160))
        blank = np.zeros_like(rgb)
        for image in (blank, blank + np.arange(540, dtype=np.uint16)[:, None, None] // 3):
            depth, desk = self.room.infer(image.astype(np.uint8))
            self.assertIsNone(desk)
            self.assertEqual(np.ptp(depth), 0)
        with self.assertRaises(ValueError):
            self.room.infer(rgb[:, :, 0])

    def test_sensor_noise_alone_cannot_create_depth_contrast(self):
        noisy = np.random.default_rng(0).normal(130, 5, (720, 1280, 3)).astype(np.uint8)
        depth, desk = self.room.infer(noisy)
        self.assertIsNone(desk)
        self.assertTrue(np.all(depth == 128))
