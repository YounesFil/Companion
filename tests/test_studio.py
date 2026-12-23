import unittest

import cv2
import numpy as np

from diagnostics.motion import (
    COUNT, FIRST_HIT, FPS, G, HALF_WIDTH, HEIGHT, LANE, RADIUS, REMOVAL, RESTITUTION,
    START_X, state_at,
)
from diagnostics.studio import Studio, camera_xyz, chart, depth_colors
from diagnostics.workbench import fixture


class MotionTests(unittest.TestCase):
    def test_first_impact_and_restitution(self):
        t = ((HEIGHT - RADIUS) / (G / 2))**.5
        before = state_at("bounce", t - 1e-7)
        after = state_at("bounce", t + 1e-7)
        self.assertEqual((before.hits, after.hits), (0, 1))
        self.assertAlmostEqual(after.vy / -before.vy, RESTITUTION, places=5)
        self.assertAlmostEqual(state_at("bounce", FIRST_HIT).y, RADIUS)

    def test_no_penetration_and_final_rest(self):
        for t in np.linspace(0, 4, 1001):
            self.assertGreaterEqual(state_at("bounce", t).y, RADIUS)
        final = state_at("bounce", 4)
        self.assertLess(final.x, HALF_WIDTH)
        self.assertEqual((final.speed, final.hits, final.y), (0, 7, RADIUS))
        self.assertEqual(state_at("bounce", 8), final)

    def test_edge_releases_at_boundary(self):
        t = (HALF_WIDTH - START_X) / state_at("edge", 0).vx
        self.assertAlmostEqual(state_at("edge", t).x, HALF_WIDTH)
        self.assertAlmostEqual(state_at("edge", t + .1).y, RADIUS - .005*G)
        self.assertTrue(state_at("edge", t + .1).supported_plane)

    def test_platform_removal_is_not_an_impulse(self):
        before = state_at("remove", REMOVAL - 1e-8)
        now = state_at("remove", REMOVAL)
        self.assertTrue(before.supported_plane)
        self.assertFalse(now.supported_plane)
        self.assertAlmostEqual(before.vx, now.vx)
        self.assertEqual(now.vy, 0)
        self.assertAlmostEqual(state_at("remove", REMOVAL + .1).vy, -G*.1)

    def test_skipping_samples_does_not_change_simulation(self):
        full = [state_at("bounce", i / 120) for i in range(COUNT*4)]
        sparse = [state_at("bounce", i / FPS) for i in range(0, COUNT, 7)]
        self.assertEqual(sparse, full[::28])


class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.studio = Studio()

    def test_projection_hits_surface(self):
        ball = state_at("bounce", .3)
        _, z = self.studio.render(ball)
        center = camera_xyz(ball.x, ball.y, LANE)
        x, y = np.rint(self.studio.camera.project(center)).astype(int)
        surface = self.studio.camera.unproject([x, y], z[y, x])
        self.assertAlmostEqual(np.linalg.norm(surface - center), RADIUS, places=4)

    def test_unknown_backdrop_and_removed_support(self):
        _, depth = self.studio.render(state_at("remove", 3))
        self.assertFalse(depth.any())
        self.assertEqual(tuple(depth_colors(depth)[0, 0]), (19, 24, 36))

    def test_palette_matches_reference_at_every_quantization_level(self):
        depth = np.linspace(0, 5, 4096, dtype="f").reshape(64, 64)
        ix = np.clip((4.0 - depth) * (255/2.2), 0, 255).astype("uint8")
        expected = cv2.applyColorMap(ix, cv2.COLORMAP_VIRIDIS)[..., ::-1]
        expected[depth == 0] = (19, 24, 36)
        np.testing.assert_array_equal(depth_colors(depth), expected)

    def test_repeatable_uncompressed_pixels_across_layers(self):
        body = dict(generation=7, index=22, scene="bounce", layer="color", x=481, y=464)
        first, info = fixture(self.studio, body)
        other, depth = fixture(self.studio, body | {"layer": "depth"})
        self.assertEqual(info, depth)
        self.assertGreater(depth["z"], 0)
        self.assertEqual(first.time_ns, round(22 * 1e9/30))
        self.assertEqual(first.generation, 7)
        self.assertFalse(first.rgb.flags.writeable)
        self.assertFalse(np.array_equal(other.rgb, first.rgb))
        last, _ = fixture(self.studio, body)
        np.testing.assert_array_equal(first.rgb, last.rgb)

    def test_chart_phase_and_missing_depth(self):
        self.assertFalse(np.array_equal(chart(0), chart(1)))
        with self.assertRaises(ValueError):
            fixture(self.studio, dict(index=1, scene="chart", layer="depth", generation=1))
