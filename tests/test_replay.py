from math import cos, sin
import unittest

import numpy as np

from companion.camera import Pinhole
from companion.contact import Contact, Observation, Patch, Release, Stance
from companion.occlusion import Order
from diagnostics.replay import draw, sequence


class IntegratedReplayTests(unittest.TestCase):
    def test_ten_seconds_of_known_motion(self):
        camera = Pinhole(1280, 720, 960, 960, 639.5, 359.5)
        stance = Stance((-0.026, 0.01), (0.026, 0.01), 0.011)
        contact = Contact()
        for i in range(300):
            t = i / 30
            stamp = round(t * 1000)
            angle = 0.5 * sin(1.7 * t)
            c, s = cos(angle), sin(angle)
            x, y, z = 0.1 * sin(t), 0.04 * cos(t), 0.8 + 0.12 * sin(2 * t)
            patch = Patch(4, (x, y, z), (c, s, 0), (0.6 * s, -0.6 * c, 0.8), (0.1, 0.1))
            self.assertIsNone(contact.advance(stamp, Observation(0, i, stamp, patch)))
            if i == 0:
                self.assertTrue(contact.land(stance))
            # Independent scalar projection of the two material points.
            scale = 960 / (z + 0.008)
            expected = [
                (639.5 + scale * (x + d*c + 0.006*s), 359.5 + scale * (y + d*s - 0.006*c))
                for d in (-0.026, 0.026)
            ]
            np.testing.assert_allclose(
                camera.project(contact.feet_m), expected, rtol=0, atol=1e-9, err_msg=f"frame {i}"
            )

    def test_contact_and_generation_history(self):
        frames = sequence()
        self.assertEqual([f.feet is not None for f in frames], [True] * 4 + [False] * 2)
        self.assertEqual(frames[4].release, Release.LOST)
        for frame in frames[:4]:
            self.assertAlmostEqual(np.linalg.norm(frame.feet[0] - frame.feet[1]), 0.052)

    def test_occluder_changes_only_overlapping_pixels(self):
        _, reference, near, far, *_ = sequence()
        _, clear_mask = draw(reference)
        _, near_mask = draw(near)
        _, far_mask = draw(far)
        np.testing.assert_array_equal(clear_mask, far_mask)
        changed = near_mask != far_mask
        self.assertGreater(np.count_nonzero(changed), 0)
        self.assertTrue(np.all(near_mask[changed] == Order.REAL_IN_FRONT))
        self.assertTrue(np.all(far_mask[changed] == Order.CREATURE_IN_FRONT))
        y, x = np.where(changed)
        self.assertTrue(np.all((x >= 234) & (x <= 262) & (y > 28) & (y < 236)))
