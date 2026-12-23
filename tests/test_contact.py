import unittest
from dataclasses import replace

import numpy as np

from companion.contact import Contact, Observation, Patch, Release, Stance


DESK = Patch(7, (0, 0.1, 1), (1, 0, 0), (0, 0, 1), (0.18, 0.12))
FEET = Stance((-0.02, 0), (0.02, 0), 0.005)


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.contact = Contact(max_age_ms=100)
        self.initial = Observation(0, 1, 0, DESK)
        self.assertFalse(self.contact.land(FEET))
        self.contact.advance(0, self.initial)
        self.assertTrue(self.contact.land(FEET))

    def test_material_anchors_follow_turn_and_translation(self):
        turned = replace(DESK, center_m=(0.10, 0.05, 0.8), axis_u=(0, 0, 1), axis_v=(-1, 0, 0))
        self.assertIsNone(self.contact.advance(33, Observation(0, 2, 33, turned)))
        np.testing.assert_allclose(self.contact.feet_m, [[0.1, 0.05, 0.78], [0.1, 0.05, 0.82]])
        self.assertFalse(self.contact.land(Stance((0, 0), (0.02, 0), 0.005)))

    def test_full_sole_and_uncertainty_must_fit(self):
        for half_width, error in [(0.024, 0), (0.028, 0.004)]:
            narrow = replace(DESK, half_size_m=(half_width, 0.2), edge_error_m=error)
            self.assertIsNone(narrow.map_feet(FEET))
        self.assertEqual(self.contact.advance(33, Observation(0, 2, 33, narrow)), Release.UNSAFE)
        self.assertIsNone(self.contact.feet_m)
        self.assertFalse(self.contact.land(FEET))

    def test_explicit_loss_releases_once_and_return_does_not_replant(self):
        self.assertEqual(self.contact.advance(34, Observation(0, 2, 33, None)), Release.LOST)
        self.assertIsNone(self.contact.feet_m)
        self.assertIsNone(self.contact.advance(67, Observation(0, 3, 66, DESK)))
        self.assertIsNone(self.contact.feet_m)
        self.assertTrue(self.contact.land(FEET))

    def test_replacement_surface_cannot_inherit_contact(self):
        book = replace(DESK, track_id=8)
        self.assertEqual(self.contact.advance(33, Observation(0, 2, 33, book)), Release.LOST)
        self.assertIsNone(self.contact.feet_m)

    def test_late_delivery_does_not_renew_lifetime(self):
        self.contact.advance(85, Observation(0, 2, 10, DESK))
        self.assertIsNone(self.contact.advance(109))
        self.assertIsNotNone(self.contact.feet_m)
        self.assertEqual(self.contact.advance(110), Release.EXPIRED)
        self.assertFalse(self.contact.land(FEET))
        self.assertIsNone(self.contact.advance(111))

    def test_camera_reset_rejects_old_results_even_with_newer_ids(self):
        self.assertEqual(self.contact.reset_view(), Release.VIEW_CHANGED)
        self.contact.advance(40, Observation(0, 100, 35, DESK))
        self.assertFalse(self.contact.land(FEET))
        self.contact.advance(45, Observation(1, 1, 41, DESK))
        self.assertTrue(self.contact.land(FEET))
        self.assertIsNone(self.contact.advance(50, Observation(0, 101, 48, None)))
        self.assertIsNotNone(self.contact.feet_m)

    def test_delayed_sample_cannot_undo_loss(self):
        self.contact.advance(65, Observation(0, 3, 60, None))
        self.contact.advance(66, Observation(0, 2, 40, DESK))
        self.assertFalse(self.contact.land(FEET))

    def test_disallow_lookahead_and_time_reversal(self):
        with self.assertRaises(ValueError):
            self.contact.advance(10, Observation(0, 2, 11, None))
        self.contact.advance(9)
        with self.assertRaises(ValueError):
            self.contact.advance(8)
        self.assertIsNotNone(self.contact.feet_m)

    def test_invalid_local_frame(self):
        with self.assertRaises(ValueError):
            replace(DESK, axis_v=(1, 0, 0))
        with self.assertRaises(ValueError):
            replace(FEET, right_m=(-0.02, 0))
