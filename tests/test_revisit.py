import unittest
from concurrent.futures import Future
from time import monotonic
from unittest.mock import patch

import cv2
import numpy as np

from companion.spatial import Hybrid
from companion.world import World
from tests.revisit_bench import reference


class RevisitTests(unittest.TestCase):
    def setUp(self):
        cv2.setRNGSeed(19)
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(1)
        self.world = World(revisit=True)
        self.image = np.random.default_rng(19).integers(256, size=(168, 224), dtype=np.uint8)
        self.k = np.array([[200., 0, 112], [0, 200, 84], [0, 0, 1]])
        self.patch = dict(x=.5, y=.65, width=.2, height=.14, depth=.72)
        self.depth = np.full(self.image.shape, 2., np.float32)
        for _ in range(4):
            self.update()
        self.original = self.rank()["site"]
        self.assertIn(self.original, self.world.references)
        self.assertEqual(self.world.rank([], transport=True), [])
        self.assertIsNone(self.world.anchor)

    def update(self):
        self.world.update(self.image, self.depth, np.ones_like(self.depth), np.eye(3, 4), self.k)

    def rank(self):
        return self.world.rank([self.patch], transport=True)[0]

    def test_restore_only_after_fresh_visual_and_physical_evidence(self):
        self.update()
        self.assertIn(self.original, self.world.matches)
        self.assertIsNone(self.world.anchor)
        self.assertEqual(self.world.rank([], transport=True), [])
        self.world.advance(self.image)
        site = self.rank()
        self.assertTrue(site["recovered"])
        self.assertEqual(site["site"], self.original)
        self.assertIsNotNone(self.world.anchor)
        self.assertNotIn(self.original, self.world.matches)

    def test_changed_support_depth_invalidates_identity_despite_matching_texture(self):
        self.depth[90:130, 90:135] = 1.
        self.world.surfaces.clear()
        self.update()
        self.assertNotEqual(self.rank().get("site"), self.original)

    def test_crossing_after_keyframe_prevents_recovery(self):
        self.update()
        covered = self.image.copy()
        covered[96:126, 99:126] = 0
        self.world.advance(covered)
        self.assertTrue(self.world.trusted)
        self.assertNotEqual(self.rank().get("site"), self.original)

    def test_preferred_occupied_site_wins(self):
        self.update()
        other = dict(self.patch, x=.25)
        selected = self.world.rank([self.patch, other], True, (.25, .65, .72))[0]
        self.assertAlmostEqual(selected["x"], .25)
        self.assertNotEqual(selected["site"], self.original)

    def test_replaced_texture_at_same_depth_is_not_a_return(self):
        # Move a textured object independently of the fixed surroundings.
        self.image[94:124, 97:127], self.image[94:124, 150:180] = (
            self.image[94:124, 150:180].copy(), self.image[94:124, 97:127].copy())
        self.update()
        self.assertTrue(self.world.trusted)
        self.assertNotIn(self.original, self.world.matches)
        self.assertNotEqual(self.rank().get("site"), self.original)

    def test_camera_translation_recovers_pin_at_new_coordinates(self):
        self.image = cv2.warpAffine(self.image, np.float32([[1, 0, 14], [0, 1, 0]]), (224, 168))
        for _ in range(4):
            self.update()
        expected = self.patch["x"] + 14 / 224
        seen = dict(self.patch, x=expected + .01)
        site = self.world.rank([seen], transport=True)[0]
        self.assertEqual(site.get("site"), self.original)
        self.assertLess(abs(site["x"] - expected), .005)

    def test_default_tracker_does_not_extract_descriptors(self):
        world = World()
        with patch("companion.world.View.observe") as observe:
            for _ in range(4):
                world.update(self.image, self.depth, np.ones_like(self.depth), np.eye(3, 4), self.k)
            world.rank([self.patch], transport=True)
        observe.assert_not_called()
        self.assertFalse(world.references)

    def test_expiry_and_reset(self):
        self.update()
        with patch("companion.world.monotonic", return_value=monotonic() + 7):
            self.assertNotEqual(self.rank()["site"], self.original)
        self.assertNotIn(self.original, self.world.references)
        self.world.reset()
        self.assertFalse(self.world.references)
        self.assertFalse(self.world.matches)
        self.assertIsNone(self.world.observation)

    def test_refresh_cannot_publish_an_older_revision_of_the_same_id(self):
        model = Hybrid.__new__(Hybrid)
        model.world = self.world
        scene = World(revisit=True)
        scene.matches[self.original] = object()
        scene.serial = self.original
        scene.anchor = model.world.anchor = np.ones((1, 3))
        model.pending = Future()
        model.pending.set_result(scene)
        model.started = monotonic()
        model.history_gray = []
        model.accept_refresh()
        self.assertIsNone(model.world.anchor)
        self.assertFalse(model.world.matches)
        self.assertEqual(model.world.next_site, self.original)


class ReferenceTests(unittest.TestCase):
    def test_camera_motion_and_independent_depth_change(self):
        image = np.full((480, 640), 10000, np.uint16)
        origin = np.array([0., 0., 0., 0., 0., 0., 1.])
        moved = origin.copy()
        moved[0] = .2
        center = np.array([320., 240.])
        xy, status = reference(center, (image, origin), (image, moved), np.ones(2))
        self.assertEqual(status, "consistent")
        np.testing.assert_allclose(xy, [267.5, 240.])
        for depth, expected in [(5000, "changed"), (0, "unknown")]:
            observed = np.full_like(image, depth)
            self.assertEqual(reference(center, (image, origin), (observed, moved), np.ones(2))[1], expected)
