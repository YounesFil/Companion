from concurrent.futures import Future
from time import monotonic
import unittest
from unittest.mock import Mock, patch

import numpy as np

from companion.spatial import Hybrid
from companion.surfaces import SurfaceMap, confirm_footprint
from companion.world import World, project


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[150., 0, 80], [0, 150, 45], [0, 0, 1]])
        self.pose = np.eye(3, 4)
        self.gray = np.random.default_rng(19).integers(256, size=(90,160), dtype=np.uint8)
        self.z = np.full(self.gray.shape, 2., np.float32)
        self.conf = np.ones_like(self.z)
        self.ramp = np.repeat((40+np.arange(90)*2)[:,None], 160, axis=1).astype(np.uint8)

    def test_plane_reprojects_after_motion_and_expires(self):
        surface = SurfaceMap()
        for _ in range(5):
            surface.add(self.z, self.conf, self.k, self.pose)
        self.assertEqual(len(surface.frames), 3)
        moved = self.pose.copy()
        moved[0,3] = .1
        surface.advance()
        xyz = surface.intersect((.55,.6), self.z.shape, self.k, moved)
        uv,z = project(xyz, self.k, moved)
        np.testing.assert_allclose(uv, [[88,54]])
        np.testing.assert_allclose(z, [2])
        for _ in range(6):
            surface.advance()
        self.assertIsNone(surface.intersect((.55,.6), self.z.shape, self.k, moved))

    def test_unsupported_depth_edge_cannot_form_a_surface(self):
        surface = SurfaceMap()
        self.z[:,80:] *= 2
        surface.add(self.z, self.conf, self.k, self.pose)
        self.assertIsNone(surface.intersect((.5,.6),self.z.shape,self.k,self.pose))

    def test_current_evidence_rejects_flat_and_obstructed_footprints(self):
        self.assertIsNotNone(confirm_footprint(self.ramp,.5,.7,.65))
        self.assertIsNone(confirm_footprint(self.ramp,.5,.7,.1))
        self.assertIsNone(confirm_footprint(self.z,.5,.7,.65))
        self.ramp[63,80] = 255
        self.assertIsNone(confirm_footprint(self.ramp,.5,.7,.65))

    def test_recover_between_keyframes_only_with_visible_evidence(self):
        world = World()
        for _ in range(4):
            world.update(self.gray, self.z, self.conf, self.pose, self.k)
        world.advance(self.gray)
        self.assertFalse(world.keyframe)
        self.assertEqual(world.rank([], True, (.5,.7,.65)), [])
        active = world.rank([], True, (.5,.7,.65), self.ramp)
        self.assertTrue(active[0]["continuation"])
        self.assertTrue(world.overview()["surface"])
        self.assertEqual(world.rank([], True, (.5,.7,.65), self.z), [])
        self.assertIsNone(world.anchor)
        world.advance(np.zeros_like(self.gray))
        self.assertFalse(world.surfaces.frames)



class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.model = Hybrid.__new__(Hybrid)
        self.model.world = World()
        self.model.started = monotonic()
        self.model.history_gray = []
        self.model.pending = Future()

    @patch("companion.spatial.Temporal.depth", return_value="depth")
    def test_first_depth_does_not_wait_for_geometry(self, depth):
        model = self.model
        model.pending = None
        model.geometry = Mock()
        model.geometry.input_size.return_value = (224, 126)
        frame = np.zeros((180, 320, 3), np.uint8)
        self.assertEqual(model.depth(frame), "depth")
        model.geometry.infer.assert_not_called()
        self.assertIsNone(model.world.gray)
        self.assertIsNot(model.queued[2], frame)
        model.pending = Future()
        self.assertEqual(model.depth(frame), "depth")
        self.assertEqual(model.history_gray[0].shape, (126, 224))
        self.assertIsNone(model.world.gray)

    def test_incomplete_refresh_does_not_block_depth(self):
        original = self.model.world
        self.model.accept_refresh()
        self.assertIs(self.model.world, original)
        self.assertFalse(self.model.pending.done())

    def test_delayed_result_cannot_revive_a_released_pin(self):
        scene = World()
        scene.anchor = np.ones((1,3))
        self.model.world.serial = 4
        self.model.pending.set_result(scene)
        self.model.accept_refresh()
        self.assertIsNone(self.model.world.anchor)
        self.assertEqual(self.model.world.serial, 4)
        self.assertIsNone(self.model.pending)

    def test_refresh_replays_intervening_frames_in_order(self):
        scene = Mock(spec=World())
        self.model.history_gray = [1,2,3]
        self.model.pending.set_result(scene)
        self.model.accept_refresh()
        self.assertEqual([call.args[0] for call in scene.advance.call_args_list], [1,2,3])
        self.assertEqual(self.model.history_gray, [])

    def test_expired_refresh_discards_intervening_frames(self):
        original = self.model.world
        self.model.started -= 1
        self.model.history_gray = [1]
        self.model.pending.set_result(World())
        self.model.accept_refresh()
        self.assertIs(self.model.world, original)
        self.assertEqual(self.model.history_gray, [])
        self.assertEqual(self.model.phase, 0)
