import unittest
from unittest.mock import patch

import numpy as np

from companion.affordances import SurfaceField, planes
from companion.world import World
from tests.score_contacts import opportunities, score, support


class PlaneTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[150., 0., 80.], [0., 150., 60.], [0., 0., 1.]])
        self.pose = np.eye(3, 4)
        y, x = np.indices((120, 160))
        # A tilted camera sees a receding tabletop and a distant wall.
        self.table = np.where(y >= 55, 150 / (y + 10), 4.)
        self.confidence = np.ones_like(self.table)
        self.measurement = np.uint8(y + 50)

    def test_wall_and_sideways_gradient_supply_no_sites(self):
        for z in (np.ones_like(self.table), self.table.T):
            self.assertFalse(planes(z, np.ones_like(z), self.k))

    def test_relative_scale_preserves_positions_and_surface_normals(self):
        first = planes(self.table, self.confidence, self.k)
        second = planes(self.table*2, self.confidence, self.k)
        self.assertTrue(first)
        self.assertEqual(len(first), len(second))
        for (a, n, _), (b, m, _) in zip(first, second):
            np.testing.assert_allclose(2*a, b)
            np.testing.assert_allclose(n, m)
            self.assertGreater(n[1], .8)

    def test_current_obstruction_and_missing_measurement_block_contact(self):
        field = SurfaceField()
        field.update(self.table, self.confidence, self.k, self.pose)
        visible = field.visible(self.k, self.pose, self.table.shape, self.measurement)
        self.assertTrue(visible)
        item = visible[0]
        u, v = int(item["x"]*160), int(item["y"]*120)
        self.measurement[v-10:v-4, u-6:u+7] = 255
        after = field.visible(self.k, self.pose, self.table.shape, self.measurement)
        self.assertNotIn(item["site"], [p["site"] for p in after])
        self.assertFalse(field.visible(self.k, self.pose, self.table.shape, None))

    def test_persistent_locations_and_removed_surface(self):
        field = SurfaceField()
        field.update(self.table, self.confidence, self.k, self.pose)
        keys = {p.identifier for p in field.sites}
        self.assertGreater(len(keys), 1)
        self.assertFalse(any(p.confirmed for p in field.sites))
        for _ in range(3):
            observations = field.visible(self.k, self.pose, self.table.shape, self.measurement)
            self.assertTrue(observations)
            self.assertFalse(any(p["confirmed"] for p in observations))
        field.update(self.table, self.confidence, self.k, self.pose)
        self.assertEqual(keys, {p.identifier for p in field.sites})
        self.assertTrue(all(p.confirmed for p in field.sites))
        field.update(np.ones_like(self.table), self.confidence, self.k, self.pose)
        self.assertFalse(field.sites)

    def test_two_levels_survive_lateral_camera_motion_but_not_reset(self):
        world = World(geometric=True)
        field = world.field
        self.table[:, :80] *= .65
        field.update(self.table, self.confidence, self.k, self.pose)
        old = {p.identifier: p.point for p in field.sites}
        self.pose[0, 3] = .01
        field.update(self.table, self.confidence, self.k, self.pose)
        levels = []
        for site in field.sites:
            if site.identifier in old:
                np.testing.assert_allclose(site.point, old[site.identifier], atol=1e-8)
                levels.append(site.point @ site.normal)
        self.assertGreater(np.ptp(levels), .25)
        world.reset()
        self.assertFalse(world.field.sites)
        world.field.update(self.table, self.confidence, self.k, self.pose)
        self.assertTrue(old.keys().isdisjoint(p.identifier for p in world.field.sites))

    def test_pose_loss_suspends_sites_until_flow_and_projection_agree(self):
        gray = np.random.default_rng(3).integers(256, size=self.table.shape, dtype=np.uint8)
        world = World(geometric=True)
        world.update(gray, self.table, self.confidence, self.pose, self.k)
        keys = [s.identifier for s in world.field.sites]
        self.assertTrue(keys)
        with patch.object(world, "localize", return_value=("network", self.pose)):
            world.advance(gray)
        self.assertFalse(world.field.sites)
        self.assertIsNotNone(world.suspended)
        world.advance(gray)
        self.assertTrue(world.trusted)
        self.assertEqual(keys, [s.identifier for s in world.field.sites])
        with patch.object(world, "localize", return_value=("network", self.pose)):
            world.advance(gray)
        world.pose = self.pose.copy()
        world.pose[0, 3] = 1
        world.restore_sites(gray)
        self.assertFalse(world.field.sites)
        self.assertIsNone(world.suspended)

    def test_suspension_expires_on_missing_observations(self):
        world = World(geometric=True)
        world.update(self.measurement, self.table, self.confidence, self.pose, self.k)
        for _ in range(7):
            world.advance(self.measurement)
        self.assertIsNone(world.suspended)
        self.assertFalse(world.field.sites)


class ContactTests(unittest.TestCase):
    def test_independent_support_and_disjoint_locations(self):
        z = np.full((240, 320), 10000, np.uint16)
        camera = np.array([0., 0., 0., 0., 0., 0., 1.])
        self.assertIsInstance(support(z, camera, .5, .5), np.ndarray)
        self.assertEqual(opportunities([z], [camera], 1), dict(sampled=1, horizontal=1))
        self.assertEqual(opportunities([z], [camera*np.nan], 1), dict(sampled=0, horizontal=0))
        self.assertIsNone(support(0*z, camera, .5, .5))
        tilted = np.array([0., 0., 0., .5**.5, 0., 0., .5**.5])
        self.assertIs(support(z, tilted, .5, .5), False)

        def row(i, x, stamp):
            return [0, round(i*1000/30)] + [0]*6 + [x, 5000, 0, None, "desk", "desk", 1, 1, 1, 1, stamp]

        rows = [row(i, 3000, 123) for i in range(20)] + [row(i, 7000, 999) for i in range(22, 42)]
        result = score(rows, [z]*42, [camera]*42)
        self.assertEqual(result["holds"], 2)
        self.assertEqual(result["locations"], 2)
        self.assertEqual(score(rows, [z]*42, [tilted]*42)["holds"], 0)
        self.assertEqual(score(rows[:10], [z]*42, [camera]*42)["holds"], 0)
        released = rows[:20] + [row(20, 3000, 123)]
        released = [r+[None] for r in released]
        released[-1][12] = None
        released[-1][19] = "planeLoss"
        result = score(released, [z]*21, [camera]*21)
        self.assertEqual(result["events"][0]["release"], "planeLoss")
        self.assertEqual(result["sustained_runs"], 1)
        # A target can lie on a different surface from the flying body.
        selected = [r+[[0, 0]] for r in released]
        result = score(selected, [z]*21, [camera]*21)
        self.assertEqual(result["unknown_targets"], 21)
        self.assertEqual(result["supported_targets"], 0)
        self.assertTrue(result["events"][0]["onset_supported"])
        self.assertEqual(result["events"][0]["release"], "planeLoss")
        selected[0][11] = "company"
        selected[1][20] = selected[1][8:10]
        result = score(selected, [z]*21, [camera]*21)
        self.assertEqual(result["concurrent_targets"], 1)
        self.assertEqual(result["near_without_pursuit"], 1)
