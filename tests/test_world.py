import unittest
import numpy as np

from companion.world import World, project, square_pixels, track_camera, unproject


class WorldTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[90.,0,60],[0,90,40],[0,0,1]])
        self.pose = np.eye(3,4)
        self.depth = np.full((80,120),2.,np.float32)
        self.gray = np.random.default_rng(19).integers(256,size=(80,120),dtype=np.uint8)
        self.world = World()

    def update(self, depth=None, pose=None):
        self.world.update(self.gray, self.depth if depth is None else depth,
                          np.ones_like(self.depth), self.pose if pose is None else pose, self.k)

    def test_reproject_world_points_after_camera_translation(self):
        uv = np.array([[80.,40.],[10.,50.]])
        xyz = unproject(uv,self.depth,self.k,self.pose)
        self.pose[0,3] = .2
        moved,z = project(xyz,self.k,self.pose)
        np.testing.assert_allclose(moved,uv+[9,0])
        np.testing.assert_allclose(z,2.)

    def test_stationary_scene_rejects_camera_pose_noise_and_retires_changed_depth(self):
        self.update()
        drift = self.pose.copy()
        drift[0,3] = .3
        for _ in range(5):
            self.update(pose=drift)
        self.assertGreater(np.sum(self.world.age>=5),20)
        self.assertLess(self.world.residual,.1)
        self.assertLessEqual(len(self.world.xyz),150)
        self.update(depth=self.depth*.5)
        self.assertTrue(np.all(self.world.age<=1))

    def test_anchor_requires_a_fresh_visible_footprint(self):
        for _ in range(4):
            self.update()
        a = dict(x=.25,y=.65,width=.2,height=.14)
        b = dict(a,x=.8)
        self.world.rank([a,b])
        self.assertIsNotNone(self.world.anchor)
        self.assertAlmostEqual(self.world.rank([b,a])[0]["x"],a["x"])
        self.assertEqual(self.world.rank([]),[])
        self.assertIsNone(self.world.anchor)
        self.world.reset()
        self.assertIsNone(self.world.gray)
        self.assertIsNone(self.world.depth)
        self.assertEqual(len(self.world.xyz),0)

    def test_invalid_geometry_never_enters_memory(self):
        for bad in (0.,-1.,np.nan,np.inf):
            with self.assertRaises(ValueError):
                self.update(depth=self.depth*bad)
        self.assertIsNone(self.world.gray)

    def test_square_pixel_prior_accounts_for_resize_without_changing_input(self):
        measured = self.k.copy()
        measured[1,1] = 180
        adjusted = square_pixels(measured, (80,120), 16/9)
        self.assertAlmostEqual(adjusted[0,0]/120*16/9, adjusted[1,1]/80)
        self.assertAlmostEqual(adjusted[0,0]*adjusted[1,1], 90*180)
        self.assertEqual(measured[1,1], 180)
        for bad in (0., -1., np.nan):
            with self.assertRaises(ValueError):
                square_pixels(measured, (80,120), bad)

    def test_reject_inconsistent_points_excluded_from_pose_selection(self):
        self.update()
        points = self.world.uv.copy()
        valid = np.ones(len(points), bool)
        self.world.localize(points, valid, self.k, self.pose)
        self.assertTrue(self.world.trusted)
        audit = np.argsort(points[:,0])[::6]
        points[audit,1] += 6
        self.world.localize(points, valid, self.k, self.pose)
        self.assertFalse(self.world.trusted)
        self.assertGreater(self.world.validation, 5)

    def test_lost_pose_cannot_move_or_recreate_a_pin(self):
        for _ in range(4):
            self.update()
        patches = [dict(x=.25,y=.65,width=.2,height=.14)]
        self.assertIn("site", self.world.rank(patches, transport=True)[0])
        self.world.advance(np.zeros_like(self.gray))
        self.assertFalse(self.world.trusted)
        self.assertIsNone(self.world.anchor)
        self.assertNotIn("site", self.world.rank(patches, transport=True)[0])
        self.world.reset()
        self.assertEqual(self.world.overview(), {})

    def test_track_large_camera_translation(self):
        image = np.random.default_rng(19).integers(256, size=(168,294), dtype=np.uint8)
        points = np.mgrid[40:230:12,30:130:12].reshape(2,-1).T.astype(np.float32)
        moved = np.roll(image, (8,36), axis=(0,1))
        pixels, valid = track_camera(image, moved, points)
        self.assertGreater(valid.mean(), .75)
        np.testing.assert_allclose(np.median((pixels-points)[valid],axis=0), [36,8], atol=.2)


    def test_occupied_point_overrides_unrelated_high_ranked_patch(self):
        for _ in range(4):
            self.update()
        first = dict(x=.21, y=.68, width=.20, height=.14, depth=.7)
        second = dict(first, x=.72)
        patches = [first, second]
        initial = self.world.rank(patches, transport=True)[0]
        occupied = (.73, .68, .7)
        result = self.world.rank(patches, transport=True, occupied=occupied)
        self.assertNotEqual(initial["site"], result[0]["site"])
        self.assertAlmostEqual(result[0]["x"], .73)
        self.assertEqual(result[1], first)
        self.assertNotIn("site", second)
        self.assertEqual(self.world.rank([], transport=True, occupied=occupied), [])
        self.assertIsNone(self.world.anchor)

    def test_no_pin_for_unobserved_occupied_point(self):
        for _ in range(4):
            self.update()
        patches = [dict(x=.3,y=.68,width=.20,height=.14,depth=.7)]
        for occupied in ((.71,.68,.7), (.3,.68,.1)):
            result = self.world.rank(patches, transport=True, occupied=occupied)
            self.assertNotIn("site", result[0])
            self.assertIsNone(self.world.anchor)
