import unittest
import numpy as np

from companion.world import World, project, unproject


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
