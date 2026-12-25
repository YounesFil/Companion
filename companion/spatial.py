"""Experimental camera geometry backend with the existing SAM silhouette path."""
import cv2

from .room import normalize_inverse
from .stream_geometry import Geometry
from .temporal import Stream, Temporal
from .world import World, square_pixels


class Spatial(Temporal):
    transport = False

    def init_depth(self):
        self.geometry = Geometry()
        self.world = World()

    def reset(self):
        self.geometry.reset()
        self.world.reset()
        self.reset_target()

    def depth(self, rgb):
        z, confidence, pose, k = self.geometry.infer(rgb)
        gray = cv2.cvtColor(cv2.resize(rgb, z.shape[::-1]), cv2.COLOR_RGB2GRAY)
        h, w = rgb.shape[:2]
        self.world.update(gray, z, confidence, pose, square_pixels(k, gray.shape, w/h))
        inverse = cv2.resize(1/z, (160, round(160*h/w)), interpolation=cv2.INTER_AREA)
        return normalize_inverse(inverse)


class Hybrid(Spatial):
    """Refresh the 3D map at keyframes and validate every footprint with VDA."""
    transport = True

    def init_depth(self):
        super().init_depth()
        Temporal.init_depth(self)

    def reset(self):
        super().reset()
        Temporal.reset(self)
        self.phase = 0

    def depth(self, rgb):
        if not self.phase or len(self.world.uv)<12:
            super().depth(rgb)
            self.phase = 3
        else:
            size = self.world.gray.shape[::-1]
            self.world.advance(cv2.cvtColor(cv2.resize(rgb,size),cv2.COLOR_RGB2GRAY))
            self.phase -= 1
        return Temporal.depth(self,rgb)


class WorldStream(Stream):
    factory = Spatial

    def diagnostics(self):
        with self.lock:
            scene = self.model.world
            return dict(scene.overview(), hybrid=self.model.transport, keyframe=scene.keyframe)


class HybridStream(WorldStream):
    factory = Hybrid
