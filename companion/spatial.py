"""Experimental camera geometry backend with the existing SAM silhouette path."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from time import monotonic

import cv2

from .room import normalize_inverse
from .stream_geometry import Geometry
from .temporal import Stream, Temporal
from .world import World, square_pixels


class Spatial(Temporal):
    transport = False
    revisit = False
    geometric = False
    geometry_width = 294

    def init_depth(self):
        self.geometry = Geometry(width=self.geometry_width)
        self.world = World(revisit=self.revisit, geometric=self.geometric)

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
    geometry_width = 224

    def init_depth(self):
        super().init_depth()
        self.refresh = ThreadPoolExecutor(max_workers=1, thread_name_prefix="geometry")
        self.pending = None
        self.foreground = self.torch.cuda.Stream(priority=-1)
        self.compute = self.torch.cuda.Stream()
        self.compute.wait_stream(self.torch.cuda.current_stream())
        self.depth_size = 238
        Temporal.init_depth(self)

    def reset(self):
        # Cache writes must finish before a new view can reuse the model.
        if self.pending is not None:
            self.pending.exception()
            self.pending = None
        self.queued = None
        self.history_gray = []
        super().reset()
        Temporal.reset(self)
        self.phase = 0

    def dispatch(self):
        if self.queued is not None:
            self.started, scene, rgb = self.queued
            self.queued = None
            self.pending = self.refresh.submit(self.reconstruct, scene, rgb)

    def reconstruct(self, scene, rgb):
        with self.torch.cuda.stream(self.compute):
            z, confidence, pose, k = self.geometry.infer(rgb)
        gray = cv2.cvtColor(cv2.resize(rgb, z.shape[::-1]), cv2.COLOR_RGB2GRAY)
        h, w = rgb.shape[:2]
        scene.update(gray, z, confidence, pose, square_pixels(k, gray.shape, w/h))
        return scene

    def accept_refresh(self):
        if self.pending is None or not self.pending.done():
            return
        scene = self.pending.result()
        self.pending = None
        frames, self.history_gray = self.history_gray, []
        if len(frames)>4 or monotonic()-self.started>.65:
            self.phase = 0
            return
        # Replay the intervening observations before publishing the map.
        # A delayed result must never revive a pin released by the controller.
        for gray in frames:
            scene.advance(gray)
        if self.world.revision != scene.revision:
            scene.anchor = None
            scene.matches.clear()
        if self.world.anchor is None or self.world.serial != scene.serial:
            scene.anchor = None
        # Only the foreground thread can publish or retire a reference.
        scene.references = self.world.references
        scene.revision = self.world.revision
        scene.next_site = self.world.next_site
        scene.serial = self.world.serial
        self.world = scene

    def depth(self, rgb):
        self.accept_refresh()
        ready = self.world.gray is not None
        if self.pending is None and (not ready or self.phase <= 0 or len(self.world.uv) < 12):
            self.queued = monotonic(), deepcopy(self.world), rgb.copy()
            self.phase = 6
        # During bootstrap VDA is usable before the first camera pose exists.
        # Keep intervening frames in the geometry network's pixel coordinates.
        retain = self.pending is not None and len(self.history_gray) < 5
        if ready or retain:
            size = self.world.gray.shape[::-1] if ready else self.geometry.input_size(rgb)
            gray = cv2.cvtColor(cv2.resize(rgb, size), cv2.COLOR_RGB2GRAY)
            if retain:
                self.history_gray.append(gray)
            if ready:
                self.world.advance(gray)
        self.phase -= 1
        return Temporal.depth(self, rgb)


class WorldStream(Stream):
    factory = Spatial

    def diagnostics(self):
        with self.lock:
            scene = self.model.world
            return dict(scene.overview(), hybrid=self.model.transport, keyframe=scene.keyframe,
                        sceneRange=self.model.metric, geometric=self.model.geometric,
                        observed=scene.trusted and bool(scene.surfaces.frames))


class HybridStream(WorldStream):
    factory = Hybrid

    def _infer(self, rgb, view, prompt, occupied):
        # Finish the visible frame before dispatching speculative geometry.
        # Give subsequent depth and mask kernels priority over queued geometry.
        model = self.model
        model.foreground.wait_stream(model.torch.cuda.current_stream())
        with model.torch.cuda.stream(model.foreground):
            result = super()._infer(rgb, view, prompt, occupied)
        with self.lock:
            model.dispatch()
        return result

    def close(self):
        super().close()
        self.model.refresh.shutdown(wait=True)


class SceneHybrid(Hybrid):
    metric = True


class SceneStream(HybridStream):
    factory = SceneHybrid


class RevisitHybrid(Hybrid):
    revisit = True


class RevisitStream(HybridStream):
    factory = RevisitHybrid


class SurfaceHybrid(Hybrid):
    geometric = True


class SurfaceStream(HybridStream):
    factory = SurfaceHybrid
