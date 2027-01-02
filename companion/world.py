"""Bounded, camera-relative 3D landmarks. Distances have arbitrary scene scale."""
from time import monotonic

import cv2
import numpy as np

from .affordances import SurfaceField
from .revisit import SiteFrame, View
from .surfaces import SurfaceMap, confirm_footprint


def unproject(uv, depth, k, pose):
    u, v = np.rint(uv).astype(int).T
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(k).T
    return (rays * depth[v, u, None] - pose[:, 3]) @ pose[:, :3]


def project(xyz, k, pose):
    camera = xyz @ pose[:, :3].T + pose[:, 3]
    pixel = camera @ k.T
    return pixel[:, :2] / np.maximum(pixel[:, 2:], 1e-6), camera[:, 2]


def follow(prev, gray, points):
    pixels, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, points, None)
    back, good, _ = cv2.calcOpticalFlowPyrLK(gray, prev, pixels, None)
    valid = (ok & good).ravel().astype(bool) & (np.linalg.norm(back-points, axis=1)<1)
    h, w = gray.shape
    return pixels, valid & ((pixels>=1) & (pixels<[w-1,h-1])).all(axis=1)


def track_camera(prev, gray, points):
    """Seed optical flow with a global shift only when it recovers more tracks."""
    pixels, valid = follow(prev, gray, points)
    if valid.sum() >= max(32, .65*len(points)):
        return pixels, valid
    shift, response = cv2.phaseCorrelate(prev.astype(np.float32), gray.astype(np.float32))
    if response < .12 or not np.isfinite(shift).all() or np.linalg.norm(shift)<4:
        return pixels, valid
    guess = np.ascontiguousarray(points + np.float32(shift))
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(
        prev, gray, points, guess, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, maxLevel=1)
    back, good, _ = cv2.calcOpticalFlowPyrLK(
        gray, prev, forward, points.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, maxLevel=1)
    h, w = gray.shape
    keep = ((ok & good).ravel().astype(bool) & (np.linalg.norm(back-points, axis=1)<1)
            & ((forward>=1) & (forward<[w-1,h-1])).all(axis=1))
    return (forward, keep) if keep.sum()>valid.sum() else (pixels, valid)


def square_pixels(k, shape, aspect):
    """Constrain focal lengths in source pixels, accounting for the network resize."""
    h, w = shape
    if (not np.isfinite(aspect) or aspect <= 0 or not np.isfinite(k).all()
            or min(k[0,0], k[1,1]) <= 0):
        raise ValueError("Invalid camera intrinsics")
    ratio = w/(h*aspect)
    adjusted = k.astype(float, copy=True)
    focal = np.sqrt(float(k[0,0])*float(k[1,1]))
    adjusted[0,0], adjusted[1,1] = focal*np.sqrt(ratio), focal/np.sqrt(ratio)
    return adjusted


class World:
    """Keep static landmarks only while imagery and depth agree on their location."""

    def __init__(self, revisit=False, geometric=False):
        self.geometric = geometric
        self.field = SurfaceField() if geometric else None
        self.revisit = revisit
        self.reset()

    def reset(self):
        self.gray = self.pose = self.k = self.anchor = self.depth = None
        self.xyz = np.empty((0, 3))
        self.uv = np.empty((0, 2), np.float32)
        self.age = np.empty(0, np.int32)
        self.mode = "initial"
        self.keyframe = True
        self.serial = 0
        self.next_site = 0
        self.references = {}
        self.revision = 0
        self.observation = None
        self.matches = {}
        self.surfaces = SurfaceMap()
        self.suspended = None
        if self.geometric:
            self.field.sites.clear()
        self.surface = False
        self.center = self.span = self.cloud = None
        self.residual = None
        self.trusted = False
        self.validation = None

    def localize(self, pixels, valid, k, estimate):
        # Interleave fitting, selection and acceptance samples across the image.
        self.trusted = False
        self.validation = None
        indices = np.flatnonzero(valid)
        if len(indices)<24:
            return "network", estimate
        indices = indices[np.argsort(pixels[indices,0])]
        audit, check = indices[::6], indices[3::6]
        fit = indices[np.arange(len(indices))%3 != 0]
        proposals = [("steady", self.pose), ("network", estimate)]
        h, w = self.gray.shape
        if np.all(np.ptp(pixels[fit], axis=0)>[w*.4,h*.35]):
            ok, r, t, inliers = cv2.solvePnPRansac(
                self.xyz[fit], pixels[fit], k, None, iterationsCount=60,
                reprojectionError=1.8, flags=cv2.SOLVEPNP_EPNP)
            if ok and len(inliers) >= max(12, len(fit)*.55):
                used = fit[inliers.ravel()]
                r, t = cv2.solvePnPRefineLM(self.xyz[used], pixels[used], k, None, r, t)
                proposals.append(("aligned", np.c_[cv2.Rodrigues(r)[0], t]))

        def score(pair):
            uv, _ = project(self.xyz[check], k, pair[1])
            return np.median(np.linalg.norm(uv-pixels[check], axis=1))
        mode, pose = min(proposals, key=score)
        uv, z = project(self.xyz[audit], k, pose)
        errors = np.linalg.norm(uv-pixels[audit], axis=1)
        if not np.isfinite(errors).all():
            return "network", estimate
        self.validation = float(np.median(errors))
        consistent = (errors<1.8) & (z>0)
        if consistent.sum() >= max(4, len(audit)*.7):
            extent = np.ptp(pixels[audit[consistent]], axis=0)
            self.trusted = bool(np.all(extent > [w*.38,h*.22]))
        return mode, pose

    def update(self, gray, depth, confidence, pose, k):
        h, w = gray.shape
        if depth.shape != gray.shape or not all(np.isfinite(a).all() for a in (depth,pose,k,confidence)):
            raise ValueError("Invalid camera observation")
        if depth.min()<=0 or min(k[0,0], k[1,1])<=0:
            raise ValueError("Invalid projected scale")
        if self.gray is not None and self.gray.shape != gray.shape:
            self.reset()
        self.keyframe = True
        self.residual = None
        self.trusted = False
        self.validation = None
        if len(self.uv):
            pixels, valid = track_camera(self.gray, gray, self.uv)
            self.mode, pose = self.localize(pixels,valid,k,pose)
            predicted, z = project(self.xyz,k,pose)
            error = np.linalg.norm(predicted-pixels,axis=1)
            if valid.any():
                self.residual = float(np.median(error[valid]))
            keep = valid & (error<2.2) & (z>0) & (self.age<120)
            u,v = np.rint(pixels[keep]).astype(int).T
            keep[keep] = np.abs(depth[v,u]-z[keep]) < .085*z[keep]
            self.xyz, self.uv = self.xyz[keep], pixels[keep]
            self.age = self.age[keep]+1
            if len(self.uv)<12 or not self.trusted:
                self.anchor = None
        self.gray, self.pose, self.k = gray, pose, k
        self.depth = depth
        # A delayed keyframe is advanced to the latest image before rank().
        # Check the pin against its depth while both share a timestamp.
        if self.anchor is not None and self.project_anchor() is None:
            self.anchor = None
        if not self.trusted:
            self.surfaces.clear()
            if self.geometric:
                self.suspended = None
                self.field.sites.clear()
        elif self.suspended is not None:
            self.restore_sites(gray)
        self.surfaces.add(depth, confidence, k, pose)
        if self.geometric:
            self.field.update(depth, confidence, k, pose, gray)
        if self.revisit:
            self.observe_sites()
        self.snapshot()
        if len(self.uv)<100:
            mask = (confidence >= np.percentile(confidence, 25)).astype(np.uint8)
            for u,v in self.uv.astype(int):
                cv2.circle(mask,(int(u),int(v)),7,0,-1)
            fresh = cv2.goodFeaturesToTrack(gray,150-len(self.uv),.015,7,mask=mask)
            if fresh is not None:
                points = fresh[:,0]
                self.xyz = np.vstack((self.xyz,unproject(points,depth,k,pose)))
                self.uv = np.vstack((self.uv,points))
                self.age = np.r_[self.age,np.ones(len(points),np.int32)]

    def overview(self):
        if self.gray is None:
            return {}
        h, w = self.gray.shape
        stable = self.age >= 5
        pixels = self.uv[stable][:48] / [w,h]
        return dict(mode=self.mode, surface=self.surface and self.anchor is not None, tracks=int(np.sum(stable)), trusted=self.trusted,
                    validation=self.validation, pose=self.pose.round(6).tolist(),
                    focal=[float(self.k[0,0]/w), float(self.k[1,1]/h)],
                    anchor=self.anchor is not None, points=pixels.round(4).tolist(),
                    landmarks=self.xyz[stable].round(4).tolist(),
                    pin=self.anchor[0].round(4).tolist() if self.anchor is not None else None,
                    cloud=self.cloud, center=self.center, span=self.span)

    def snapshot(self):
        # Small display-only sample of the latest keyframe in the same
        # coordinates as the landmarks. Never feed this grid back into control.
        h,w = self.depth.shape
        grid = np.mgrid[1:h-1:15j,1:w-1:27j].reshape(2,-1).T[:, ::-1]
        points = unproject(grid,self.depth,self.k,self.pose)
        self.cloud = points.round(4).tolist()
        if self.center is None:
            self.center = np.median(points, axis=0).round(5).tolist()
            bounds = np.percentile(points,[4,96],axis=0)
            self.span = max(.001,float((bounds[1]-bounds[0]).max()))

    def restore_sites(self, gray):
        """Recheck the last trusted image against a newly localized view."""
        source, pixels, sites = self.suspended
        self.suspended = None
        observed, valid = follow(source, gray, pixels)
        predicted, z = project(np.stack([s.point for s in sites]), self.k, self.pose)
        valid &= (z > 0) & (np.linalg.norm(observed-predicted, axis=1) < 2.2)
        self.field.sites = [s for s, ok in zip(sites, valid) if ok]

    def advance(self, gray):
        """Track existing 3D landmarks between neural keyframes without adding depth."""
        if self.gray is None or self.gray.shape != gray.shape:
            raise ValueError("Missing geometry keyframe")
        previous_pose = self.pose
        self.keyframe = False
        self.trusted = False
        self.validation = None
        if len(self.uv):
            pixels, valid = track_camera(self.gray, gray, self.uv)
            self.mode, self.pose = self.localize(pixels, valid, self.k, self.pose)
            uv,z = project(self.xyz, self.k, self.pose)
            keep = valid & (np.linalg.norm(uv-pixels,axis=1)<2.2) & (z>0) & (self.age<120)
            self.xyz, self.uv = self.xyz[keep], pixels[keep]
            self.age = self.age[keep]+1
        if len(self.uv)<12 or not self.trusted:
            self.anchor = None
        if self.geometric:
            # Count missing observations against the same lifetime as good
            # ones. A suspended site cannot be selected or refresh a lease.
            self.surfaces.advance()
            if not self.surfaces.frames:
                self.suspended = None
                self.field.sites.clear()
            elif not self.trusted and self.field.sites:
                sites = self.field.sites
                pixels, _ = project(np.stack([s.point for s in sites]), self.k, previous_pose)
                self.suspended = self.gray, np.float32(pixels), sites
                self.field.sites = []
            elif self.trusted and self.suspended is not None:
                self.restore_sites(gray)
        elif self.trusted:
            self.surfaces.advance()
        else:
            self.surfaces.clear()
        self.gray = gray
        if not self.trusted:
            self.observation = None
            self.matches.clear()

    def project_anchor(self):
        h, w = self.gray.shape
        pos, z = project(self.anchor, self.k, self.pose)
        u, v = np.rint(pos[0]).astype(int)
        if not (0 <= u < w and 0 <= v < h and z[0] > 0):
            return None
        if self.keyframe and abs(self.depth[v,u]-z[0]) >= .06*z[0]:
            return None
        return pos[0]/[w,h]

    def observe_sites(self):
        """Run descriptor extraction and all pose hypotheses on the keyframe worker."""
        self.matches.clear()
        self.observation = None
        if not self.trusted:
            return
        cloud = self.surfaces.frames[-1] @ self.pose[:, :3].T + self.pose[:, 3]
        view = View.observe(self.gray, self.k, cloud)
        if view is None:
            return
        self.observation = view, self.pose.copy()
        for serial, (_, frame) in self.references.items():
            result = frame.retrieve(view)
            if result is None:
                continue
            pixel, expected_z = result
            point = np.linalg.solve(self.k, np.r_[pixel, 1]) * expected_z
            xyz = (point - self.pose[:, 3]) @ self.pose[:, :3]
            self.matches[serial] = xyz, pixel

    def remember(self):
        if self.observation is None:
            return
        view, pose = self.observation
        center, z = project(self.anchor, view.k, pose)
        if z[0] <= 0 or np.any(center < 8) or np.any(center >= np.array(view.gray.shape[::-1]) - 8):
            return
        point = pose[:, :3] @ self.anchor[0] + pose[:, 3]
        self.references[self.serial] = (monotonic(), SiteFrame(view, center[0], point))
        while len(self.references) > 3:
            del self.references[next(iter(self.references))]

    def recover(self, patches, occupied):
        if self.observation is None:
            return None
        view, _ = self.observation
        scale = np.array(self.gray.shape[::-1])
        for serial, (xyz, source) in reversed(self.matches.items()):
            if serial not in self.references:
                continue
            pixel, z = project(xyz[None], self.k, self.pose)
            if z[0] <= 0 or np.any(pixel < 8) or np.any(pixel >= scale - 8):
                continue
            if not self.keyframe:
                # The worker's match is older than the visible frame. A newly
                # crossing object must be able to invalidate it immediately.
                reference = cv2.getRectSubPix(view.gray, (15, 15), tuple(source))
                current = cv2.getRectSubPix(self.gray, (15, 15), tuple(pixel[0]))
                if reference.std() < 3 or cv2.matchTemplate(current, reference, cv2.TM_CCOEFF_NORMED)[0, 0] < .78:
                    continue
            x, y = pixel[0] / scale
            for patch in patches:
                if abs(x-patch["x"]) >= patch["width"]*.24 or abs(y-patch["y"]) >= patch["height"]*.26:
                    continue
                if occupied is not None and (abs(x-occupied[0]) > .04 or abs(y-occupied[1]) > .04):
                    continue
                # Rebuild in the current map only after an independent plane fit.
                anchor = self.surfaces.intersect((x, y), self.gray.shape, self.k, self.pose)
                if anchor is None:
                    continue
                observed_z = self.pose[2, :3] @ anchor[0] + self.pose[2, 3]
                if abs(observed_z / z[0] - 1) < .06:
                    self.revision += 1
                    self.matches.pop(serial)
                    self.anchor, self.serial, self.surface = anchor, serial, True
                    return dict(patch, x=float(x), y=float(y), site=serial, recovered=True), patch
        return None

    def rank(self, patches, transport=False, occupied=None, measured=None):
        # Reproject the original site. A fresh measured footprint must still
        # contain it. Never create a landing surface from stored geometry.
        h,w = self.gray.shape
        scale = np.array([w,h])
        now = monotonic()
        self.references = {key: pair for key, pair in self.references.items() if now - pair[0] < 6}
        if not self.trusted:
            self.anchor = None
            return patches
        # The browser can choose a different patch after masking hands or
        # people. Only retain a pin that still belongs to that footprint.
        preferred = None
        if transport and occupied is not None:
            x0, y0, d0 = occupied
            preferred = min((p for p in patches if abs(p["depth"]-d0)<.08
                             and abs(p["x"]-x0)<p["width"]*.24
                             and abs(p["y"]-y0)<p["height"]*.26),
                            key=lambda p: (p["x"]-x0)**2+(p["y"]-y0)**2, default=None)
        if self.anchor is not None:
            position = self.project_anchor()
            if position is not None:
                x,y = position
                if preferred is None and transport and occupied is not None and abs(x-x0)<.06 and abs(y-y0)<.06:
                    local = confirm_footprint(measured, x, y, d0)
                    if local is not None:
                        return [dict(local,site=self.serial), *patches]
                for p in patches:
                    if abs(x-p["x"])<p["width"]*.24 and abs(y-p["y"])<p["height"]*.26:
                        if preferred is not None and (abs(x-x0)>.04 or abs(y-y0)>.04):
                            break
                        site = p
                        if transport:
                            site = dict(p,x=float(x),y=float(y),site=self.serial)
                        return [site]+[q for q in patches if q is not p]
        self.anchor = None
        self.surface = False
        if transport and occupied is not None and preferred is None:
            preferred = confirm_footprint(measured, x0, y0, d0)
        if (patches or preferred is not None) and np.count_nonzero(self.age>=3)>=12:
            if transport and occupied is not None and preferred is None:
                return patches
            if transport and self.matches and patches and (occupied is None or any(preferred is p for p in patches)):
                match = self.recover([preferred] if preferred is not None else patches, occupied)
                if match is not None:
                    site, original = match
                    return [site] + [p for p in patches if p is not original]
            p = preferred or patches[0]
            x, y = (x0, y0) if preferred is not None else (p["x"], p["y"])
            uv = np.array([[x,y]])*scale
            if np.any(uv<0) or np.any(np.rint(uv)>=scale):
                return patches
            self.anchor = self.surfaces.intersect((x,y), self.gray.shape, self.k, self.pose)
            if self.anchor is None:
                return patches
            self.surface = True
            self.revision += 1
            self.next_site += 1
            self.serial = self.next_site
            if transport:
                self.remember()
                return [dict(p,x=x,y=y,site=self.serial)]+[q for q in patches if q is not p]
        return patches
