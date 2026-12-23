"""Bounded, camera-relative 3D landmarks. Distances have arbitrary scene scale."""
import cv2
import numpy as np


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


class World:
    """Keep static landmarks only while imagery and depth agree on their location."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.gray = self.pose = self.k = self.anchor = self.depth = None
        self.xyz = np.empty((0, 3))
        self.uv = np.empty((0, 2), np.float32)
        self.age = np.empty(0, np.int32)
        self.mode = "initial"
        self.keyframe = True
        self.serial = 0
        self.center = self.span = self.cloud = None
        self.residual = None

    def localize(self, pixels, valid, k, estimate):
        # Choose among stationary, network, and matched-geometry hypotheses.
        # Every fourth landmark is excluded from fitting and scores the poses.
        indices = np.flatnonzero(valid)
        if len(indices)<20:
            return "network", estimate
        fit = np.delete(indices, np.arange(0,len(indices),4))
        check = indices[::4]
        proposals = [("steady", self.pose), ("network", estimate)]
        h, w = self.gray.shape
        if np.all(np.ptp(pixels[fit], axis=0)>[w*.4,h*.35]):
            ok, r, t, inliers = cv2.solvePnPRansac(
                self.xyz[fit], pixels[fit], k, None, iterationsCount=60,
                reprojectionError=1.8, flags=cv2.SOLVEPNP_EPNP)
            if ok and len(inliers) >= max(12, len(fit)*.55):
                proposals.append(("aligned", np.c_[cv2.Rodrigues(r)[0], t]))

        def score(pair):
            uv, _ = project(self.xyz[check], k, pair[1])
            return np.median(np.linalg.norm(uv-pixels[check], axis=1))
        return min(proposals, key=score)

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
        if len(self.uv):
            pixels, valid = follow(self.gray, gray, self.uv)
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
            if len(self.uv)<12:
                self.anchor = None
        self.gray, self.pose, self.k = gray, pose, k
        self.depth = depth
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
        return dict(mode=self.mode, tracks=int(np.sum(stable)),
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

    def advance(self, gray):
        """Track existing 3D landmarks between neural keyframes without adding depth."""
        if self.gray is None or self.gray.shape != gray.shape:
            raise ValueError("Missing geometry keyframe")
        self.keyframe = False
        if len(self.uv):
            pixels, valid = follow(self.gray, gray, self.uv)
            self.mode, self.pose = self.localize(pixels, valid, self.k, self.pose)
            uv,z = project(self.xyz, self.k, self.pose)
            keep = valid & (np.linalg.norm(uv-pixels,axis=1)<2.2) & (z>0) & (self.age<120)
            self.xyz, self.uv = self.xyz[keep], pixels[keep]
            self.age = self.age[keep]+1
        if len(self.uv)<12:
            self.anchor = None
        self.gray = gray

    def rank(self, patches, transport=False):
        # Reproject the original site. A fresh measured footprint must still
        # contain it. Never create a landing surface from stored geometry.
        h,w = self.gray.shape
        scale = np.array([w,h])
        if self.anchor is not None:
            pos,z = project(self.anchor,self.k,self.pose)
            u,v = np.rint(pos[0]).astype(int)
            if 0<=u<w and 0<=v<h and z[0]>0 and (not self.keyframe or abs(self.depth[v,u]-z[0])<.06*z[0]):
                x,y = pos[0]/scale
                for p in patches:
                    if abs(x-p["x"])<p["width"]*.24 and abs(y-p["y"])<p["height"]*.26:
                        site = p
                        if transport:
                            site = dict(p,x=float(x),y=float(y),site=self.serial)
                        return [site]+[q for q in patches if q is not p]
        self.anchor = None
        if self.keyframe and patches and np.count_nonzero(self.age>=3)>=12:
            p = patches[0]
            self.serial += 1
            self.anchor = unproject(np.array([[p["x"],p["y"]]])*scale,self.depth,self.k,self.pose)
            if transport:
                return [dict(p,site=self.serial),*patches[1:]]
        return patches
