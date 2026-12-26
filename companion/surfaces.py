"""Bounded samples of visible surfaces in the camera tracker's world frame."""
from collections import deque

import numpy as np


class SurfaceMap:
    def __init__(self):
        self.frames = deque(maxlen=3)
        self.steps = 0

    def clear(self):
        self.frames.clear()
        self.steps = 0

    def add(self, depth, confidence, k, pose):
        h, w = depth.shape
        # Dense enough to span both sides of a sole even at preview resolution.
        step = max(1, min(3, h//48))
        v, u = np.mgrid[1:h:step, 1:w:step]
        valid = confidence[v, u] >= np.percentile(confidence, 15)
        u, v = u[valid], v[valid]
        rays = np.c_[u, v, np.ones(len(v))] @ np.linalg.inv(k).T
        xyz = (rays * depth[v, u, None] - pose[:, 3]) @ pose[:, :3]
        self.frames.append(xyz)
        self.steps = 0

    def advance(self):
        self.steps += 1
        if self.steps > 6:
            self.clear()

    def intersect(self, point, shape, k, pose):
        """Intersect the camera ray with a locally planar, observed neighborhood."""
        h, w = shape
        center = np.array(point)*[w,h]
        fits = []
        for i, xyz in enumerate(reversed(self.frames)):
            if i and not fits:
                return None
            camera = xyz @ pose[:, :3].T + pose[:, 3]
            pixels = camera @ k.T
            z = pixels[:,2]
            offset = (pixels[:,:2]/np.maximum(z[:,None],1e-6)-center)/[w,h]
            nearby = (z>0) & (np.abs(offset[:,0])<.048) & (np.abs(offset[:,1])<.046)
            if nearby.sum()<12:
                continue
            local = offset[nearby]
            if (local.min(axis=0)>-.015).any() or (local.max(axis=0)<.015).any():
                continue
            # Inverse axial depth is affine on a plane in a perspective image.
            a = np.c_[local,np.ones(len(local))]
            inverse = 1/z[nearby]
            fit, _, rank, _ = np.linalg.lstsq(a,inverse,rcond=None)
            if rank<3 or fit[2]<=0:
                continue
            residual = np.abs(a@fit-inverse)/fit[2]
            if np.quantile(residual,.9)>.035:
                continue
            if fits and abs(fit[2]/fits[0]-1)>.05:
                continue
            fits.append(fit[2])
        if not fits:
            return None
        ray = np.linalg.solve(k, np.r_[center,1.])
        return ((ray/np.median(fits)-pose[:,3])@pose[:,:3])[None]


def confirm_footprint(measured, x, y, prior_depth):
    """Require a current, receding depth patch at a previously occupied point."""
    if measured is None:
        return None
    h,w = measured.shape
    u,v = int(x*w),int(y*h)
    rx,ry = round(.045*w),round(.045*h)
    if min(rx,ry)<2 or not (rx<=u<w-rx and ry<=v<h-ry):
        return None
    tile = measured[v-ry:v+ry+1,u-rx:u+rx+1].astype(float)
    dx,dy = np.arange(-rx,rx+1),np.arange(-ry,ry+1)
    a = tile.mean(axis=0)@dx/(dx@dx)
    b = tile.mean(axis=1)@dy/(dy@dy)
    center = tile.mean()
    if b*h<115 or abs(a)>.38*b or abs(center/255-prior_depth)>.055:
        return None
    error = tile-(center+a*dx+b*dy[:,None])
    if np.max(np.abs(error))>8 or np.mean(error**2)>8:
        return None
    return dict(x=float(x), y=float(y), slope=float(-a/b), depth=float(center/255),
                width=.14, height=.09, confidence=.65, continuation=True)
