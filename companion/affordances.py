"""Visible rigid support hypotheses in a camera-relative reconstruction."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Site:
    identifier: int
    point: np.ndarray
    normal: np.ndarray
    quality: float
    confirmed: bool


def planes(depth, confidence, k, gray=None, anchors=()):
    """Fit a grid of local planes and test room for the feet and body.

    Lengths are relative to optical depth. The footprint scales with the
    projected character, so rescaling an entire reconstruction has no effect.
    """
    h, w = depth.shape
    if h < 40 or w < 50:
        return []
    y, x = np.mgrid[round(.36*h):round(.91*h):4, round(.1*w):round(.9*w):6]
    x, y = x.ravel(), y.ravel()
    # A regular grid drifts across a stationary object under camera motion.
    # Refit the footprint at the projected support as well as the search grid.
    if len(anchors):
        pixels = np.rint(anchors).astype(int)
        u, v = pixels.T
        inside = (u >= .1*w) & (u < .9*w) & (v >= .36*h) & (v < .91*h)
        x, y = np.r_[x, u[inside]], np.r_[y, v[inside]]
    rx, ry = max(5, round(.052*h)), max(3, round(.022*h))
    du, dv = np.meshgrid(np.linspace(-rx, rx, 7).round(), np.linspace(-ry, ry, 5).round())
    du, dv = du.ravel().astype(int), dv.ravel().astype(int)
    u, v = x[:, None]+du, y[:, None]+dv
    z = depth[v, u].astype(float)
    # On n.X = 1, reciprocal depth is an affine function of pixel coordinates.
    basis = np.stack((du, dv, np.ones_like(du)), axis=1)
    fit = (1/z) @ np.linalg.pinv(basis).T
    a, b, c = fit.T
    normal = np.column_stack((a, b, c-a*x-b*y)) @ k
    length = np.linalg.norm(normal, axis=1)
    normal /= length[:, None]
    distance = 1/c
    residual = abs(z * (fit @ basis.T) - 1) / length[:, None]
    # A camera pointed moderately down is allowed. A frontal wall cannot
    # supply an up direction. The system has no independent gravity sensor.
    valid = (normal[:, 1] > .53) & (abs(normal[:, 0]) < .35) & (normal[:, 2] > -.16)
    reliable = confidence[v, u] >= np.percentile(confidence, 15)
    footprint = rx * distance / k[0, 0]
    roughness = np.quantile(residual, .9, axis=1) / footprint
    valid &= (reliable.mean(axis=1) >= .7) & (roughness < .14)
    valid &= residual.max(axis=1) < .35 * footprint
    # Project a column above the contact point. Closer measured geometry
    # inside the column blocks the proposed approach.
    dx, dy = np.meshgrid(np.array([-rx, 0, rx]), np.rint(h*np.array([.04,.08,.12])).astype(int))
    above = depth[y[:, None]-dy.ravel(), x[:, None]+dx.ravel()]
    valid &= (above >= distance[:, None] - footprint[:, None]).all(axis=1)
    if not valid.any():
        return []
    # Estimate the dominant upward surface family. A second height may
    # share its normal, so this is not a fit to a single global plane.
    normals = normal[valid]
    alignment = normals @ normals.T
    votes = (alignment > np.cos(np.deg2rad(12))).sum(axis=1)
    up = np.median(normals[alignment[votes.argmax()] > np.cos(np.deg2rad(12))], axis=0)
    agreement = normal @ (up / np.linalg.norm(up))
    valid &= agreement > np.cos(np.deg2rad(17))
    score = agreement - roughness
    # A smooth reconstruction may bridge a keyboard, mug or thin ledge.
    # Prefer a less cluttered footprint when geometric fits are comparable.
    if gray is not None:
        texture = gray[v, u].astype(float).reshape(len(x), 5, 7)
        horizontal = np.abs(np.diff(texture, axis=2)) > 20
        vertical = np.abs(np.diff(texture, axis=1)) > 20
        score -= .45 * np.maximum(horizontal.mean(axis=(1, 2)), vertical.mean(axis=(1, 2)))
    points = (np.column_stack((x, y, np.ones_like(x))) @ np.linalg.inv(k).T) * distance[:, None]
    return [(points[i], normal[i], float(score[i])) for i in np.argsort(-score) if valid[i]]


class SurfaceField:
    """Track disjoint support locations across successive geometry keyframes."""

    def __init__(self):
        self.sites = []
        self.serial = 0

    def update(self, depth, confidence, k, pose, gray=None):
        rotation, translation = pose[:, :3], pose[:, 3]
        anchors = []
        for site in self.sites:
            q = k @ (rotation @ site.point + translation)
            if q[2] > 0:
                anchors.append(q[:2]/q[2])
        candidates = planes(depth, confidence, k, gray, anchors)
        if not candidates:
            self.sites = []
            return
        xyz = np.stack([p for p, _, _ in candidates])
        normals = np.stack([n for _, n, _ in candidates])
        available = np.ones(len(xyz), bool)
        chosen = []

        def add(index, identifier, retained=None):
            p, n, quality = candidates[index]
            if retained is not None:
                p = retained
            chosen.append(Site(identifier, (p-translation) @ rotation, n @ rotation, quality,
                               retained is not None))
            # Avoid filling the response with adjacent samples of one patch.
            available[:] &= np.linalg.norm(xyz-p, axis=1) > .105 * p[2]

        for site in self.sites:
            projected = rotation @ site.point + translation
            error = np.linalg.norm(xyz-projected, axis=1)
            compatible = available & (normals @ (rotation @ site.normal) > .94)
            if not compatible.any():
                continue
            index = np.argmin(np.where(compatible, error, np.inf))
            if error[index] < .045 * projected[2]:
                # Keep a fixed point only while it lies on the newly measured
                # plane, inside the observed patch. Never walk to a neighbour.
                delta = projected - xyz[index]
                uv = k @ projected
                center = k @ xyz[index]
                offset = abs(uv[:2]/uv[2] - center[:2]/center[2])
                if (abs(delta @ normals[index]) < .012*projected[2]
                        and np.all(offset <= np.array([.045, .02])*depth.shape[0])):
                    add(index, site.identifier, projected)
        for index in range(len(xyz)):
            if len(chosen) >= 24:
                break
            if available[index]:
                self.serial += 1
                add(index, self.serial)
        self.sites = chosen

    def visible(self, k, pose, shape, measured):
        """Reproject at the current time and check independent foreground depth."""
        if measured is None or min(measured.shape) < 40:
            return []
        scale = np.array(shape[::-1])
        h, w = measured.shape
        results = []
        for site in self.sites:
            p = pose[:, :3] @ site.point + pose[:, 3]
            if p[2] <= 0:
                continue
            x, y = ((k @ p)[:2] / p[2]) / scale
            if not (.09 < x < .91 and .32 < y < .92):
                continue
            u, v = int(w*x), int(h*y)
            rx, ry = max(2, round(.038*h)), max(2, round(.018*h))
            tile = measured[v-ry:v+ry+1, u-rx:u+rx+1].astype(float)
            center = float(np.median(tile))
            if center <= 0 or np.ptp(tile) > 52 or np.mean(tile[-1]) <= np.mean(tile[0]):
                continue
            column = measured[v-round(.11*h):v-ry, u-rx:u+rx+1]
            if column.size and np.mean(column > center + 18) > .1:
                continue
            n = pose[:, :3] @ site.normal
            if n[1] <= .5:
                continue
            slope = -n[0]*k[1, 1]/(n[1]*k[0, 0])
            results.append(dict(x=float(x), y=float(y), width=.104*h/w, height=.044,
                                depth=center/255, slope=float(slope), confidence=site.quality,
                                site=site.identifier, geometric=1, confirmed=site.confirmed))
        return results
