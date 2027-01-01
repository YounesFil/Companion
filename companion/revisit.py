"""Short-lived camera-relative observations for re-identifying surface sites."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class View:
    gray: np.ndarray
    k: np.ndarray
    pixels: np.ndarray
    descriptors: np.ndarray
    points: np.ndarray

    @classmethod
    def observe(cls, gray, k, cloud):
        """Associate image features with nearby projected 3D samples."""
        if not len(cloud):
            return None
        keys, descriptors = cv2.SIFT_create(nfeatures=350, contrastThreshold=.025).detectAndCompute(gray, None)
        if len(keys) < 10:
            return None
        pixels = np.float32([key.pt for key in keys])
        cloud = cloud[cloud[:, 2] > 0]
        if not len(cloud):
            return None
        uv = (cloud @ k.T)[:, :2] / cloud[:, 2:]
        distance, ids = cv2.batchDistance(pixels, np.float32(uv), cv2.CV_32F, K=1)
        valid = distance[:, 0] < 3
        if valid.sum() < 10:
            return None
        pixels = pixels[valid]
        z = cloud[ids[valid, 0], 2]
        rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(k).T
        return cls(gray.copy(), k.copy(), pixels, descriptors[valid], rays * z[:, None])


@dataclass(frozen=True)
class SiteFrame:
    view: View
    center: np.ndarray
    point: np.ndarray

    def retrieve(self, current):
        """Estimate pose from the surroundings, then verify the support separately."""
        source = self.view
        pairs = cv2.BFMatcher().knnMatch(source.descriptors, current.descriptors, k=2)
        # Multiple orientations can describe one corner. Count it only once.
        unique = {}
        for first, second in pairs:
            if first.distance < .75 * second.distance:
                xy = current.pixels[first.trainIdx]
                unique[tuple(xy.round())] = (first.queryIdx, first.trainIdx)
        if len(unique) < 10:
            return None
        i, j = np.array(list(unique.values())).T
        background = np.linalg.norm(source.pixels[i] - self.center, axis=1) > 10
        a, b = i[background], j[background]
        if len(a) < 10:
            return None
        xyz, pixels = source.points[a], current.pixels[b]
        ok, r, t, inliers = cv2.solvePnPRansac(
            xyz, pixels, current.k, None, iterationsCount=100,
            reprojectionError=2., flags=cv2.SOLVEPNP_EPNP)
        if not ok or len(inliers) < max(9, .4 * len(a)):
            return None
        fit = inliers.ravel()
        r, t = cv2.solvePnPRefineLM(xyz[fit], pixels[fit], current.k, None, r, t)
        rotation = cv2.Rodrigues(r)[0]
        z = xyz[fit] @ rotation[2] + t[2, 0]
        depth = self.point @ rotation[2] + t[2, 0]
        if not np.isfinite(depth) or depth <= 0 or np.any(z <= 0):
            return None
        # A fresh map may have a different scale. The site never votes on it.
        ratios = current.points[b[fit], 2] / z
        scale = np.median(ratios)
        if not np.isfinite(scale) or scale <= 0 or np.median(abs(ratios / scale - 1)) > .06:
            return None
        pixel = self.verify(current, rotation, t.ravel())
        return None if pixel is None else (pixel, depth * scale)

    def verify(self, current, rotation, translation):
        # Use a small fronto-parallel neighbourhood to compensate for camera
        # rotation and scale. The final support plane is fitted independently.
        source = self.view
        extent = np.array(source.gray.shape[::-1])
        if np.any(self.center < 8) or np.any(self.center >= extent - 8):
            return None
        template = cv2.getRectSubPix(source.gray, (17, 17), tuple(self.center))
        if template.std() < 3:
            return None
        transform = rotation + np.outer(translation, [0, 0, 1]) / self.point[2]
        origin = np.eye(3)
        origin[:2, 2] = self.center - 13
        warp = current.k @ transform @ np.linalg.inv(source.k) @ origin
        predicted = warp @ [13, 13, 1]
        if predicted[2] <= 0:
            return None
        position = predicted[:2] / predicted[2]
        if np.any(position < 10) or np.any(position >= np.array(current.gray.shape[::-1]) - 10):
            return None
        search = cv2.warpPerspective(current.gray, warp, (27, 27), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, peak = cv2.minMaxLoc(scores)
        if score < .78 or np.linalg.norm(np.array(peak) - 5) > 4:
            return None
        q = warp @ np.r_[np.array(peak) + 8, 1]
        return q[:2] / q[2] if q[2] > 0 else None
