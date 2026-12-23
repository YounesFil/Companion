"""Unmirrored camera space has X right, Y down and positive axial Z forward."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True)
class Pinhole:
    """Intrinsics in pixels. Integer pixel coordinates refer to pixel centers."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        if not all(isinstance(n, int) and n > 0 for n in (self.width, self.height)):
            raise ValueError("Image dimensions must be positive integers")
        if not all(map(isfinite, (self.fx, self.fy, self.cx, self.cy))):
            raise ValueError("Intrinsics must be finite")
        if min(self.fx, self.fy) <= 0:
            raise ValueError("Focal lengths must be positive")

    def project(self, xyz_m: ArrayLike) -> NDArray[np.float64]:
        """Project points of shape (..., 3). Points outside the image stay unclipped."""
        points = np.asarray(xyz_m, dtype=np.float64)
        if points.shape[-1:] != (3,) or not np.isfinite(points).all():
            raise ValueError("Expected finite XYZ points")
        if np.any(points[..., 2] <= 0):
            raise ValueError("Projection requires positive camera depth")
        return points[..., :2] / points[..., 2:] * (self.fx, self.fy) + (self.cx, self.cy)

    def unproject(self, uv_px: ArrayLike, z_m: ArrayLike) -> NDArray[np.float64]:
        """Reconstruct points from pixels and axial depth in meters, never ray range."""
        pixels = np.asarray(uv_px, dtype=np.float64)
        if pixels.shape[-1:] != (2,) or not np.isfinite(pixels).all():
            raise ValueError("Expected finite UV pixels")
        depth = np.broadcast_to(np.asarray(z_m, dtype=np.float64), pixels.shape[:-1])
        if not np.isfinite(depth).all() or np.any(depth <= 0):
            raise ValueError("Expected finite positive axial depth")
        xy = (pixels - (self.cx, self.cy)) / (self.fx, self.fy)
        return np.concatenate((xy * depth[..., None], depth[..., None]), axis=-1)

    def crop_resize(
        self, box: tuple[int, int, int, int], size: tuple[int, int]
    ) -> "Pinhole":
        """Apply an integer crop (left, top, width, height) then resize to (width, height)."""
        x, y, w, h = box
        if not all(isinstance(n, int) for n in box) or min(w, h) <= 0:
            raise ValueError("Invalid crop dimensions")
        if min(x, y) < 0 or x + w > self.width or y + h > self.height:
            raise ValueError("Crop exceeds the input image")
        sx, sy = size[0] / w, size[1] / h
        # Resize maps pixel edges. Convert the principal point back to center indices.
        return Pinhole(
            *size, self.fx * sx, self.fy * sy,
            (self.cx - x + 0.5) * sx - 0.5,
            (self.cy - y + 0.5) * sy - 0.5,
        )
