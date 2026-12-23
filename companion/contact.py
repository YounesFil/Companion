"""Two planted feet on a finite patch, independent of the tracking backend."""

from dataclasses import dataclass
from enum import Enum
from math import isfinite

import numpy as np
from numpy.typing import NDArray

type Point2 = tuple[float, float]
type Point3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class Patch:
    """Local tangent frame of one material patch, expressed in camera space."""

    track_id: int
    center_m: Point3
    axis_u: Point3
    axis_v: Point3
    half_size_m: Point2
    edge_error_m: float = 0.0

    def __post_init__(self) -> None:
        axes = np.asarray((self.axis_u, self.axis_v), dtype=np.float64)
        if axes.shape != (2, 3) or not np.allclose(axes @ axes.T, np.eye(2), atol=1e-6):
            raise ValueError("Patch axes must be orthonormal")
        if len(self.center_m) != 3 or not all(map(isfinite, self.center_m)):
            raise ValueError("Invalid patch center")
        if len(self.half_size_m) != 2 or not all(
            isfinite(n) and n > 0 for n in self.half_size_m
        ):
            raise ValueError("Half sizes must be positive and finite")
        if not isfinite(self.edge_error_m) or self.edge_error_m < 0:
            raise ValueError("Invalid edge uncertainty")

    def map_feet(self, stance: "Stance") -> NDArray[np.float64] | None:
        """Return both contact points, or neither when the full soles cannot fit."""
        local = np.asarray((stance.left_m, stance.right_m), dtype=np.float64)
        margin = self.edge_error_m + stance.radius_m
        if np.any(np.abs(local) + margin > self.half_size_m):
            return None
        points = self.center_m + local @ np.asarray((self.axis_u, self.axis_v))
        return points if np.all(points[:, 2] > 0) else None


@dataclass(frozen=True, slots=True)
class Stance:
    """Toe centers in material coordinates and a circular clearance per foot."""

    left_m: Point2
    right_m: Point2
    radius_m: float

    def __post_init__(self) -> None:
        pts = np.asarray((self.left_m, self.right_m), dtype=np.float64)
        if pts.shape != (2, 2) or not np.isfinite(pts).all():
            raise ValueError("Invalid foot coordinates")
        if not isfinite(self.radius_m) or self.radius_m <= 0:
            raise ValueError("Invalid sole radius")
        if np.linalg.norm(pts[0] - pts[1]) < 2 * self.radius_m:
            raise ValueError("Soles overlap")


@dataclass(frozen=True, slots=True)
class Observation:
    """One completed support observation. A missing patch confirms support loss."""

    generation: int
    frame_id: int
    source_ms: int
    patch: Patch | None

    def __post_init__(self) -> None:
        if not all(
            isinstance(n, int) and n >= 0
            for n in (self.generation, self.frame_id, self.source_ms)
        ):
            raise ValueError("Expected nonnegative integer generation, frame and time")


class Release(Enum):
    VIEW_CHANGED = "view changed"
    EXPIRED = "evidence expired"
    LOST = "support lost"
    UNSAFE = "insufficient support"


class Contact:
    """Advance in monotonic time. Only an explicit landing can establish contact."""

    def __init__(self, max_age_ms: int = 100) -> None:
        if not isinstance(max_age_ms, int) or max_age_ms <= 0:
            raise ValueError("Invalid support lifetime")
        self._max_age_ms = max_age_ms
        self._generation = 0
        self._now_ms = -1
        self._latest: Observation | None = None
        self._stance: Stance | None = None

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def feet_m(self) -> NDArray[np.float64] | None:
        if self._stance is None or self._latest is None or self._latest.patch is None:
            return None
        return self._latest.patch.map_feet(self._stance)

    def reset_view(self) -> Release | None:
        self._generation += 1
        self._latest = None
        return self._release(Release.VIEW_CHANGED)

    def _release(self, reason: Release) -> Release | None:
        if self._stance is None:
            return None
        self._stance = None
        return reason

    def land(self, stance: Stance) -> bool:
        """Request touchdown after advancing to the current output time."""
        if self._stance is not None or self._latest is None:
            return False
        if self._now_ms - self._latest.source_ms >= self._max_age_ms:
            return False
        patch = self._latest.patch
        if patch is None or patch.map_feet(stance) is None:
            return False
        self._stance = stance
        return True

    def advance(self, now_ms: int, sample: Observation | None = None) -> Release | None:
        """Tick every output frame, even when the worker has no new sample."""
        if not isinstance(now_ms, int) or now_ms < 0 or now_ms < self._now_ms:
            raise ValueError("Output time must be monotonic")
        if sample is not None and sample.source_ms > now_ms:
            raise ValueError("Future observations are forbidden")
        self._now_ms = now_ms
        previous = self._latest
        release = None
        if previous is not None and now_ms - previous.source_ms >= self._max_age_ms:
            release = self._release(Release.EXPIRED)

        if sample is None or sample.generation != self._generation:
            return release
        if previous is not None and (
            sample.frame_id <= previous.frame_id or sample.source_ms < previous.source_ms
        ):
            return release
        self._latest = sample
        if self._stance is None:
            return release
        assert previous is not None and previous.patch is not None
        if sample.patch is None or sample.patch.track_id != previous.patch.track_id:
            return self._release(Release.LOST)
        if sample.patch.map_feet(self._stance) is None:
            return self._release(Release.UNSAFE)
        return None
