"""Depth ordering for aligned, same-frame axial depth samples."""

from enum import IntEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray


class Order(IntEnum):
    OUTSIDE = 0
    UNKNOWN = 1
    REAL_IN_FRONT = 2
    CREATURE_IN_FRONT = 3


def depth_order(
    real_z_m: ArrayLike, creature_z_m: ArrayLike, uncertainty_m: ArrayLike
) -> NDArray[np.uint8]:
    """Classify overlap with a combined absolute error bound in meters.

    Missing creature depth denotes empty raster coverage. Missing real evidence
    inside the creature remains unknown for edge refinement by the caller.
    """
    real = np.asarray(real_z_m, dtype=np.float32)
    creature = np.asarray(creature_z_m, dtype=np.float32)
    error = np.asarray(uncertainty_m, dtype=np.float32)
    if real.ndim != 2 or creature.shape != real.shape:
        raise ValueError("Expected depth images on the same pixel grid")
    if error.shape not in ((), real.shape) or np.any(error < 0):
        raise ValueError("Expected a nonnegative scalar or per-pixel uncertainty")
    covered = np.isfinite(creature) & (creature > 0)
    known = covered & np.isfinite(real) & (real > 0) & np.isfinite(error)
    order = np.full(real.shape, Order.OUTSIDE, dtype=np.uint8)
    order[covered] = Order.UNKNOWN
    delta = np.zeros_like(real)
    np.subtract(real, creature, out=delta, where=known)
    order[known & (delta < -error)] = Order.REAL_IN_FRONT
    order[known & (delta > error)] = Order.CREATURE_IN_FRONT
    return order
