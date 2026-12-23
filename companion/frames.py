"""One immutable RGB sample. All frame identities are scoped to a generation."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Frame:
    generation: int
    index: int
    time_ns: int
    clock: str
    rgb: NDArray[np.uint8]

    def __post_init__(self) -> None:
        if min(self.generation, self.index, self.time_ns) < 0:
            raise ValueError("Negative frame identity or time")
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or self.rgb.dtype != np.uint8:
            raise ValueError("Expected H x W x 3 uint8 RGB")
        self.rgb.flags.writeable = False
