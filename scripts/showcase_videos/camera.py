"""The pinhole camera that renders a pane, used to place every overlay (#18279).

Vertical field of view in degrees, world up ``+z``, lengths in metres and pixels
measured from the top left corner of the pane.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

NEAR_M = 0.05


@dataclass(frozen=True)
class Camera:
    """One pane's camera. Precondition: a real view direction and pane size."""

    eye: tuple[float, ...]
    at: tuple[float, ...]
    fov: float
    width: int
    height: int

    def __post_init__(self) -> None:
        if not 0.0 < self.fov < 180.0:
            raise ValueError(f"fov must be between 0 and 180 degrees: {self.fov}")
        if self.width < 1 or self.height < 1:
            raise ValueError(f"pane size must be positive: {self.width}x{self.height}")
        view = np.subtract(self.at, self.eye, dtype=float)
        if view.shape != (3,) or not np.linalg.norm(np.cross(view, [0, 0, 1.0])) > 0:
            raise ValueError("eye and at must differ and not look straight up or down")

    def project(self, points: Any) -> tuple[np.ndarray, np.ndarray]:
        """Pixels and depth of points; NaN pixels closer than ``NEAR_M``."""
        forward = np.subtract(self.at, self.eye, dtype=float)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        rel = np.atleast_2d(np.asarray(points, dtype=float)) - self.eye
        depth = rel @ forward
        focal = self.height / 2 / np.tan(np.radians(self.fov / 2))
        safe = np.where(depth > NEAR_M, depth, np.nan)
        x = self.width / 2 + focal * (rel @ right) / safe
        y = self.height / 2 - focal * (rel @ up) / safe
        return np.stack([x, y], axis=1), depth
