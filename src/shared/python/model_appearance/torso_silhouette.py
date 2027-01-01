"""Gate: the shirted torso is no wider or deeper than the body under it (#18318).

Positions are in the fitted rest frame: x forward, y left, z up, metres.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

Array = NDArray[np.float64]

#: Largest width or depth the shirt may add at chest and shoulders (both sides).
MAX_EXCESS_M = 0.020
#: Points further off the midline belong to the arms.
HALF_WIDTH_M = 0.22
#: Half height of one measured slab.
HALF_SLAB_M = 0.03
#: Heights as shares of the way from the hip midpoint to the shoulder joints.
SHARES = (0.65, 0.8, 0.95)


def chest_and_shoulder_heights(joints: Mapping[str, Array]) -> list[float]:
    """Rest-frame z of the measured slabs, lower chest to shoulders."""
    hip = 0.5 * float(joints["hip_l"][2] + joints["hip_r"][2])
    top = 0.5 * float(joints["shoulder_l"][2] + joints["shoulder_r"][2])
    return [hip + share * (top - hip) for share in SHARES]


def _extent(points: Array) -> Array:
    return np.asarray(np.ptp(points[:, :2], axis=0), dtype=np.float64)


def silhouette_excess(
    shirt: Array, body: Array, heights: Sequence[float]
) -> list[tuple[float, float]]:
    """``(width, depth)`` added by the shirt at each height, metres.

    The body slab at a height is its points near that height and the midline;
    the shirt slab is the cloth whose nearest body point lies in it, so sleeve
    and trunk are compared with the same flesh. Precondition: both are
    ``(n, 3)``. Raises ``ValueError`` for a height with no body or cloth.
    """
    under = cKDTree(body).query(shirt)[1]
    out = []
    for height in heights:
        slab = (np.abs(body[:, 2] - height) <= HALF_SLAB_M) & (
            np.abs(body[:, 1]) <= HALF_WIDTH_M
        )
        over = shirt[slab[under]]
        if not (slab.any() and len(over)):
            raise ValueError(f"no points at height {height:.3f} m")
        depth, width = _extent(over) - _extent(body[slab])
        out.append((float(width), float(depth)))
    return out
