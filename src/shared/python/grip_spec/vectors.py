"""Shared DbC vector primitives for the grip_spec geometry modules (#16113).

The landmark and wrist-set modules normalise axis vectors under one contract, so
that contract lives here once instead of in two near-identical private copies —
the DRY duplication ratchet blocks the second copy, and one owner keeps the
rejection messages honest across both call sites.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from src.shared.python.contracts import require


def unit_vector(axis: npt.ArrayLike, name: str = "axis") -> npt.NDArray[np.float64]:
    """DbC: normalise a 3-vector, refusing a wrong shape or a zero vector.

    Args:
        axis: Any length-3 array-like; the result keeps its direction.
        name: Label named in the rejection messages for the caller's variable.
    """
    vector = np.asarray(axis, dtype=float)
    require(
        vector.shape == (3,), f"{name} must be a 3-vector, got shape {vector.shape}"
    )
    norm = float(np.linalg.norm(vector))
    require(norm > 1e-12, f"{name} must not be a zero vector")
    return vector / norm


__all__ = ["unit_vector"]
