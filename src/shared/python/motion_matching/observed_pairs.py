"""The one rule for which model and target marker pairs count as observed."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def observed_pairs(
    model: NDArray[np.float64],
    target: NDArray[np.float64],
    mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.bool_]:
    """Return True where both points are finite and the recording allows the pair.

    A marker lost in either stream has NaN in at least one component, so one
    missing component removes the whole pair. ``mask`` can only remove pairs.
    It never restores a point that has no position.

    Args:
        model: Model points, shape ``(..., 3)``.
        target: Recorded points on the same rows, same shape as ``model``.
        mask: The recording's own validity, shape ``(...)`` and boolean.

    Returns:
        A new boolean array of shape ``(...)``.

    Raises:
        ValueError: If the points are not matching XYZ triples, or the mask is
            not one boolean per pair.
    """
    if model.ndim < 1 or model.shape[-1] != 3 or model.shape != target.shape:
        raise ValueError("Expected matching model and target marker triples")
    paired = np.asarray(
        np.isfinite(model).all(axis=-1) & np.isfinite(target).all(axis=-1),
        dtype=np.bool_,
    )
    if mask is None:
        return paired
    if mask.shape != paired.shape or mask.dtype != np.bool_:
        raise ValueError("The marker mask needs one boolean per marker")
    return np.asarray(paired & mask, dtype=np.bool_)
