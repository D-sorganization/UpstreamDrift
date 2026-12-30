"""Ellipsoid of uniform density with the same mass and inertia as a rigid solid.

The one place that turns an inertia tensor into a drawable shape (#18129). For a
solid of mass ``m`` with principal moments ``I``, the squared semi-axes are
``a_i^2 = (5 / 2m) (I_j + I_k - I_i)``. A tensor that breaks the triangle
inequality gives a negative square; it is reported as computed, never repaired.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Round-off allowance on ``a_i^2 / 5``; an ideal rod or plate has exact zeros.
SECOND_MOMENT_TOLERANCE_M2 = 1e-9
#: Moments closer than this fraction do not define distinct principal axes.
NEAR_EQUAL_FRACTION = 0.01


@dataclass(frozen=True)
class InertiaEllipsoid:
    """Principal shape of one solid; columns of ``axes`` match the value order."""

    mass_kg: float
    principal_moments_kg_m2: np.ndarray
    squared_semi_axes_m2: np.ndarray
    axes: np.ndarray

    @property
    def physical(self) -> bool:
        """Whether some real body has this mass and tensor."""
        return bool(
            self.squared_semi_axes_m2.min() >= -5.0 * SECOND_MOMENT_TOLERANCE_M2
        )

    @property
    def semi_axes_m(self) -> np.ndarray:
        """True semi-axes, with no display minimum.

        Raises:
            ValueError: If the tensor has no real equivalent body.
        """
        if not self.physical:
            raise ValueError("Inertia tensor has no real equivalent body")
        return np.asarray(np.sqrt(np.maximum(self.squared_semi_axes_m2, 0.0)))

    @property
    def axes_arbitrary(self) -> bool:
        """Whether two moments are too close to define their axis directions."""
        moments = np.sort(self.principal_moments_kg_m2)
        return bool(np.diff(moments).min() <= NEAR_EQUAL_FRACTION * moments[-1])


def inertia_ellipsoid(
    mass_kg: float, inertia_com_kg_m2: np.ndarray
) -> InertiaEllipsoid:
    """Equivalent ellipsoid of a solid, in the frame of its inertia tensor.

    Postcondition: ``axes`` is right-handed and
    ``axes @ diag(principal_moments) @ axes.T`` reproduces the tensor.

    Raises:
        ValueError: If mass is not positive or the tensor is not a finite,
            symmetric 3x3 matrix.
    """
    tensor = np.asarray(inertia_com_kg_m2, dtype=float)
    if not np.isfinite(mass_kg) or mass_kg <= 0.0:
        raise ValueError(f"mass_kg must be positive, got {mass_kg}")
    if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
        raise ValueError("inertia_com_kg_m2 must be a finite 3x3 matrix")
    if not np.allclose(tensor, tensor.T, rtol=0.0, atol=1e-9 * np.abs(tensor).max()):
        raise ValueError("inertia_com_kg_m2 must be symmetric")
    half_trace = np.trace(tensor) / 2
    second, axes = np.linalg.eigh((half_trace * np.eye(3) - tensor) / mass_kg)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    return InertiaEllipsoid(
        float(mass_kg), half_trace - mass_kg * second, 5.0 * second, axes
    )
