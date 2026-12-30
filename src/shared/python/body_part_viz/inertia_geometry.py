"""Ellipsoid of uniform density with the same mass and inertia as a rigid solid.

The one place that turns an inertia tensor into a drawable shape (#18129). For a
solid of mass ``m`` with principal moments ``I``, the squared semi-axes are
``a_i^2 = (5 / 2m) (I_j + I_k - I_i)``. A tensor that breaks the triangle
inequality gives a negative square; it is reported as computed, never repaired.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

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


def finite_real_array(value: object, name: str) -> np.ndarray:
    """``value`` as a numeric array; bool and text are rejected, never coerced.

    Raises:
        ValueError: If any element is not a finite real number.
    """
    array = np.asarray(value)
    # NumPy promotes [True, 0.5] to float, so plain sequences are checked by item.
    items = () if isinstance(value, np.ndarray) else np.asarray(value, object).flat
    if array.dtype.kind not in "iuf" or not all(
        isinstance(item, Real) and not isinstance(item, (bool, np.bool_))
        for item in items
    ):
        raise ValueError(f"{name} must hold only real numbers, not bool or text")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def inertia_ellipsoid(
    mass_kg: float, inertia_com_kg_m2: np.ndarray
) -> InertiaEllipsoid:
    """Equivalent ellipsoid of a solid, in the frame of its inertia tensor.

    Postcondition: ``axes`` is right-handed and
    ``axes @ diag(principal_moments) @ axes.T`` reproduces the tensor.

    Raises:
        ValueError: If mass is not a positive finite number or the tensor is
            not a finite, symmetric 3x3 matrix of numbers.
    """
    mass = finite_real_array(mass_kg, "mass_kg")
    tensor = finite_real_array(inertia_com_kg_m2, "inertia_com_kg_m2").astype(float)
    if mass.ndim or mass <= 0.0:
        raise ValueError(f"mass_kg must be a positive scalar, got {mass_kg}")
    if tensor.shape != (3, 3):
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
