"""
Spatial inertia matrices and transformations.

Implements functions for constructing and transforming spatial inertia matrices
used in rigid body dynamics.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from .spatial_vectors import skew

# Round-off allowance for the positive-semidefinite inertia check, relative to
# the largest inertia entry (a physical inertia is only PSD up to round-off).
_INERTIA_PSD_RTOL = 1e-10


def _require_finite(
    array: npt.NDArray[np.float64],
    name: str,
) -> None:
    """Raise when *array* contains a NaN or infinite entry."""
    if not bool(np.all(np.isfinite(array))):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)


def mcI(
    mass: float,
    com: npt.NDArray[np.float64],
    I_com: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Construct spatial inertia matrix from mass, COM, and rotational inertia.

    The spatial inertia matrix has the form:
        I_spatial = [ I_com + m*c_cross*c_cross^T    m*c_cross ]
                    [      m*c_cross^T               m*I_3     ]

    where c is the COM vector and c× is its skew-symmetric matrix.
    """
    com = np.asarray(com, dtype=float).ravel()
    i_com = np.asarray(I_com, dtype=float)

    if not isinstance(mass, int | float) or not math.isfinite(mass) or mass <= 0:
        msg = f"mass must be positive finite scalar, got {mass}"
        raise ValueError(msg)
    if com.shape != (3,):
        msg = f"com must be 3x1 vector, got shape {com.shape}"
        raise ValueError(msg)
    if i_com.shape != (3, 3):
        msg = f"I_com must be 3x3 matrix, got shape {i_com.shape}"
        raise ValueError(msg)
    _require_finite(com, "com")
    _require_finite(i_com, "I_com")

    # Symmetrize inertia tensor (numerical precision)
    i_com = (i_com + i_com.T) / 2

    scale = max(1.0, float(np.max(np.abs(i_com))))
    if float(np.min(np.linalg.eigvalsh(i_com))) < -_INERTIA_PSD_RTOL * scale:
        msg = "I_com must be positive semidefinite (non-negative inertia)"
        raise ValueError(msg)

    c_skew = skew(com)
    i_ref = i_com + mass * (c_skew @ c_skew.T)

    res = np.zeros((6, 6), dtype=np.float64)
    res[0:3, 0:3] = i_ref

    mass_c_skew = mass * c_skew
    res[0:3, 3:6] = mass_c_skew
    res[3:6, 0:3] = mass_c_skew.T

    res[3, 3] = mass
    res[4, 4] = mass
    res[5, 5] = mass

    return res


def mci(
    mass: float, com: npt.NDArray[np.float64], i_com: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Alias for mcI to preserve legacy naming."""
    return mcI(mass, com, i_com)


def transform_spatial_inertia(
    I_B: npt.NDArray[np.float64],
    X: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Transform spatial inertia between frames.

    The transformation formula is:
        I_A = Xᵀ · I_B · X
    """
    i_b = np.asarray(I_B, dtype=float)
    x = np.asarray(X, dtype=float)

    if i_b.shape != (6, 6):
        msg = f"I_B must be 6x6 matrix, got shape {i_b.shape}"
        raise ValueError(msg)
    if x.shape != (6, 6):
        msg = f"X must be 6x6 matrix, got shape {x.shape}"
        raise ValueError(msg)
    _require_finite(i_b, "I_B")
    _require_finite(x, "X")

    i_b = (i_b + i_b.T) / 2
    result = x.T @ i_b @ x
    return np.array((result + result.T) / 2, dtype=np.float64)
