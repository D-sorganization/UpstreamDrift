"""Strict numeric contracts for the coupled acceleration ledger (#15824 slice 1).

Extracted from Panel th_8192b541f815 / ADR-0062 WP-0 so the ledger vocabulary can
land and be reviewed on its own. This module holds only the PRE-LEDGER-01
validation primitives; the ledger, wrench, rollout and bundle dataclasses arrive
with the follow-up slices and will consume them from here.

Every validator rejects booleans *before* numeric coercion. ``float(True)`` is a
silent ``1.0``, and a boolean torque or mass entry would otherwise be recorded as
a legitimate physical magnitude rather than flagged as a contract violation.

All returned arrays are immutable ``float64`` defensive copies, so a caller cannot
mutate a ledger entry after the closure and power identities were checked against
it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.simulation_backends import zvcf_v2 as _z

Array = NDArray[np.float64]

MASS_SYMMETRY_TOL = 1e-12
MASS_CONDITION_MAX = 1e12

__all__ = [
    "MASS_CONDITION_MAX",
    "MASS_SYMMETRY_TOL",
    "Array",
    "validate_finite_float",
    "validate_real_matrix",
    "validate_real_vector",
    "validate_spd_mass_matrix",
]


def _contains_bool(value: Any) -> bool:
    """Return True if ``value`` is or recursively contains a boolean element."""
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype == object:
            return any(_contains_bool(item) for item in value.flat)
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_bool(item) for item in value)
    return False


def validate_finite_float(value: Any, name: str) -> float:
    """Validate a finite real scalar, rejecting booleans before float coercion."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise _z.ZvcfNonFiniteInputError(f"{name} must be a finite real scalar")
    out = float(value)
    if not math.isfinite(out):
        raise _z.ZvcfNonFiniteInputError(f"{name} must be finite")
    return out


def validate_real_vector(value: Any, name: str, size: int | None = None) -> Array:
    """PRE-LEDGER-01: finite 1-D float64 vector, rejecting bools prior to coercion."""
    if value is None or _contains_bool(value):
        raise _z.ZvcfNonFiniteInputError(f"{name} requires finite real 1-D values")
    arr = _z.real_array(value, name)
    if arr.ndim != 1 or arr.size == 0:
        raise _z.ZvcfShapeMismatchError(f"{name} must be a non-empty 1-D vector")
    if size is not None and arr.shape != (size,):
        raise _z.ZvcfShapeMismatchError(f"{name} expected ({size},), got {arr.shape}")
    out = np.array(arr, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


def validate_real_matrix(
    value: Any,
    name: str,
    shape: tuple[int, int] | None = None,
    *,
    allow_empty_rows: bool = False,
) -> Array:
    """Finite 2-D float64 matrix, rejecting booleans prior to coercion."""
    if value is None or _contains_bool(value):
        raise _z.ZvcfNonFiniteInputError(f"{name} requires finite real 2-D values")
    arr = _z.real_array(value, name)
    if arr.ndim != 2:
        raise _z.ZvcfShapeMismatchError(f"{name} must be a 2-D matrix")
    if not allow_empty_rows and (arr.shape[0] == 0 or arr.shape[1] == 0):
        raise _z.ZvcfShapeMismatchError(f"{name} must be non-empty")
    if shape is not None and arr.shape != shape:
        raise _z.ZvcfShapeMismatchError(f"{name} expected {shape}, got {arr.shape}")
    out = np.array(arr, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


def validate_spd_mass_matrix(mass: Any) -> Array:
    """PRE-LEDGER-01: verify SPD mass matrix (symmetry<=1e-12, Cholesky, cond<=1e12)."""
    arr = validate_real_matrix(mass, "M")
    if arr.shape[0] != arr.shape[1]:
        raise _z.ZvcfShapeMismatchError(f"M must be square, got {arr.shape}")
    if float(np.linalg.norm(arr - arr.T, np.inf)) > MASS_SYMMETRY_TOL:
        raise _z.ZvcfNonSPDError("M symmetry residual exceeds 1e-12")
    try:
        np.linalg.cholesky(arr)
    except np.linalg.LinAlgError as exc:
        raise _z.ZvcfNonSPDError("M must be positive definite") from exc
    if float(np.linalg.cond(arr)) > MASS_CONDITION_MAX:
        raise _z.ZvcfNonSPDError("M condition number exceeds 1e12")
    return arr
