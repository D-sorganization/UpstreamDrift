"""Fixed-state contracts for ADR-0062 torque adapters."""

import warnings
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from src.shared.python.simulation_backends.zvcf_v2 import (
    AdapterCapability,
    UnsupportedCounterfactualError,
    validated_fixed_state,
)


class ZvcfUnsupportedError(UnsupportedCounterfactualError):
    """No certified torque boundary."""


class ZvcfUnverifiedForceElementError(ZvcfUnsupportedError):
    """A force element has no certified control-independent law."""


class ZvcfActiveSetMismatchError(ZvcfUnsupportedError):
    """The two evaluations occupy different constraint branches."""


class ZvcfShapeMismatchError(ValueError):
    """A fixed-state argument has the wrong dimensions."""


class ZvcfNonFiniteInputError(ValueError):
    """The operator requires finite real numbers."""


class ZvcfNonSPDError(ZvcfUnsupportedError):
    """The mass matrix is not symmetric positive definite."""


KAPPA_MAX = 1e12


def checked_mass(mass: ArrayLike, *, kappa_max: float = KAPPA_MAX) -> np.ndarray:
    """Certify ``mass`` is SPD and well conditioned before a solve (ADR-0062).

    Cholesky certifies positive definiteness and ``kappa_2`` bounds how far a
    solve may amplify roundoff into a published counterfactual.

    Raises:
        ZvcfNonSPDError: ``mass`` is not finite, symmetric or positive definite.
        ZvcfUnsupportedError: ``kappa_2(mass)`` exceeds ``kappa_max``.
    """
    m = np.asarray(mass, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ZvcfNonSPDError(f"mass must be square (n, n), got {m.shape}")
    if not np.isfinite(m).all() or not np.allclose(m, m.T):
        raise ZvcfNonSPDError("mass must be finite and symmetric")
    try:
        np.linalg.cholesky(m)
    except np.linalg.LinAlgError as exc:
        raise ZvcfNonSPDError("mass is not positive definite") from exc
    kappa = float(np.linalg.cond(m))
    if not np.isfinite(kappa) or kappa > kappa_max:
        raise ZvcfUnsupportedError(
            f"mass condition number {kappa:.3g} exceeds {kappa_max:g}"
        )
    return m


def inputs(
    q: np.ndarray, v: np.ndarray, tau: np.ndarray, nq: int, nv: int, nu: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate before any SDK converts booleans or flattens matrices."""
    for x, n in ((q, nq), (v, nv), (tau, nu)):
        a = np.asarray(x)
        if a.shape != (n,):
            raise ZvcfShapeMismatchError(f"expected ({n},), got {a.shape}")
        if (
            a.dtype.kind not in "iuf"
            or not np.isfinite(a).all()
            or any(isinstance(i, (bool, np.bool_)) for i in x)
        ):
            raise ZvcfNonFiniteInputError("expected finite real inputs")
    return validated_fixed_state(q, v, tau, nq=nq, nv=nv, n_act=nu)


def legacy(baseline: Callable[[np.ndarray], np.ndarray], q: np.ndarray) -> np.ndarray:
    """Warn and delegate to the rest diagnostic."""
    warnings.warn(
        "ADR-0062 deprecates compute_zvcf (zvcf/1). Use compute_zvbl for rest or compute_zvcf_v2 for control.",
        DeprecationWarning,
        stacklevel=3,
    )
    return baseline(q)


def same_branch(verified: bool) -> AdapterCapability:
    """Certify a control difference only for verified drives."""
    return AdapterCapability.SAME_BRANCH if verified else AdapterCapability.UNSUPPORTED


def require_supported(capability: AdapterCapability) -> None:
    """Reject uncertified adapters before evaluating dynamics."""
    if capability is AdapterCapability.UNSUPPORTED:
        raise ZvcfUnsupportedError("no verified affine torque boundary")
