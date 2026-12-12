"""Shared coupled acceleration ledger, power, and frame contracts (#15824)."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.simulation_backends import zvcf_v2 as _z
from src.shared.python.simulation_backends.ztcf_zvcf import (
    DRIFT_LEDGER_KEYS as DRIFT_LEDGER_KEYS,
    LEDGER_ACCEL_KEYS as LEDGER_ACCEL_KEYS,
    LEDGER_DRIFT_KEY as LEDGER_DRIFT_KEY,
    LEDGER_TOTAL_KEY as LEDGER_TOTAL_KEY,
    ContactConvention as ContactConvention,
    HandWrenchFrame as HandWrenchFrame,
    WrenchConvention as WrenchConvention,
)

Array = NDArray[np.float64]

COORDINATE_FRAME, UNITS_CONTRACT = "z_up_rh", "SI_float64"
STANDARD_GRAVITY_M_S2 = 9.80665
COUNTERFACTUAL_BUNDLE_SCHEMA_VERSION = "counterfactual_bundle/2.0.0"
_VEC_KEYS = (
    LEDGER_TOTAL_KEY,
    *LEDGER_ACCEL_KEYS,
    LEDGER_DRIFT_KEY,
    "a_zvcf_v2",
    "a_ztcf_v1",
    "a_zvbl_v1",
)
MASS_SYMMETRY_TOL, MASS_CONDITION_MAX = 1e-12, 1e12
LEDGER_CLOSURE_RTOL, AFFINE_SUPERPOSITION_TOL = 1e-10, 1e-12
DAMPING_POWER_TOL_W, ELASTIC_POWER_TOL = 1e-15, 1e-12
WORKLESS_CONSTRAINT_TOL_W = 1e-12


def validate_finite_float(value: Any, name: str) -> float:
    """Return a finite IEEE-754 float, rejecting booleans and non-finite inputs."""
    num_t = (int, float, np.integer, np.floating)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, num_t):
        raise _z.ZvcfNonFiniteInputError(f"{name} requires a real number")
    out = float(value)
    if not math.isfinite(out):
        raise _z.ZvcfNonFiniteInputError(f"{name} must be finite")
    return out


def _frozen(value: Any, name: str, shape: tuple[int, ...] | None = None) -> Array:
    arr = np.array(_z.real_array(value, name, shape), dtype=np.float64, copy=True)
    arr.flags.writeable = False
    return arr


def _check_close(actual: Array, target: Array, tol: float, label: str) -> None:
    if float(np.linalg.norm(actual - target, np.inf)) > tol * max(
        1.0, float(np.linalg.norm(target, np.inf))
    ):
        raise _z.ZvcfContractError(f"{label} residual exceeds tolerance")


def validate_spd_mass_matrix(mass: Any) -> Array:
    """Enforce PRE-LEDGER-01: finite, symmetric, SPD, well-conditioned ``M(q)``."""
    arr = _frozen(mass, "M")
    if arr.ndim != 2 or arr.size == 0 or arr.shape[0] != arr.shape[1]:
        raise _z.ZvcfShapeMismatchError("M must be non-empty square (n, n)")
    if float(np.linalg.norm(arr - arr.T, np.inf)) > MASS_SYMMETRY_TOL:
        raise _z.ZvcfNonSPDError("M symmetry residual exceeds 1e-12")
    try:
        np.linalg.cholesky(arr)
    except np.linalg.LinAlgError as exc:
        raise _z.ZvcfNonSPDError("M must be positive definite") from exc
    if float(np.linalg.cond(arr)) > MASS_CONDITION_MAX:
        raise _z.ZvcfNonSPDError("M condition number exceeds 1e12")
    return arr


@dataclass(frozen=True)
class PowerBalanceLedger:
    """Common-velocity mechanical power split [W] (``P_elastic=-dU/dt``, ``P_damp<=0``)."""

    power_elastic_w: float
    power_damping_w: float
    power_act_w: float
    power_gravity_w: float
    power_constraint_w: float
    power_other_w: float = 0.0

    def __post_init__(self) -> None:
        for f in fields(self):
            val = validate_finite_float(getattr(self, f.name), f.name)
            object.__setattr__(self, f.name, val)
        if self.power_damping_w > DAMPING_POWER_TOL_W:
            raise _z.ZvcfContractError("power_damping_w exceeds 1e-15 W")

    @property
    def total_mechanical_power_w(self) -> float:
        """Sum of all generalized mechanical power terms [W]."""
        return sum(float(getattr(self, f.name)) for f in fields(self))

    def validate_elastic_rate(self, du_dt_w: float) -> float:
        """Check ``|P_elastic + dU/dt| <= 1e-12 * max(1, |dU/dt|)``."""
        rate = validate_finite_float(du_dt_w, "du_dt_w")
        res = abs(self.power_elastic_w + rate)
        if res > ELASTIC_POWER_TOL * max(1.0, abs(rate)):
            raise _z.ZvcfContractError("elastic power violates -dU/dt")
        return res

    def validate_workless_constraint(self) -> float:
        """Check ``|P_constraint| <= 1e-12`` for ideal bilateral constraints."""
        res = abs(self.power_constraint_w)
        if res > WORKLESS_CONSTRAINT_TOL_W:
            raise _z.ZvcfContractError("workless constraint power exceeds 1e-12")
        return res


@dataclass(frozen=True)
class CoupledAccelerationLedger:
    """Canonical 7-term fixed-state generalized acceleration and power ledger."""

    time_s: float
    a_full: Array
    a_act: Array
    a_coriolis: Array
    a_gravity: Array
    a_shaft_elastic: Array
    a_shaft_damping: Array
    a_constraint: Array
    a_other: Array
    a_drift: Array
    a_zvcf_v2: Array
    a_ztcf_v1: Array
    a_zvbl_v1: Array
    power: PowerBalanceLedger
    contact_convention: ContactConvention
    hand_wrench_frame: HandWrenchFrame = HandWrenchFrame.WORLD_Z_UP
    wrench_convention: WrenchConvention = WrenchConvention.FORCE_ON_CLUB_BY_HANDS

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_s", validate_finite_float(self.time_s, "time_s"))
        if not (
            isinstance(self.power, PowerBalanceLedger)
            and isinstance(self.contact_convention, ContactConvention)
            and isinstance(self.hand_wrench_frame, HandWrenchFrame)
            and isinstance(self.wrench_convention, WrenchConvention)
        ):
            raise _z.ZvcfContractError("invalid power or convention metadata type")
        full = _frozen(self.a_full, "a_full")
        if full.ndim != 1 or full.size == 0:
            raise _z.ZvcfShapeMismatchError("a_full must be a non-empty 1-D vector")
        object.__setattr__(self, "a_full", full)
        for name in _VEC_KEYS[1:]:
            vec = _frozen(getattr(self, name), name, full.shape)
            object.__setattr__(self, name, vec)
        if self.normalized_closure_residual >= LEDGER_CLOSURE_RTOL:
            raise _z.ZvcfContractError("normalized closure residual >= 1e-10")
        _check_close(
            self.a_ztcf_v1 + self.a_zvcf_v2, full, AFFINE_SUPERPOSITION_TOL, "affine"
        )

    @property
    def normalized_closure_residual(self) -> float:
        """Normalized L2 residual of the 7-term acceleration sum vs ``a_full``."""
        total = np.sum([getattr(self, k) for k in LEDGER_ACCEL_KEYS], axis=0)
        return float(np.linalg.norm(total - self.a_full)) / max(
            1.0, float(np.linalg.norm(self.a_full))
        )

    @property
    def power_elastic_w(self) -> float:
        """Elastic strain-energy power ``-dU/dt`` [W]."""
        return self.power.power_elastic_w

    @property
    def power_damping_w(self) -> float:
        """Viscous damping dissipation power ``<= 0`` [W]."""
        return self.power.power_damping_w

    def to_schema_dict(self) -> dict[str, Any]:
        """Serialize to the ``fixed_state_ledger`` object of bundle schema v2."""
        return {
            "time_s": self.time_s,
            **{k: getattr(self, k).tolist() for k in _VEC_KEYS},
            **{f.name: float(getattr(self.power, f.name)) for f in fields(self.power)},
            "normalized_closure_residual": self.normalized_closure_residual,
        }
