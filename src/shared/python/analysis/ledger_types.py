"""Shared coupled acceleration ledger, power balance, and rollout schema types (#15824).

Implements the fixed-state ledger and bundle data contracts from Panel th_8192b541f815
and ADR-0062 in SI float64 under the ``z_up_rh`` coordinate frame.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.simulation_backends import zvcf_v2 as _z
from src.shared.python.simulation_backends.ztcf_zvcf import (
    DRIFT_LEDGER_KEYS,
    LEDGER_ACCEL_KEYS,
    LEDGER_DRIFT_KEY,
    LEDGER_TOTAL_KEY,
    ContactConvention,
    HandWrenchFrame,
    WrenchConvention,
)

Array = NDArray[np.float64]

SCHEMA_VERSION_V2 = "counterfactual_bundle/2.0.0"
COORDINATE_FRAME_Z_UP_RH = "z_up_rh"
UNITS_SI_FLOAT64 = "SI_float64"

MASS_SYMMETRY_TOL = 1e-12
MASS_CONDITION_MAX = 1e12
LEDGER_CLOSURE_RTOL = 1e-10
AFFINE_SUPERPOSITION_TOL = 1e-12
DAMPING_POWER_TOL_W = 1e-15
ELASTIC_POWER_TOL = 1e-12
WORKLESS_CONSTRAINT_TOL_W = 1e-12
ACTUATOR_SUPERPOSITION_TOL = 1e-13
RIGIDIFIED_PARITY_TOL = 1e-12

ROLLOUT_REQUIRED_KEYS: tuple[str, ...] = (
    "baseline",
    "ztcf_zero_torque",
    "single_joint_torque_removal",
    "gravity_off_copied_state",
    "gravity_off_earlier_start",
    "rigidified_shaft",
)

_LEDGER_VEC_KEYS: tuple[str, ...] = (
    LEDGER_TOTAL_KEY,
    *LEDGER_ACCEL_KEYS,
    LEDGER_DRIFT_KEY,
    "a_zvcf_v2",
    "a_ztcf_v1",
    "a_zvbl_v1",
)


__all__ = [
    "ACTUATOR_SUPERPOSITION_TOL",
    "AFFINE_SUPERPOSITION_TOL",
    "Array",
    "ContactConvention",
    "COORDINATE_FRAME_Z_UP_RH",
    "CounterfactualBundleV2",
    "CoupledAccelerationLedger",
    "DAMPING_POWER_TOL_W",
    "DRIFT_LEDGER_KEYS",
    "ELASTIC_POWER_TOL",
    "HandWrench",
    "HandWrenchFrame",
    "LEDGER_ACCEL_KEYS",
    "LEDGER_CLOSURE_RTOL",
    "LEDGER_DRIFT_KEY",
    "LEDGER_TOTAL_KEY",
    "MASS_CONDITION_MAX",
    "MASS_SYMMETRY_TOL",
    "PlayerRolloutMetrics",
    "PowerBalanceLedger",
    "RIGIDIFIED_PARITY_TOL",
    "RigidifiedShaftParity",
    "ROLLOUT_REQUIRED_KEYS",
    "RolloutTrajectory",
    "SCHEMA_VERSION_V2",
    "UNITS_SI_FLOAT64",
    "validate_finite_float",
    "validate_real_matrix",
    "validate_real_vector",
    "validate_spd_mass_matrix",
    "WORKLESS_CONSTRAINT_TOL_W",
    "WrenchConvention",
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
        for field_info in fields(self):
            val = validate_finite_float(getattr(self, field_info.name), field_info.name)
            object.__setattr__(self, field_info.name, val)
        if self.power_damping_w > DAMPING_POWER_TOL_W:
            raise _z.ZvcfContractError(
                f"power_damping_w={self.power_damping_w:.3e} exceeds 1e-15 W"
            )

    @property
    def total_mechanical_power_w(self) -> float:
        """Total instantaneous mechanical power sum [W]."""
        return sum(float(getattr(self, f.name)) for f in fields(self))

    def validate_elastic_rate(self, du_dt_w: float) -> float:
        """POST-LEDGER-02: check ``|P_elastic + dU/dt| <= 1e-12 * max(1, |dU/dt|)``."""
        rate = validate_finite_float(du_dt_w, "du_dt_w")
        res = abs(self.power_elastic_w + rate)
        if res > ELASTIC_POWER_TOL * max(1.0, abs(rate)):
            raise _z.ZvcfContractError(
                f"elastic power {self.power_elastic_w:.6e} violates -dU/dt={-rate:.6e}"
            )
        return res

    def validate_workless_constraint(self) -> float:
        """POST-LEDGER-02: check ``|P_constraint| <= 1e-12`` for ideal bilateral constraints."""
        res = abs(self.power_constraint_w)
        if res > WORKLESS_CONSTRAINT_TOL_W:
            raise _z.ZvcfContractError(
                f"workless constraint power residual {res:.3e} exceeds 1e-12 W"
            )
        return res


@dataclass(frozen=True)
class HandWrench:
    """Declared-frame 6-D hand wrench ``[fx, fy, fz, tx, ty, tz]`` [N, N*m]."""

    wrench_6d: Array
    hand_wrench_frame: HandWrenchFrame
    wrench_convention: WrenchConvention = WrenchConvention.FORCE_ON_CLUB_BY_HANDS
    w_lead_hand: Array | None = None
    w_trail_hand: Array | None = None
    regularisation_grip: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.hand_wrench_frame, HandWrenchFrame):
            raise _z.ZvcfContractError("hand_wrench_frame must be a HandWrenchFrame")
        if not isinstance(self.wrench_convention, WrenchConvention):
            raise _z.ZvcfContractError("wrench_convention must be a WrenchConvention")
        net = validate_real_vector(self.wrench_6d, "wrench_6d", 6)
        object.__setattr__(self, "wrench_6d", net)
        if (self.w_lead_hand is None) != (self.w_trail_hand is None):
            raise _z.ZvcfContractError(
                "w_lead_hand and w_trail_hand must both be provided or both None"
            )
        if self.w_lead_hand is not None and self.w_trail_hand is not None:
            lead = validate_real_vector(self.w_lead_hand, "w_lead_hand", 6)
            trail = validate_real_vector(self.w_trail_hand, "w_trail_hand", 6)
            object.__setattr__(self, "w_lead_hand", lead)
            object.__setattr__(self, "w_trail_hand", trail)
            err = float(np.max(np.abs((lead + trail) - net)))
            if err > 1e-12 * max(1.0, float(np.max(np.abs(net)))):
                raise _z.ZvcfContractError(
                    f"dual-hand wrench sum mismatch: max error {err:.3e}"
                )
        if self.regularisation_grip is not None:
            reg = validate_finite_float(self.regularisation_grip, "regularisation_grip")
            if reg < 0.0:
                raise _z.ZvcfContractError("regularisation_grip must be non-negative")
            object.__setattr__(self, "regularisation_grip", reg)

    @property
    def force_norm_n(self) -> float:
        """Euclidean norm of the 3-D grip force [N]."""
        return float(np.linalg.norm(self.wrench_6d[:3]))

    @property
    def torque_norm_nm(self) -> float:
        """Euclidean norm of the 3-D grip torque [N*m]."""
        return float(np.linalg.norm(self.wrench_6d[3:]))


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
    a_gravity_off: Array = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    a_gravity_only: Array = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    a_shaft_elastic_off: Array = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    a_shaft_elastic_only: Array = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    a_single_actuator_terms: Array = field(
        default_factory=lambda: np.empty((0, 0), dtype=np.float64)
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_s", validate_finite_float(self.time_s, "time_s"))
        if not (
            isinstance(self.power, PowerBalanceLedger)
            and isinstance(self.contact_convention, ContactConvention)
            and isinstance(self.hand_wrench_frame, HandWrenchFrame)
            and isinstance(self.wrench_convention, WrenchConvention)
        ):
            raise _z.ZvcfContractError("invalid power or convention metadata type")
        full = validate_real_vector(self.a_full, "a_full")
        n_v = full.shape[0]
        object.__setattr__(self, "a_full", full)
        for name in _LEDGER_VEC_KEYS[1:]:
            vec = validate_real_vector(getattr(self, name), name, n_v)
            object.__setattr__(self, name, vec)
        defaults: dict[str, Array] = {
            "a_gravity_off": full - self.a_gravity,
            "a_gravity_only": self.a_gravity,
            "a_shaft_elastic_off": full - self.a_shaft_elastic,
            "a_shaft_elastic_only": self.a_shaft_elastic,
        }
        for opt_name, fallback in defaults.items():
            opt_val = getattr(self, opt_name)
            arr = (
                fallback
                if isinstance(opt_val, np.ndarray) and opt_val.size == 0
                else opt_val
            )
            object.__setattr__(self, opt_name, validate_real_vector(arr, opt_name, n_v))
        raw_terms = self.a_single_actuator_terms
        if isinstance(raw_terms, np.ndarray) and raw_terms.size == 0:
            terms = validate_real_matrix(
                self.a_act.reshape(1, n_v), "a_single_actuator_terms"
            )
        else:
            terms = validate_real_matrix(raw_terms, "a_single_actuator_terms")
        if terms.shape[1] != n_v:
            raise _z.ZvcfShapeMismatchError(
                f"a_single_actuator_terms must have shape (n_u, {n_v}), got {terms.shape}"
            )
        object.__setattr__(self, "a_single_actuator_terms", terms)
        if self.normalized_closure_residual >= LEDGER_CLOSURE_RTOL:
            raise _z.ZvcfContractError(
                f"normalized closure residual {self.normalized_closure_residual:.3e} >= 1e-10"
            )
        affine_err = float(np.max(np.abs((self.a_ztcf_v1 + self.a_zvcf_v2) - full)))
        if affine_err > AFFINE_SUPERPOSITION_TOL * max(
            1.0, float(np.max(np.abs(full)))
        ):
            raise _z.ZvcfContractError(
                f"disjoint affine superposition violated: max error {affine_err:.3e}"
            )

    @property
    def normalized_closure_residual(self) -> float:
        """POST-LEDGER-01: normalized L2 residual of the 7-term sum vs ``a_full``."""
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
            **{k: getattr(self, k).tolist() for k in _LEDGER_VEC_KEYS},
            "a_single_actuator_terms": self.a_single_actuator_terms.tolist(),
            **{f.name: float(getattr(self.power, f.name)) for f in fields(self.power)},
            "normalized_closure_residual": self.normalized_closure_residual,
        }


@dataclass(frozen=True)
class PlayerRolloutMetrics:
    """Biomechanical and club-performance metrics computed identically per rollout."""

    impact_clubhead_speed_m_s: float
    impact_lead_deflection_m: float | None
    impact_toe_droop_m: float | None
    t_peak_elastic_power_s: float | None
    peak_elastic_power_w: float | None
    t_unloading_sign_change_s: float | None
    peak_hand_wrench_n: float
    peak_hand_torque_nm: float
    net_hand_work_j: float

    def __post_init__(self) -> None:
        speed = validate_finite_float(
            self.impact_clubhead_speed_m_s, "impact_clubhead_speed_m_s"
        )
        if speed < 0.0:
            raise _z.ZvcfContractError("impact_clubhead_speed_m_s must be non-negative")
        object.__setattr__(self, "impact_clubhead_speed_m_s", speed)
        for name in (
            "impact_lead_deflection_m",
            "impact_toe_droop_m",
            "t_peak_elastic_power_s",
            "peak_elastic_power_w",
            "t_unloading_sign_change_s",
        ):
            val = getattr(self, name)
            if val is not None:
                object.__setattr__(self, name, validate_finite_float(val, name))
        for name in ("peak_hand_wrench_n", "peak_hand_torque_nm"):
            val = validate_finite_float(getattr(self, name), name)
            if val < 0.0:
                raise _z.ZvcfContractError(f"{name} must be non-negative")
            object.__setattr__(self, name, val)
        object.__setattr__(
            self,
            "net_hand_work_j",
            validate_finite_float(self.net_hand_work_j, "net_hand_work_j"),
        )

    def to_schema_dict(self) -> dict[str, Any]:
        """Serialize to the ``player_metrics`` object of bundle schema v2."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class RigidifiedShaftParity:
    """Matched mass, inertia, and initial clubhead pose verification for rigidification."""

    mass_error_kg: float
    inertia_error_kgm2: float
    initial_pose_error_m: float

    def __post_init__(self) -> None:
        for name in ("mass_error_kg", "inertia_error_kgm2", "initial_pose_error_m"):
            val = validate_finite_float(getattr(self, name), name)
            if val < 0.0:
                raise _z.ZvcfContractError(f"{name} must be non-negative")
            object.__setattr__(self, name, val)

    def to_schema_dict(self) -> dict[str, Any]:
        """Serialize to the ``rigidified_shaft_parity`` object of bundle schema v2."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class RolloutTrajectory:
    """Deterministic forward-rollout trajectory with hand wrenches and player metrics."""

    time_s: Array
    q: Array
    qdot: Array
    u: Array
    hand_wrench_6d: Array
    player_metrics: PlayerRolloutMetrics
    switch_time_s: float | None = None
    initial_preload_j: float | None = None
    ablated_actuator_index: int | None = None

    def __post_init__(self) -> None:
        t = validate_real_vector(self.time_s, "time_s")
        n_steps = t.shape[0]
        q = validate_real_matrix(self.q, "q")
        qdot = validate_real_matrix(self.qdot, "qdot")
        u = validate_real_matrix(self.u, "u")
        w6 = validate_real_matrix(self.hand_wrench_6d, "hand_wrench_6d", (n_steps, 6))
        if q.shape[0] != n_steps or qdot.shape[0] != n_steps or u.shape[0] != n_steps:
            raise _z.ZvcfShapeMismatchError(
                "trajectory arrays must match time_s length"
            )
        if not isinstance(self.player_metrics, PlayerRolloutMetrics):
            raise _z.ZvcfContractError("player_metrics must be PlayerRolloutMetrics")
        object.__setattr__(self, "time_s", t)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "qdot", qdot)
        object.__setattr__(self, "u", u)
        object.__setattr__(self, "hand_wrench_6d", w6)
        if self.switch_time_s is not None:
            object.__setattr__(
                self,
                "switch_time_s",
                validate_finite_float(self.switch_time_s, "switch_time_s"),
            )
        if self.initial_preload_j is not None:
            object.__setattr__(
                self,
                "initial_preload_j",
                validate_finite_float(self.initial_preload_j, "initial_preload_j"),
            )
        if self.ablated_actuator_index is not None:
            if isinstance(self.ablated_actuator_index, bool) or not isinstance(
                self.ablated_actuator_index, int
            ):
                raise _z.ZvcfContractError("ablated_actuator_index must be an int")
            if self.ablated_actuator_index < 0:
                raise _z.ZvcfContractError("ablated_actuator_index must be >= 0")

    def to_schema_dict(self) -> dict[str, Any]:
        """Serialize to a ``rollout`` entry of bundle schema v2."""
        out: dict[str, Any] = {
            "time_s": self.time_s.tolist(),
            "q": self.q.tolist(),
            "qdot": self.qdot.tolist(),
            "u": self.u.tolist(),
            "hand_wrench_6d": self.hand_wrench_6d.tolist(),
            "player_metrics": self.player_metrics.to_schema_dict(),
        }
        if self.switch_time_s is not None:
            out["switch_time_s"] = self.switch_time_s
        if self.initial_preload_j is not None:
            out["initial_preload_j"] = self.initial_preload_j
        if self.ablated_actuator_index is not None:
            out["ablated_actuator_index"] = self.ablated_actuator_index
        return out


@dataclass(frozen=True)
class CounterfactualBundleV2:
    """Complete fixed-state ledger + 4 matched forward-rollout bundle (v2)."""

    contact_convention: ContactConvention
    hand_wrench_frame: HandWrenchFrame
    fixed_state_ledger: CoupledAccelerationLedger
    rollouts: Mapping[str, RolloutTrajectory]
    rigidified_shaft_parity: RigidifiedShaftParity
    wrench_convention: WrenchConvention = WrenchConvention.FORCE_ON_CLUB_BY_HANDS
    schema_version: str = SCHEMA_VERSION_V2
    coordinate_frame: str = COORDINATE_FRAME_Z_UP_RH
    units: str = UNITS_SI_FLOAT64

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION_V2:
            raise _z.ZvcfContractError(
                f"unsupported schema_version {self.schema_version!r}"
            )
        if self.coordinate_frame != COORDINATE_FRAME_Z_UP_RH:
            raise _z.ZvcfContractError("coordinate_frame must be 'z_up_rh'")
        if self.units != UNITS_SI_FLOAT64:
            raise _z.ZvcfContractError("units must be 'SI_float64'")
        if not isinstance(self.contact_convention, ContactConvention):
            raise _z.ZvcfContractError("invalid contact_convention")
        if not isinstance(self.hand_wrench_frame, HandWrenchFrame):
            raise _z.ZvcfContractError("invalid hand_wrench_frame")
        if not isinstance(self.wrench_convention, WrenchConvention):
            raise _z.ZvcfContractError("invalid wrench_convention")
        if not isinstance(self.fixed_state_ledger, CoupledAccelerationLedger):
            raise _z.ZvcfContractError("invalid fixed_state_ledger")
        if not isinstance(self.rigidified_shaft_parity, RigidifiedShaftParity):
            raise _z.ZvcfContractError("invalid rigidified_shaft_parity")
        if set(self.rollouts.keys()) != set(ROLLOUT_REQUIRED_KEYS):
            raise _z.ZvcfContractError(
                f"rollouts keys must equal {ROLLOUT_REQUIRED_KEYS}"
            )
        for key, traj in self.rollouts.items():
            if not isinstance(traj, RolloutTrajectory):
                raise _z.ZvcfContractError(f"rollout {key!r} must be RolloutTrajectory")
        object.__setattr__(self, "rollouts", dict(self.rollouts))
