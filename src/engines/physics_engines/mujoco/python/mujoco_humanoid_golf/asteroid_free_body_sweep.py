"""Run 1 of #16735 (#16736): asteroid free-body mass-ratio x force-line sweep.

Calculation reference (#16736): a zero-gravity, contact-free solid ellipsoid
(C-origin == COM, ``I = m * (a_j^2 + a_k^2) / 5``) is pushed by a constant
world-frame thrust ``F`` applied at the body-fixed lever arm ``r_off`` for
``t_burn``, then coasts torque-free. Self-similar scaling: mass ``eta * m_ref``
and radii ``eta^(1/3) * a_ref``, so ``|dv| ~ eta^-1`` and ``|omega| ~
eta^(-5/3)``. Verified fail-closed at any DbC level (``python -O`` safe):
linear impulse ``dP = F t_burn`` (1e-11 rel), angular impulse against the
trapezoid-in-``R(t)`` map of the generalized torque MuJoCo holds fixed per
RK4 step (1e-7 rel; measured residuals on #16736), zero constraint rows and
zero constraint/passive reaction, coast momentum drift (1e-12 rel to
``max(1, |L|)``), work-energy closure (1e-10 rel). Terminal reports are the
canonical #16739 records from
``src.shared.python.biomechanics.two_schema_reporting``
(``angular_speed_schema`` / ``energy_transfer_schema``, validated with
``validate_record``; body/world angular-velocity parity is the vector check
``verify_body_world_angular_frame_parity``). SI units, float64,
right-handed Z-up world frame. Reproduce:
``python -m pytest tests/unit/engines/mujoco/test_asteroid_free_body_sweep_16736.py``
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from src.shared.python.biomechanics.two_schema_reporting import (
    ANGULAR_SPEED_SCHEMA_ID,
    ENERGY_TRANSFER_SCHEMA_ID,
    SCHEMA_VERSION,
    TwoSchemaContractError,
    validate_record,
    verify_body_world_angular_frame_parity,
)
from src.shared.python.contracts import InvariantError, PreconditionError

COORDINATE_FRAME = "z_up_rh"
UNITS = "SI"
MAX_DT_S = 0.01
MIN_BURN_STEPS = 5
_GRID_RTOL = 1e-9
_IMPULSE_RTOL = 1e-11
_ANGULAR_IMPULSE_RTOL = 1e-7  # trapezoid in R(t): O(dt^2) global error
_COAST_TOL = 1e-12
_FRAME_NORM_TOL = 1e-12
_WORK_ENERGY_RTOL = 1e-10


class AsteroidSweepError(PreconditionError):
    """A sweep input violates a physical precondition (DBC-16736-PRE-02)."""


class AsteroidBooleanCoercionError(AsteroidSweepError):
    """A bool / ``np.bool_`` was passed where a float is required."""


class AsteroidNonFiniteError(AsteroidSweepError):
    """A NaN or +/-inf was passed where a finite float is required."""


class AsteroidConservationError(InvariantError):
    """A momentum, reaction or energy balance failed (INV-01..03, POST-01)."""


@dataclass(frozen=True)
class AsteroidEnergyReport:
    """#16739 terminal report: canonical records plus frame-invariant scalars."""

    angular_speed_record: dict[str, Any]
    energy_transfer_record: dict[str, Any]
    frame_parity_residual_radps: float
    coordinate_frame: str
    units: str
    omega_body_norm_radps: float
    omega_world_norm_radps: float
    t_trans_j: float
    t_rot_j: float
    t_total_j: float
    rotational_energy_share: float
    work_applied_j: float
    work_energy_residual_j: float


@dataclass(frozen=True)
class AsteroidSweepPoint:
    """Result of one burn + coast rollout at a (mass ratio, offset) point."""

    mass_ratio: float
    force_line_offset_m: np.ndarray
    delta_linear_momentum_kg_mps: np.ndarray
    delta_angular_momentum_nms: np.ndarray
    expected_angular_impulse_nms: np.ndarray
    coast_linear_momentum_drift_kg_mps: float
    coast_angular_momentum_drift_nms: float
    max_external_reaction_norm: float
    final_com_speed_mps: float
    final_angular_speed_radps: float
    report: AsteroidEnergyReport


@dataclass(frozen=True)
class AsteroidSweepSummary:
    """Cartesian sweep over mass ratios x force-line offsets."""

    points: tuple[AsteroidSweepPoint, ...]


@dataclass(frozen=True)
class _Snapshot:
    """Momentum/velocity state of the asteroid at one instant (world frame)."""

    linear_momentum: np.ndarray
    angular_momentum: np.ndarray
    com_velocity: np.ndarray
    omega_body: np.ndarray
    omega_world: np.ndarray
    rotation_world_from_body: np.ndarray


def _reject_bool_and_nonfinite(name: str, value: Any) -> np.ndarray:
    """DBC-16736-PRE-01: inspect raw input *before* float64 coercion."""
    raw = value if isinstance(value, np.ndarray) else np.asarray(value, dtype=object)
    if raw.dtype == np.bool_ or any(
        isinstance(item, bool | np.bool_) for item in raw.ravel().tolist()
    ):
        raise AsteroidBooleanCoercionError(f"{name} must not be boolean", value)
    try:
        arr = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise AsteroidSweepError(f"{name} must be numeric", value) from exc
    if not np.all(np.isfinite(arr)):
        raise AsteroidNonFiniteError(f"{name} must be finite", value)
    return arr


def _coerce(name: str, value: Any, shape: tuple[int, ...]) -> np.ndarray:
    arr = _reject_bool_and_nonfinite(name, value)
    _require(arr.shape == shape, f"{name} must have shape {shape}", value)
    return arr


def _require(condition: bool, message: str, value: Any = None) -> None:
    if not condition:
        raise AsteroidSweepError(message, value)


def _check(condition: bool, message: str, value: Any = None) -> None:
    if not condition:
        raise AsteroidConservationError(message, value)


def _step_count(duration_s: float, dt_s: float, name: str) -> int:
    steps = round(duration_s / dt_s)
    off_grid = abs(steps * dt_s - duration_s) > _GRID_RTOL * max(duration_s, dt_s)
    _require(not off_grid, f"{name} must be a multiple of dt_s", duration_s)
    return steps


def build_free_body_asteroid_xml(
    mass_kg: float, radii_m: np.ndarray, dt_s: float
) -> str:
    """Zero-gravity, contact-free, undamped free-body ellipsoid MJCF.

    DBC-16736-PRE-03: fail closed on bool/non-finite inputs, non-positive
    mass or radii, wrong radii shape, and ``dt_s`` outside ``(0, MAX_DT_S]``.
    """
    mass = float(_coerce("mass_kg", mass_kg, ()))
    radii = _coerce("radii_m", radii_m, (3,))
    dt = float(_coerce("dt_s", dt_s, ()))
    _require(mass > 0.0, "mass_kg must be > 0", mass_kg)
    _require(bool(np.all(radii > 0.0)), "radii_m must be > 0", radii_m)
    _require(0.0 < dt <= MAX_DT_S, f"dt_s must be in (0, {MAX_DT_S}]", dt_s)
    sq = np.square(radii)  # solid ellipsoid: I_xx = m (a_y^2 + a_z^2) / 5
    inertia = 0.2 * mass * np.array([sq[1] + sq[2], sq[0] + sq[2], sq[0] + sq[1]])
    fmt = " ".join
    return f"""
<mujoco model="asteroid_16736">
  <option timestep="{dt!r}" gravity="0 0 0" integrator="RK4"
          density="0" viscosity="0"/>
  <worldbody>
    <body name="asteroid" pos="0 0 0">
      <joint name="free" type="free" damping="0" armature="0"/>
      <inertial pos="0 0 0" mass="{mass!r}"
                diaginertia="{fmt(repr(float(i)) for i in inertia)}"/>
      <geom type="ellipsoid" size="{fmt(repr(float(r)) for r in radii)}"
            contype="0" conaffinity="0" mass="0"/>
    </body>
  </worldbody>
</mujoco>
"""


def _snapshot(model: mujoco.MjModel, data: mujoco.MjData, bid: int = 1) -> _Snapshot:
    """World-frame P and L about the COM (body origin == COM, iquat == 1)."""
    mujoco.mj_kinematics(model, data)
    rot = data.xmat[bid].reshape(3, 3).copy()
    com_velocity = data.qvel[0:3].copy()
    omega_body = data.qvel[3:6].copy()
    inertia = model.body_inertia[bid]
    return _Snapshot(
        linear_momentum=model.body_mass[bid] * com_velocity,
        angular_momentum=rot @ (inertia * omega_body),
        com_velocity=com_velocity,
        omega_body=omega_body,
        omega_world=rot @ omega_body,
        rotation_world_from_body=rot,
    )


def _reaction_norm(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """DBC-16736-INV-01: no constraint rows and zero reaction/passive force."""
    _check(model.neq == 0 and data.nefc == 0, "constraint rows present", data.nefc)
    return float(np.max(np.abs(np.r_[data.qfrc_constraint, data.qfrc_passive])))


@dataclass
class _Rollout:
    """Mutable accumulators for one burn + coast integration."""

    angular_impulse: np.ndarray
    work: float = 0.0
    max_reaction: float = 0.0


def _advance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    force_w: np.ndarray,
    offset_b: np.ndarray,
    acc: _Rollout,
) -> None:
    """One RK4 step with ``force_w`` at body point ``offset_b`` (0 => coast)."""
    mujoco.mj_forward(model, data)
    rot_before = data.xmat[1].reshape(3, 3).copy()
    qvel_before = data.qvel.copy()
    data.qfrc_applied[:] = 0.0
    point_w = data.xipos[1] + rot_before @ offset_b
    mujoco.mj_applyFT(model, data, force_w, np.zeros(3), point_w, 1, data.qfrc_applied)
    applied = data.qfrc_applied.copy()
    mujoco.mj_step(model, data)
    acc.max_reaction = max(acc.max_reaction, _reaction_norm(model, data))
    mujoco.mj_kinematics(model, data)
    # MuJoCo holds the body-frame torque fixed over the step; map it to the
    # world frame with the trapezoid of R(t) so the closure is O(dt^3).
    rot_mean = 0.5 * (rot_before + data.xmat[1].reshape(3, 3))
    acc.angular_impulse += rot_mean @ applied[3:6] * model.opt.timestep
    # Generalized power qfrc . qvel, trapezoid over the step.
    acc.work += 0.5 * model.opt.timestep * applied @ (qvel_before + data.qvel)


def _energy_report(
    model: mujoco.MjModel, final: _Snapshot, acc: _Rollout, peak_time_s: float
) -> AsteroidEnergyReport:
    """DBC-16736-POST-01: canonical #16739 records, vector frame parity, closure."""
    t_trans = 0.5 * float(model.body_mass[1] * final.com_velocity @ final.com_velocity)
    t_rot = 0.5 * float(final.omega_body @ (model.body_inertia[1] * final.omega_body))
    t_total = t_trans + t_rot
    residual = abs(t_total - acc.work)
    w_body = float(np.linalg.norm(final.omega_body))
    w_world = float(np.linalg.norm(final.omega_world))
    closure_tol_j = _WORK_ENERGY_RTOL * max(1.0, t_total)
    _check(t_trans >= 0.0 and t_rot >= 0.0, "negative kinetic energy")
    _check(residual <= closure_tol_j, "work-energy", residual)
    try:
        parity = verify_body_world_angular_frame_parity(
            omega_body=final.omega_body,
            omega_world=final.omega_world,
            r_world_from_body=final.rotation_world_from_body,
            atol=_FRAME_NORM_TOL,
        )
        angular_record = validate_record(
            ANGULAR_SPEED_SCHEMA_ID,
            {
                "schema_id": ANGULAR_SPEED_SCHEMA_ID,
                "schema_version": SCHEMA_VERSION,
                "segment": "asteroid",
                "rate_kind": "absolute",
                "quantity": "norm",
                "frame": COORDINATE_FRAME,
                "axis": None,
                "peak_value_rad_s": w_world,
                "peak_time_s": float(peak_time_s),
                "time_origin": "burn_start_s_0",
                "filtering": "none_declared",
            },
        )
        energy_record = validate_record(
            ENERGY_TRANSFER_SCHEMA_ID,
            {
                "schema_id": ENERGY_TRANSFER_SCHEMA_ID,
                "schema_version": SCHEMA_VERSION,
                "source_segment": "external_thrust_world",
                "target_segment": "asteroid",
                "system_boundary": "asteroid_free_body_16736",
                "interface_work_j": 0.0,
                "source_energy_change_j": 0.0,
                "target_energy_change_j": t_total,
                "external_work_on_source_j": 0.0,
                "external_work_on_target_j": acc.work,
                "method": "segment_energy_balance",
                "closure_tolerance_j": closure_tol_j,
            },
        )
    except TwoSchemaContractError as exc:
        raise AsteroidConservationError(str(exc), residual) from exc
    return AsteroidEnergyReport(
        angular_speed_record=angular_record,
        energy_transfer_record=energy_record,
        frame_parity_residual_radps=float(parity),
        coordinate_frame=COORDINATE_FRAME,
        units=UNITS,
        omega_body_norm_radps=w_body,
        omega_world_norm_radps=w_world,
        t_trans_j=t_trans,
        t_rot_j=t_rot,
        t_total_j=t_total,
        rotational_energy_share=t_rot / t_total if t_total > 0.0 else 0.0,
        work_applied_j=acc.work,
        work_energy_residual_j=residual,
    )


def _check_close(
    actual: np.ndarray, expected: np.ndarray, rtol: float, what: str
) -> float:
    """``|actual - expected| <= rtol * max(1, |actual|)``; returns the error norm."""
    err = float(np.linalg.norm(actual - expected))
    _check(err <= rtol * max(1.0, float(np.linalg.norm(actual))), what, err)
    return err


def _coast(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    burn_end: _Snapshot,
    acc: _Rollout,
    steps: int,
) -> tuple[float, float]:
    """Torque-free coast; DBC-16736-INV-02/03 momentum drift bounds."""
    p0, l0 = burn_end.linear_momentum, burn_end.angular_momentum
    dp = dl = 0.0
    for _ in range(steps):
        _advance(model, data, np.zeros(3), np.zeros(3), acc)
        state = _snapshot(model, data)
        dp = max(dp, _check_close(state.linear_momentum, p0, _COAST_TOL, "coast dP"))
        dl = max(dl, _check_close(state.angular_momentum, l0, _COAST_TOL, "coast dL"))
    return dp, dl


def _validated_point_inputs(raw: dict[str, Any]) -> dict[str, Any]:
    """DBC-16736-PRE-01/02 for a single rollout; returns coerced float64 inputs."""
    eta = float(_coerce("mass_ratio", raw["mass_ratio"], ()))
    offset = _coerce("force_line_offset_m", raw["force_line_offset_m"], (3,))
    force = _coerce("thrust_force_world_n", raw["thrust_force_world_n"], (3,))
    burn = float(_coerce("burn_duration_s", raw["burn_duration_s"], ()))
    coast = float(_coerce("coast_duration_s", raw["coast_duration_s"], ()))
    dt = float(_coerce("dt_s", raw["dt_s"], ()))
    m_ref = float(_coerce("ref_mass_kg", raw["ref_mass_kg"], ()))
    radii = _coerce("ref_radii_m", raw["ref_radii_m"], (3,))
    _require(eta > 0.0, "mass_ratio must be > 0", eta)
    _require(m_ref > 0.0, "ref_mass_kg must be > 0", m_ref)
    _require(0.0 < dt <= MAX_DT_S, f"dt_s must be in (0, {MAX_DT_S}]", dt)
    _require(burn >= MIN_BURN_STEPS * dt, "burn_duration_s must be >= 5 dt_s", burn)
    _require(coast >= 0.0, "coast_duration_s must be >= 0", coast)
    _require(bool(np.all(radii > 0.0)), "ref_radii_m must be > 0", radii)
    _require(float(np.linalg.norm(force)) > 0.0, "thrust must be non-zero", force)
    burn_steps = _step_count(burn, dt, "burn_duration_s")
    coast_steps = _step_count(coast, dt, "coast_duration_s")
    p = {"eta": eta, "offset": offset, "force": force, "dt": dt, "mass": eta * m_ref}
    return p | {
        "burn_steps": burn_steps,
        "coast_steps": coast_steps,
        "radii": np.cbrt(eta) * radii,
    }


def run_asteroid_free_body_point(
    *,
    mass_ratio: float,
    force_line_offset_m: Any,
    thrust_force_world_n: Any,
    burn_duration_s: float,
    coast_duration_s: float,
    dt_s: float,
    ref_mass_kg: float,
    ref_radii_m: Any,
) -> AsteroidSweepPoint:
    """Burn ``F`` at body lever arm ``r_off`` then coast; verify all balances."""
    p = _validated_point_inputs(dict(locals()))  # kw-only args, nothing else
    model = mujoco.MjModel.from_xml_string(
        build_free_body_asteroid_xml(p["mass"], p["radii"], p["dt"])
    )
    data = mujoco.MjData(model)
    acc = _Rollout(angular_impulse=np.zeros(3))
    start = _snapshot(model, data)
    for _ in range(p["burn_steps"]):
        _advance(model, data, p["force"], p["offset"], acc)
    burn_end = _snapshot(model, data)
    d_p = burn_end.linear_momentum - start.linear_momentum
    d_l = burn_end.angular_momentum - start.angular_momentum
    impulse = p["force"] * (p["burn_steps"] * p["dt"])
    _check_close(d_p, impulse, _IMPULSE_RTOL, "linear impulse closure")
    _check_close(d_l, acc.angular_impulse, _ANGULAR_IMPULSE_RTOL, "angular impulse")
    p_drift, l_drift = _coast(model, data, burn_end, acc, p["coast_steps"])
    _check(acc.max_reaction == 0.0, "non-zero external reaction", acc.max_reaction)
    final = _snapshot(model, data)
    return AsteroidSweepPoint(
        mass_ratio=p["eta"],
        force_line_offset_m=p["offset"],
        delta_linear_momentum_kg_mps=d_p,
        delta_angular_momentum_nms=d_l,
        expected_angular_impulse_nms=acc.angular_impulse.copy(),
        coast_linear_momentum_drift_kg_mps=p_drift,
        coast_angular_momentum_drift_nms=l_drift,
        max_external_reaction_norm=acc.max_reaction,
        final_com_speed_mps=float(np.linalg.norm(final.com_velocity)),
        final_angular_speed_radps=float(np.linalg.norm(final.omega_world)),
        report=_energy_report(
            model, final, acc, (p["burn_steps"] + p["coast_steps"]) * p["dt"]
        ),
    )


def run_asteroid_mass_offset_sweep(
    *,
    mass_ratios: Sequence[float],
    force_line_offsets_m: Sequence[Any],
    **point_kwargs: Any,
) -> AsteroidSweepSummary:
    """Cartesian sweep ``mass_ratios x force_line_offsets_m`` of single rollouts."""
    _require(len(mass_ratios) > 0, "mass_ratios must be non-empty")
    _require(len(force_line_offsets_m) > 0, "force_line_offsets_m must be non-empty")
    points = tuple(
        run_asteroid_free_body_point(
            mass_ratio=eta, force_line_offset_m=offset, **point_kwargs
        )
        for eta in mass_ratios
        for offset in force_line_offsets_m
    )
    return AsteroidSweepSummary(points=points)
