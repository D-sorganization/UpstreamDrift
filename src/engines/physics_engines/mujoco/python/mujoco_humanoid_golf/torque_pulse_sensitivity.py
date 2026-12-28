"""Paired centered torque-pulse sensitivity S_j (#17551, Slice 4).

``counterfactuals`` owns baseline restoration (``BaselineSnapshot``) for the
perturbation analyzer. Impact time is recomputed per rollout as the club
body crossing the ball plane; missing impact / contact-switch are typed
statuses, never NaN.

Units: pulses are joint torque in N m (N on a slide joint), speeds are the
linear speed of the club body origin in m/s, so S_j is in m/s per N m for the
declared pulse width.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

import mujoco
import numpy as np

from src.shared.python.engine_core.mujoco_compat import require_strict_float64_vector

SENSITIVITY_SCALE_FLOOR = 1e-6
"""Sensitivities below this (m/s per N m) count as zero when comparing two."""

_FORCE_MATCH_RTOL = 1e-9  # rounding allowed before a pulse counts as clipped


def _num(name: str, v: object) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise TypeError(f"{name} must be real, got {type(v).__name__}")
    if not np.isfinite(float(v)):
        raise ValueError(f"{name} must be finite")
    return float(v)


class SensitivityStatus(Enum):
    OK = "ok"
    MISSING_IMPACT = "missing_impact"
    CONTACT_SWITCH_EXCLUDED = "contact_switch_excluded"
    NONFINITE_RESULT = "nonfinite_result"
    NO_AVAILABLE_MARGIN = "no_available_margin"


class PulseControlMode(Enum):
    OPEN_LOOP_REPLAY = "open_loop_replay"
    TRACKING_CONTROL = "tracking_control"


class MarginMode(Enum):
    """How a pulse meets the actuator limits the model enforces.

    ``FULL_CAPACITY`` requires the whole pulse and refuses a clipped one.
    ``AVAILABLE_MARGIN`` accepts what the limits leave beside the baseline
    torque, and S_j is divided by the torque actually delivered.
    """

    FULL_CAPACITY = "full_capacity"
    AVAILABLE_MARGIN = "available_margin"


class MissingImpactPolicy(Enum):
    FLAG = "flag"
    RAISE = "raise"


@dataclass(frozen=True)
class PulseThresholds:
    convergence_tolerance: float
    preregistration_commit: str

    def __post_init__(self) -> None:
        tol = _num("convergence_tolerance", self.convergence_tolerance)
        if tol <= 0:
            raise ValueError("convergence_tolerance must be > 0")
        if (
            not isinstance(self.preregistration_commit, str)
            or not self.preregistration_commit.strip()
        ):
            raise ValueError("preregistration_commit must be non-empty")
        object.__setattr__(self, "convergence_tolerance", tol)


PRESET_PULSE_THRESHOLDS = PulseThresholds(0.05, "17551-preregistration-preset")


def load_pulse_thresholds(path: str | Path, *, expected_sha256: str) -> PulseThresholds:
    """Load thresholds JSON; fail closed on digest mismatch."""
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError("expected_sha256 must be a 64-char hex digest")
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256.lower():
        raise ValueError("thresholds digest mismatch")
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("thresholds file must contain a JSON object")
    tol = payload.get("convergence_tolerance")
    commit = payload.get("preregistration_commit")
    return PulseThresholds(tol, commit)  # type: ignore[arg-type]  # validated in __post_init__


@dataclass(frozen=True)
class PulseProtocol:
    joint_index: int
    pulse_time: float
    pulse_width: float
    pulse_amplitude: float
    control_mode: PulseControlMode
    margin_mode: MarginMode
    thresholds: PulseThresholds

    def __post_init__(self) -> None:
        if isinstance(self.joint_index, bool) or not isinstance(self.joint_index, int):
            raise TypeError("joint_index must be an int")
        if self.joint_index < 0:
            raise ValueError("joint_index must be >= 0")
        t, w, a = (
            _num(n, v)
            for n, v in (
                ("pulse_time", self.pulse_time),
                ("pulse_width", self.pulse_width),
                ("pulse_amplitude", self.pulse_amplitude),
            )
        )
        if t < 0 or w <= 0 or a < 0:
            raise ValueError("require pulse_time>=0, pulse_width>0, pulse_amplitude>=0")
        if not isinstance(self.control_mode, PulseControlMode):
            raise TypeError("control_mode must be a PulseControlMode")
        if not isinstance(self.margin_mode, MarginMode):
            raise TypeError("margin_mode must be a MarginMode")
        if not isinstance(self.thresholds, PulseThresholds):
            raise TypeError("thresholds must be a PulseThresholds")
        object.__setattr__(self, "pulse_time", t)
        object.__setattr__(self, "pulse_width", w)
        object.__setattr__(self, "pulse_amplitude", a)

    @property
    def convergence_tolerance(self) -> float:
        """Return the convergence tolerance declared in ``self.thresholds``."""
        return self.thresholds.convergence_tolerance


@dataclass(frozen=True)
class PulseRolloutOutcome:
    status: SensitivityStatus
    impact_time: float | None
    club_speed_at_impact: float | None
    contact_switch: bool
    applied_pulse: float | None = None  # delivered torque; None means as commanded

    def __post_init__(self) -> None:
        if not isinstance(self.status, SensitivityStatus):
            raise TypeError("status must be a SensitivityStatus")
        if not isinstance(self.contact_switch, bool):
            raise TypeError("contact_switch must be a bool")
        if self.applied_pulse is not None:
            _num("applied_pulse", self.applied_pulse)
        if self.status is SensitivityStatus.OK:
            if _num("club_speed_at_impact", self.club_speed_at_impact) < 0:
                raise ValueError("club_speed_at_impact must be >= 0")
            if _num("impact_time", self.impact_time) < 0:
                raise ValueError("impact_time must be >= 0")
        elif self.status is SensitivityStatus.MISSING_IMPACT and (
            self.impact_time is not None or self.club_speed_at_impact is not None
        ):
            raise ValueError("MISSING_IMPACT carries no impact values")


@dataclass(frozen=True)
class SensitivityResult:
    protocol: PulseProtocol
    execution_order: str
    plus: PulseRolloutOutcome
    minus: PulseRolloutOutcome
    status: SensitivityStatus
    sensitivity: float | None
    converged: bool | None = None

    def is_converged_against(self, other: SensitivityResult) -> bool:
        """Return whether both sensitivities agree within the relative tolerance."""
        if not isinstance(other, SensitivityResult):
            raise TypeError("other must be a SensitivityResult")
        if self.sensitivity is None or other.sensitivity is None:
            return False
        tol = self.protocol.convergence_tolerance
        return abs(self.sensitivity - other.sensitivity) <= tol * max(
            SENSITIVITY_SCALE_FLOOR, abs(self.sensitivity), abs(other.sensitivity)
        )


@dataclass
class BaselineSnapshot:
    """Baseline state copy; ``restore`` is the single restoration seam."""

    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    time: float
    act: np.ndarray

    @classmethod
    def capture(cls, data: mujoco.MjData) -> BaselineSnapshot:
        """Copy the state, controls, activations and time from ``data``."""
        if data is None:
            raise TypeError("data must be an MjData")
        return cls(
            np.array(data.qpos, float, copy=True),
            np.array(data.qvel, float, copy=True),
            np.array(data.ctrl, float, copy=True),
            _num("time", float(data.time)),
            np.array(data.act, float, copy=True),
        )

    def restore(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Restore this snapshot into ``data`` and recompute forward kinematics."""
        if model is None or data is None:
            raise TypeError("model and data are required")
        data.qpos[:], data.qvel[:], data.ctrl[:], data.time = (
            self.qpos,
            self.qvel,
            self.ctrl,
            self.time,
        )
        data.act[:] = self.act
        mujoco.mj_forward(model, data)


RolloutFn = Callable[[float], PulseRolloutOutcome]


def paired_centered_sensitivity(
    *,
    rollout: RolloutFn,
    protocol: PulseProtocol,
    execution_order: str = "plus_first",
    reset_state: Callable[[], None] | None = None,
    missing_impact_policy: MissingImpactPolicy = MissingImpactPolicy.FLAG,
    real_swing: bool = False,
    require_preregistration_ancestor: Callable[[str], bool] | None = None,
) -> SensitivityResult:
    """S_j = (v+ - v-) / (u+ - u-); reset before each rollout (order-invariant).

    ``u+`` and ``u-`` are the delivered pulses, ``+a`` and ``-a`` unless a
    rollout reports otherwise. A side that a limit removes leaves a one-sided
    difference; with both sides removed the status is ``NO_AVAILABLE_MARGIN``.
    """
    if not callable(rollout):
        raise TypeError("rollout must be callable")
    if not isinstance(protocol, PulseProtocol):
        raise TypeError("protocol must be a PulseProtocol")
    if execution_order not in ("plus_first", "minus_first"):
        raise ValueError(f"unknown execution_order {execution_order!r}")
    if reset_state is not None and not callable(reset_state):
        raise TypeError("reset_state must be callable or None")
    if not isinstance(missing_impact_policy, MissingImpactPolicy):
        raise TypeError("missing_impact_policy must be a MissingImpactPolicy")
    if not isinstance(real_swing, bool):
        raise TypeError("real_swing must be a bool")
    if real_swing:
        if not callable(require_preregistration_ancestor):
            raise ValueError("preregistration ancestor check required for real swings")
        commit = protocol.thresholds.preregistration_commit
        if require_preregistration_ancestor(commit) is not True:
            raise ValueError(f"preregistration ancestor check failed for {commit!r}")
    amp = protocol.pulse_amplitude
    signs = (1.0, -1.0) if execution_order == "plus_first" else (-1.0, 1.0)
    got: dict[float, PulseRolloutOutcome] = {}
    for s in signs:
        if reset_state is not None:
            reset_state()
        out = rollout(s * amp)
        if not isinstance(out, PulseRolloutOutcome):
            raise TypeError("rollout must return a PulseRolloutOutcome")
        got[s] = out
    plus, minus = got[1.0], got[-1.0]

    def done(status: SensitivityStatus, sens: float | None) -> SensitivityResult:
        return SensitivityResult(protocol, execution_order, plus, minus, status, sens)

    if plus.contact_switch or minus.contact_switch:
        return done(SensitivityStatus.CONTACT_SWITCH_EXCLUDED, None)
    if SensitivityStatus.MISSING_IMPACT in (plus.status, minus.status):
        if missing_impact_policy is MissingImpactPolicy.RAISE:
            raise RuntimeError(
                "missing_impact: a paired rollout never crossed the ball plane"
            )
        return done(SensitivityStatus.MISSING_IMPACT, None)
    if (
        plus.status is not SensitivityStatus.OK
        or minus.status is not SensitivityStatus.OK
    ):
        return done(SensitivityStatus.NONFINITE_RESULT, None)
    plus_speed = plus.club_speed_at_impact
    minus_speed = minus.club_speed_at_impact
    if plus_speed is None or minus_speed is None:  # unreachable after OK check
        return done(SensitivityStatus.NONFINITE_RESULT, None)
    span = (amp if plus.applied_pulse is None else plus.applied_pulse) - (
        -amp if minus.applied_pulse is None else minus.applied_pulse
    )
    if amp > 0 and span <= amp * _FORCE_MATCH_RTOL:
        return done(SensitivityStatus.NO_AVAILABLE_MARGIN, None)
    sens = 0.0 if amp == 0 else (plus_speed - minus_speed) / span
    return (
        done(SensitivityStatus.OK, float(sens))
        if np.isfinite(sens)
        else done(SensitivityStatus.NONFINITE_RESULT, None)
    )


@dataclass(frozen=True)
class ImpactPlaneSpec:
    """Ball-plane impact crossing specification for MuJoCo paired rollouts."""

    club_body_name: str
    ball_plane_axis: int
    ball_plane_position: float
    horizon: float

    def __post_init__(self) -> None:
        """Validate body name, plane axis, plane position, and rollout horizon."""
        if not isinstance(self.club_body_name, str) or not self.club_body_name:
            raise TypeError("club_body_name must be a non-empty string")
        if (
            isinstance(self.ball_plane_axis, bool)
            or not isinstance(self.ball_plane_axis, int)
            or self.ball_plane_axis not in (0, 1, 2)
        ):
            raise ValueError("ball_plane_axis must be an int in {0,1,2}")
        plane = _num("ball_plane_position", self.ball_plane_position)
        horizon_s = _num("horizon", self.horizon)
        if horizon_s <= 0:
            raise ValueError("horizon must be > 0")
        object.__setattr__(self, "ball_plane_position", plane)
        object.__setattr__(self, "horizon", horizon_s)


def _validate_mujoco_sensitivity_inputs(
    model: mujoco.MjModel,
    protocol: PulseProtocol,
    impact_plane: ImpactPlaneSpec,
) -> int:
    """Validate MuJoCo paired-rollout inputs and resolve the club body id."""
    if not isinstance(model, mujoco.MjModel):
        raise TypeError("model must be a mujoco.MjModel")
    if not isinstance(protocol, PulseProtocol):
        raise TypeError("protocol must be a PulseProtocol")
    if not isinstance(impact_plane, ImpactPlaneSpec):
        raise TypeError("impact_plane must be an ImpactPlaneSpec")
    if protocol.control_mode is not PulseControlMode.OPEN_LOOP_REPLAY:
        raise ValueError(
            "only OPEN_LOOP_REPLAY pulse rollouts are supported; declare OPEN_LOOP_REPLAY"
        )
    if protocol.joint_index >= model.nu:
        raise ValueError("joint_index must be < model.nu")
    body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, impact_plane.club_body_name
    )
    if body_id < 0:
        raise ValueError(f"club body {impact_plane.club_body_name!r} not found")
    return body_id


class _JointTorqueActuator:
    """Converts joint torque to control for one torque motor at the baseline."""

    def __init__(
        self, model: mujoco.MjModel, baseline: BaselineSnapshot, index: int
    ) -> None:
        joint = int(model.actuator_trnid[index][0])
        gain = float(model.actuator_gear[index][0] * model.actuator_gainprm[index][0])
        if (
            model.actuator_trntype[index] != mujoco.mjtTrn.mjTRN_JOINT
            or model.jnt_type[joint]
            not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
            or model.actuator_dyntype[index] != mujoco.mjtDyn.mjDYN_NONE
            or model.actuator_gaintype[index] != mujoco.mjtGain.mjGAIN_FIXED
            or model.actuator_biastype[index] != mujoco.mjtBias.mjBIAS_NONE
            or gain == 0.0
        ):
            raise ValueError(
                f"actuator {index} is not a torque motor on a hinge or slide joint"
            )
        self._model, self._baseline, self._index = model, baseline, index
        self._gain, self._dof = gain, int(model.jnt_dofadr[joint])
        self._own, self._joint = self._torques(float(baseline.ctrl[index]))

    def _torques(self, ctrl: float) -> tuple[float, float]:
        """Return this motor's torque and the joint total after every limit."""
        data = mujoco.MjData(self._model)
        self._baseline.restore(self._model, data)
        data.ctrl[self._index] = ctrl
        mujoco.mj_fwdActuation(self._model, data)
        own = data.actuator_force[self._index] * self._model.actuator_gear[self._index]
        return float(own[0]), float(data.qfrc_actuator[self._dof])

    def deliverable(self, pulse: float) -> float:
        """Return how much of ``pulse`` the model's force limits let through."""
        ctrl = (self._own + pulse) / self._gain
        got = self._torques(ctrl)[1] - self._joint
        return pulse if np.isclose(got, pulse, rtol=_FORCE_MATCH_RTOL) else got

    def ctrl_for(self, pulse: float) -> float:
        """Return the control that adds a deliverable ``pulse`` to the baseline."""
        return (self._own + pulse) / self._gain


def _pulse_overlap(protocol: PulseProtocol, start: float, step: float) -> float:
    """Fraction of ``[start, start + step]`` inside the pulse window.

    Scaling the boundary steps keeps the impulse equal to amplitude times
    width whatever the time step, even for a pulse shorter than one step.
    """
    end = min(start + step, protocol.pulse_time + protocol.pulse_width)
    return max(0.0, end - max(start, protocol.pulse_time)) / step


class _ClubKinematics:
    """Position across the ball plane and speed of the club origin."""

    def __init__(
        self, model: mujoco.MjModel, body_id: int, plane: ImpactPlaneSpec
    ) -> None:
        self._model, self._body, self._plane = model, body_id, plane

    def sample(self, data: mujoco.MjData) -> tuple[float, float, float]:
        """Return time, signed plane offset (m) and linear speed (m/s).

        ``mj_step`` leaves ``xpos`` at the start of the step it just took, so
        the kinematics are refreshed to match ``data.time``.
        """
        mujoco.mj_kinematics(self._model, data)
        mujoco.mj_comPos(self._model, data)
        mujoco.mj_comVel(self._model, data)
        # XBODY is the body origin, the same point as xpos. The six-vector is
        # rotation first, then translation.
        twist = np.zeros(6)
        mujoco.mj_objectVelocity(
            self._model, data, mujoco.mjtObj.mjOBJ_XBODY, self._body, twist, 0
        )
        origin = float(data.xpos[self._body][self._plane.ball_plane_axis])
        offset = origin - self._plane.ball_plane_position
        return float(data.time), offset, float(np.linalg.norm(twist[3:]))


_DIVERGENCE_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
)


def _diverged(data: mujoco.MjData) -> bool:
    """MuJoCo resets a diverged state silently, so ask its warning counters."""
    return any(data.warning[int(w)].number for w in _DIVERGENCE_WARNINGS)


def mujoco_paired_centered_sensitivity(
    model: mujoco.MjModel,
    *,
    qpos0: np.ndarray,
    qvel0: np.ndarray,
    ctrl0: np.ndarray,
    protocol: PulseProtocol,
    impact_plane: ImpactPlaneSpec,
    execution_order: str = "plus_first",
    real_swing_ancestor_check: Callable[[str], bool] | None = None,
) -> SensitivityResult:
    """MuJoCo paired rollouts; impact recomputed per run at plane crossing.

    ``protocol.joint_index`` selects an actuator, which must be a torque motor
    on a hinge or slide joint. The amplitude is torque at that joint, so gear
    and gain do not change S_j. Impact time and speed are interpolated at the
    plane between the two samples around the crossing. For recorded
    data pass ``real_swing_ancestor_check``, which must confirm the
    preregistration commit before any rollout starts.
    """
    body_id = _validate_mujoco_sensitivity_inputs(model, protocol, impact_plane)
    seed = mujoco.MjData(model)
    seed.qpos[:] = require_strict_float64_vector(qpos0, "qpos0", length=model.nq)
    seed.qvel[:] = require_strict_float64_vector(qvel0, "qvel0", length=model.nv)
    seed.ctrl[:] = require_strict_float64_vector(ctrl0, "ctrl0", length=model.nu)
    mujoco.mj_forward(model, seed)
    baseline = BaselineSnapshot.capture(seed)
    motor = _JointTorqueActuator(model, baseline, protocol.joint_index)
    club = _ClubKinematics(model, body_id, impact_plane)
    step = float(model.opt.timestep)
    n_steps = max(1, round(impact_plane.horizon / step))

    def run(applied: float) -> tuple[PulseRolloutOutcome, frozenset]:
        data = mujoco.MjData(model)
        baseline.restore(model, data)
        seen: set[tuple[int, int]] = set()

        def ended(
            status: SensitivityStatus,
            at: float | None = None,
            at_speed: float | None = None,
        ) -> tuple[PulseRolloutOutcome, frozenset]:
            outcome = PulseRolloutOutcome(status, at, at_speed, False, applied)
            return outcome, frozenset(seen)

        time, offset, speed = club.sample(data)
        side = np.sign(offset)
        for _ in range(n_steps):
            data.ctrl[:] = baseline.ctrl
            share = _pulse_overlap(protocol, time, step)
            if applied and share:
                data.ctrl[protocol.joint_index] = motor.ctrl_for(applied * share)
            mujoco.mj_step(model, data)
            seen.update(
                (int(data.contact[i].geom1), int(data.contact[i].geom2))
                for i in range(data.ncon)
            )
            before = (time, offset, speed)
            time, offset, speed = club.sample(data)
            if _diverged(data) or not np.isfinite([offset, speed]).all():
                return ended(SensitivityStatus.NONFINITE_RESULT)
            if side and np.sign(offset) != side:
                part = before[1] / (before[1] - offset)
                return ended(
                    SensitivityStatus.OK,
                    before[0] + part * (time - before[0]),
                    before[2] + part * (speed - before[2]),
                )
            side = np.sign(offset)
        return ended(SensitivityStatus.MISSING_IMPACT)

    baseline_contacts: list[frozenset] = []  # filled once the checks have passed

    def rollout(pulse: float) -> PulseRolloutOutcome:
        applied = motor.deliverable(pulse) if pulse else 0.0
        if applied != pulse and protocol.margin_mode is MarginMode.FULL_CAPACITY:
            raise ValueError(
                f"actuator limits deliver {applied:g} of a {pulse:g} N m pulse; "
                "lower the amplitude or declare AVAILABLE_MARGIN"
            )
        if not baseline_contacts:
            baseline_contacts.append(run(0.0)[1])
        outcome, contacts = run(applied)
        return replace(outcome, contact_switch=contacts != baseline_contacts[0])

    return paired_centered_sensitivity(
        rollout=rollout,
        protocol=protocol,
        execution_order=execution_order,
        real_swing=real_swing_ancestor_check is not None,
        require_preregistration_ancestor=real_swing_ancestor_check,
    )
