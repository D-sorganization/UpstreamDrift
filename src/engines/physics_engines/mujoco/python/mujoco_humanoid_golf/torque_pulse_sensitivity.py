"""Paired centered torque-pulse sensitivity S_j (#17551, Slice 4).

``counterfactuals`` owns baseline restoration (``BaselineSnapshot``) for the
perturbation analyzer. Impact time is recomputed per rollout as the club
body crossing the ball plane; missing impact / contact-switch are typed
statuses, never NaN.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import mujoco
import numpy as np

from src.shared.python.engine_core.mujoco_compat import require_strict_float64_vector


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


class PulseControlMode(Enum):
    OPEN_LOOP_REPLAY = "open_loop_replay"
    TRACKING_CONTROL = "tracking_control"


class MarginMode(Enum):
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

    def __post_init__(self) -> None:
        if not isinstance(self.status, SensitivityStatus):
            raise TypeError("status must be a SensitivityStatus")
        if not isinstance(self.contact_switch, bool):
            raise TypeError("contact_switch must be a bool")
        if self.status is SensitivityStatus.OK:
            if _num("club_speed_at_impact", self.club_speed_at_impact) < 0:
                raise ValueError("club_speed_at_impact must be >= 0")
            _num("impact_time", self.impact_time)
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
        """Return whether this sensitivity agrees with ``other`` within tolerance."""
        if not isinstance(other, SensitivityResult):
            raise TypeError("other must be a SensitivityResult")
        if self.sensitivity is None or other.sensitivity is None:
            return False
        tol = self.protocol.convergence_tolerance
        return abs(self.sensitivity - other.sensitivity) <= tol * max(
            1.0, abs(self.sensitivity), abs(other.sensitivity)
        )


@dataclass
class BaselineSnapshot:
    """Baseline state copy; ``restore`` is the single restoration seam."""

    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    time: float

    @classmethod
    def capture(cls, data: mujoco.MjData) -> BaselineSnapshot:
        """Copy ``qpos``, ``qvel``, ``ctrl``, and ``time`` from ``data``."""
        if data is None:
            raise TypeError("data must be an MjData")
        return cls(
            np.array(data.qpos, float, copy=True),
            np.array(data.qvel, float, copy=True),
            np.array(data.ctrl, float, copy=True),
            _num("time", float(data.time)),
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
    """S_j = (v+ - v-) / (2a); reset before each rollout (order-invariant)."""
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
    sens = 0.0 if amp == 0 else (plus_speed - minus_speed) / (2 * amp)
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
        if isinstance(self.ball_plane_axis, bool) or self.ball_plane_axis not in (
            0,
            1,
            2,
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
) -> tuple[int, float, float]:
    """Validate MuJoCo paired-rollout inputs and resolve ``(body_id, plane, horizon)``."""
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
    return body_id, impact_plane.ball_plane_position, impact_plane.horizon


def mujoco_paired_centered_sensitivity(
    model: mujoco.MjModel,
    *,
    qpos0: np.ndarray,
    qvel0: np.ndarray,
    ctrl0: np.ndarray,
    protocol: PulseProtocol,
    impact_plane: ImpactPlaneSpec,
    execution_order: str = "plus_first",
) -> SensitivityResult:
    """MuJoCo paired rollouts; impact recomputed per run at plane crossing."""
    body_id, plane, horizon_s = _validate_mujoco_sensitivity_inputs(
        model,
        protocol,
        impact_plane,
    )
    ball_plane_axis = impact_plane.ball_plane_axis
    seed = mujoco.MjData(model)
    seed.qpos[:] = require_strict_float64_vector(qpos0, "qpos0", length=model.nq)
    seed.qvel[:] = require_strict_float64_vector(qvel0, "qvel0", length=model.nv)
    seed.ctrl[:] = require_strict_float64_vector(ctrl0, "ctrl0", length=model.nu)
    mujoco.mj_forward(model, seed)
    baseline = BaselineSnapshot.capture(seed)
    j = protocol.joint_index
    lo, hi = (
        (float(model.actuator_ctrlrange[j][k]) for k in (0, 1))
        if (protocol.margin_mode is MarginMode.AVAILABLE_MARGIN)
        else (None, None)
    )

    def run(pulse: float) -> tuple[PulseRolloutOutcome, frozenset]:
        data, vel = mujoco.MjData(model), np.zeros(6)
        baseline.restore(model, data)
        prev = float(data.xpos[body_id][ball_plane_axis]) - plane
        seen: set[tuple[int, int]] = set()
        for _ in range(max(1, int(horizon_s / float(model.opt.timestep)))):
            c = np.array(baseline.ctrl, float, copy=True)
            if (
                protocol.pulse_time
                <= float(data.time)
                < protocol.pulse_time + protocol.pulse_width
            ):
                c[j] += pulse
                if lo is not None and np.isfinite(lo):
                    c[j] = max(c[j], lo)
                if hi is not None and np.isfinite(hi):
                    c[j] = min(c[j], hi)
            data.ctrl[:] = c
            mujoco.mj_step(model, data)
            seen.update(
                (int(data.contact[i].geom1), int(data.contact[i].geom2))
                for i in range(data.ncon)
            )
            coord = float(data.xpos[body_id][ball_plane_axis]) - plane
            if prev and coord and np.sign(coord) != np.sign(prev):
                mujoco.mj_objectVelocity(
                    model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, vel, 0
                )
                speed = float(np.linalg.norm(vel[:3]))
                st = (
                    SensitivityStatus.OK
                    if np.isfinite(speed)
                    else SensitivityStatus.NONFINITE_RESULT
                )
                return PulseRolloutOutcome(
                    st,
                    float(data.time),
                    speed if st is SensitivityStatus.OK else None,
                    False,
                ), frozenset(seen)
            prev = coord
        return PulseRolloutOutcome(
            SensitivityStatus.MISSING_IMPACT, None, None, False
        ), frozenset(seen)

    _, baseline_sigs = run(0.0)

    def rollout(pulse: float) -> PulseRolloutOutcome:
        out, sigs = run(pulse)
        return (
            PulseRolloutOutcome(
                out.status,
                out.impact_time,
                out.club_speed_at_impact,
                sigs != baseline_sigs and pulse != 0.0,
            )
            if pulse
            else out
        )

    return paired_centered_sensitivity(
        rollout=rollout, protocol=protocol, execution_order=execution_order
    )
