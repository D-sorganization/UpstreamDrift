"""Kinetic match: forces and torques for a kinematic best match (#15685, K1).

A kinematic best match has joint angles but no kinetics. This module computes
one set of joint torques, ground forces and hand-on-club forces that produce
it, so that every new best match can be given forces and torques the same way:

1. reorder the bundle's coordinates into the engine's native order;
2. low-pass the reference (``cutoff_hz``), project every pose onto the
   hand-on-club closure (``closure_tolerance_m``) and differentiate it. An
   open weld gives the loop Jacobian root columns the size of the gap, so the
   grip multiplier becomes a fake external moment that the allocator buys
   instead of the penalised root residual (kN of grip on the current driver);
3. project the velocities and accelerations onto the hand-on-club closure,
   mass-weighted, so ``J v = 0`` and ``J a + Jdot v = 0`` (the matched angles
   do not satisfy the weld exactly, and inverse dynamics of an inconsistent
   state answers with huge internal loop forces);
   then, with ``shaft_source`` ``"response"``, replace the passive
   coordinates (a flexible shaft: no actuator, no closure force on their
   rows) by their response to that prescribed motion, integrated in
   ``passive_substep_s`` steps, so their rows balance exactly. With
   ``"reference"`` the bundle's own bend (fitted to the club markers) is
   kept, and the torque its rows need beyond the spring and damper is
   allocated on them and reported as the model shaft's mismatch with it;
4. allocate torques, ground forces and the closure force by the conic
   allocator (minimum effort, with ``regularisation_grip`` penalising the
   internal loop force), reporting any root residual it could not close;
5. write the torques back into the bundle as efforts, in the bundle's order,
   with a receipt whose plausibility verdict compares the peaks with the
   configured limits.

The arms and club form a closed loop, so infinitely many force sets produce
the same motion. The result is one solution in that null space, chosen by the
objective in the settings; it is never a unique or measured answer. Settings
live in ``src/config/kinetic_match.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from collections.abc import Callable
from dataclasses import MISSING, asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching.execution.downswing import condition
from src.shared.python.motion_matching.passive_response import (
    ROOT_DOF,
    passive_indices,
    passive_response,
)

logger = logging.getLogger(__name__)

SETTINGS_PATH = Path(__file__).resolve().parents[3] / "config" / "kinetic_match.json"
METHOD = "inverse_dynamics_allocation"
TRACKED_METHOD = "feedback_tracked_dynamics"
#: provenance ``replay_mode`` the native export labels (recorded motion, ID efforts)
REPLAY_MODE = "inverse_dynamics"
TRACKED_REPLAY_MODE = "feedback_tracked_dynamics"
METHODS = (METHOD, TRACKED_METHOD)
NULL_SPACE_NOTE = (
    "One minimum-effort solution in the null space of the closed arm loop; "
    "not unique and not measured."
)
MIN_FRAMES = 8
_FLOATS = (
    "cutoff_hz",
    "regularisation_grip",
    "root_penalty_weight",
    "root_residual_limit_n",
    "max_grip_force_n",
    "max_joint_torque_n_m",
    "max_equilibrium_residual",
    "closure_tolerance_m",
    "passive_substep_s",
)

#: Where the flexible shaft's bend comes from (see the module docstring).
SHAFT_SOURCES = ("response", "reference")

__all__ = [
    "METHODS",
    "SHAFT_SOURCES",
    "AllocationFailedError",
    "TRACKED_METHOD",
    "KineticMatchSettings",
    "feedback_tracked_kinetic_match",
    "kinetic_match",
    "load_settings",
    "run_kinetic_match",
]

_TRACKER_POSITIVE = (
    "tracker_cutoff_hz",
    "tracker_upper_body_omega_rad_s",
    "tracker_leg_omega_rad_s",
    "tracker_zeta",
    "tracking_joint_limit_rad",
    "tracking_pelvis_limit_m",
    "tracking_pelvis_rotation_limit_rad",
    "max_closure_drift_m",
)


def _gain_pair(name: str, value: Any) -> tuple[float, float] | None:
    """A validated ``(kp, kd)`` gain pair, or ``None`` when unset."""
    if value is None:
        return None
    pair = tuple(float(v) for v in value)
    if len(pair) != 2 or not np.isfinite(pair).all() or min(pair) < 0:
        raise ValueError(f"tracker {name} must be two nonnegative finite gains")
    return pair


@dataclass(frozen=True)
class KineticMatchSettings:
    """Validated kinetic-match settings (see ``kinetic_match.json``)."""

    method: str
    engine: str
    cutoff_hz: float
    stride: int
    regularisation_grip: float
    root_penalty_weight: float
    root_residual_limit_n: float
    max_grip_force_n: float
    max_joint_torque_n_m: float
    closure_tolerance_m: float
    passive_substep_s: float
    shaft_source: str
    tracker_cutoff_hz: float = 20.0
    tracker_upper_body_omega_rad_s: float = 30.0
    tracker_leg_omega_rad_s: float = 30.0
    tracker_zeta: float = 1.0
    tracker_balance: tuple[float, float] | None = (60.0, 15.0)
    tracker_root_regulation: tuple[float, float] | None = None
    tracking_joint_limit_rad: float = 0.20
    tracking_pelvis_limit_m: float = 0.10
    tracking_pelvis_rotation_limit_rad: float = 0.20
    max_closure_drift_m: float = 0.001
    max_equilibrium_residual: float = 1e-4

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unsupported method {self.method!r}")
        object.__setattr__(
            self, "tracker_balance", _gain_pair("balance", self.tracker_balance)
        )
        object.__setattr__(
            self,
            "tracker_root_regulation",
            _gain_pair("root_regulation", self.tracker_root_regulation),
        )
        for name in _TRACKER_POSITIVE:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"tracker {name} must be finite and positive")
        if self.shaft_source not in SHAFT_SOURCES:
            raise ValueError(f"shaft_source must be one of {SHAFT_SOURCES}")
        if int(self.stride) != self.stride or self.stride < 1:
            raise ValueError("stride must be an integer >= 1")
        for name in _FLOATS:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} limit must be finite and positive")


def load_settings(path: Path | str = SETTINGS_PATH) -> KineticMatchSettings:
    """Read the settings file; ``ValueError`` on a missing or invalid field."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    fields = KineticMatchSettings.__dataclass_fields__
    missing = [
        name
        for name, field in fields.items()
        if name not in document and field.default is MISSING
    ]
    if missing:
        raise ValueError(f"kinetic match settings miss {missing}")
    return KineticMatchSettings(
        **{name: document[name] for name in fields if name in document}
    )


def _native_order(bundle: Any, adapter: Any) -> list[int]:
    order = list(bundle.coordinate_order)
    native = list(adapter.coordinate_order)
    if sorted(order) != sorted(native):
        raise ValueError("bundle and engine coordinate sets differ")
    return [order.index(name) for name in native]


def _project(adapter: Any, q: np.ndarray, v: np.ndarray, a: np.ndarray) -> None:
    """Mass-weighted projection of ``v`` and ``a`` onto the closure, in place."""
    for k in range(q.shape[0]):
        mass, _ = adapter.compute_mass_and_bias(q[k], v[k])
        jac = adapter.compute_grip_jacobian(q[k])
        m_inv_jt = np.linalg.solve(mass, jac.T)
        gain = m_inv_jt @ np.linalg.pinv(jac @ m_inv_jt, rcond=1e-8)
        v[k] -= gain @ (jac @ v[k])
        a[k] -= gain @ (jac @ a[k] + adapter.compute_closure_drift(q[k], v[k]))


PoseCloser = Callable[[np.ndarray], tuple[np.ndarray, float]]


def _pose_closer(spec_bytes: bytes, tolerance_m: float) -> PoseCloser:
    """Default: Newton projection onto the closure manifold in spec order."""
    from src.shared.python.motion_matching.same_input.closure import (
        project_to_closure,
    )
    from src.shared.python.motion_matching.same_input.plant import VectorPlant

    plant = VectorPlant("mujoco", spec_bytes)

    def close(q: np.ndarray) -> tuple[np.ndarray, float]:
        result = project_to_closure(plant, q, np.zeros_like(q), tolerance=tolerance_m)
        return result.q, result.pose_residual_before

    return close


def _close_poses(close: PoseCloser, q: np.ndarray) -> float:
    """Close every pose of ``q`` in place; the largest gap closed (m)."""
    gap = 0.0
    for k in range(q.shape[0]):
        q[k], before = close(q[k])
        gap = max(gap, float(before))
    return gap


def _allocate(adapter, t, q, v, a, settings: KineticMatchSettings) -> Any:
    """Default allocation: the conic allocator over the engine adapter."""
    from src.shared.python.motion_matching.multi_engine_torque_allocator import (
        MultiEngineTorqueAllocator,
    )

    with warnings.catch_warnings():
        # The shim notice; migrating to loop_nullspace.facade is tracked on #15685.
        warnings.simplefilter("ignore", DeprecationWarning)
        allocator = MultiEngineTorqueAllocator(
            adapter=adapter,
            regularisation_grip=settings.regularisation_grip,
            root_penalty_weight=settings.root_penalty_weight,
        )
    return allocator.allocate_trajectory(t, q, v, a, stride=settings.stride)


class _ShaftActuated:
    """An adapter whose passive (shaft) rows are allocated like actuated ones.

    Their torque is what the measured bend needs beyond the adapter's own
    spring and damper (which stay in its bias), i.e. the shaft's mismatch.
    """

    def __init__(self, adapter: Any, passive: list[int]) -> None:
        self._adapter = adapter
        # Body joints first, in the adapter's order, so their columns keep it.
        self.actuated_indices = [*adapter.actuated_indices, *passive]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._adapter, name)

    def closure_topology(self) -> Any:
        """The wrapped topology with the shaft moved to the actuated side."""
        topology = self._adapter.closure_topology()
        actuated = set(self.actuated_indices)
        return replace(
            topology,
            actuated_indices=self.actuated_indices,
            unactuated_indices=tuple(i for i in range(self.nv) if i not in actuated),
        )


def _shaft_columns(solver: Any, passive: list[int]) -> tuple[list[int], list[int]]:
    """Columns of the allocated torques that are body joints and shaft joints."""
    shaft = set(passive)
    columns = list(enumerate(solver.actuated_indices))
    return [c for c, i in columns if i not in shaft], [
        c for c, i in columns if i in shaft
    ]


def _shaft_mismatch(result: Any, solver: Any, passive: list[int]) -> dict[str, Any]:
    """Peak torque the shaft rows needed beyond their spring (0 for a response)."""
    _, shaft = _shaft_columns(solver, passive)
    if not shaft:
        return {"shaft_mismatch_n_m": 0.0, "shaft_mismatch_coordinate": None}
    tau = np.abs(np.asarray(result.tau_actuated, dtype=float)[:, shaft])
    _, column = np.unravel_index(int(np.argmax(tau)), tau.shape)
    native = solver.actuated_indices[shaft[column]]
    return {
        "shaft_mismatch_n_m": float(tau.max()),
        "shaft_mismatch_coordinate": solver.coordinate_order[native],
    }


def _body_view(result: Any, solver: Any, passive: list[int]) -> Any:
    """``result`` with only the body-joint torque columns (for the peaks)."""
    body, _ = _shaft_columns(solver, passive)
    tau = np.asarray(result.tau_actuated, dtype=float)[:, body]
    fields = {
        name: getattr(result, name)
        for name in ("time_s", "lambda_grip", "delta_tau_root")
    }
    return SimpleNamespace(
        tau_actuated=tau,
        max_equilibrium_residual=result.max_equilibrium_residual,
        # UD-G-01 (#17068): a failed solve returns the zero iterate, whose
        # peaks sit under every limit. A result that does not say it solved
        # therefore fails closed instead of reading as a plausible match.
        success=bool(getattr(result, "success", False)),
        frame_success=tuple(getattr(result, "frame_success", ())),
        **fields,
    )


class AllocationFailedError(ValueError):
    """The allocator did not solve, so no efforts were written (UD-G-01).

    ``receipt`` is the run's ``implausible`` receipt, with
    ``allocation_success`` false, ``failed_frames`` and every reason.
    """

    def __init__(self, message: str, receipt: dict[str, Any]) -> None:
        super().__init__(message)
        self.receipt = receipt


def _refuse_failed_allocation(result: Any, receipt: dict[str, Any]) -> None:
    """:class:`AllocationFailedError` unless every frame solved (UD-G-01).

    A failed conic solve returns the zero iterate with ``success=False``, so
    its "efforts" are an absence of a solution, not small forces. Writing
    them into the bundle would present missing data as a matched force, so
    the run stops and hands the receipt to the caller instead.
    """
    if receipt["allocation_success"] and not receipt["failed_frames"]["count"]:
        return
    failed = receipt["failed_frames"]
    if failed["count"]:
        detail = (
            f"allocation did not solve on {failed['count']} of "
            f"{len(result.time_s)} frames (first at {failed['first_time_s']:.6g} s)"
        )
    else:
        detail = "allocation reported failure without per-frame detail"
    raise AllocationFailedError(f"{detail}: no efforts written", receipt)


def _root_window(times: np.ndarray, root_n: np.ndarray, limit: float) -> list[float]:
    bad = np.flatnonzero(root_n > limit)
    end = times[-1] if bad.size == 0 else times[max(bad[0] - 1, 0)]
    return [float(times[0]), float(end)]


def _receipt(result, adapter, settings, bundle) -> dict[str, Any]:
    times = np.asarray(result.time_s, dtype=float)
    tau = np.asarray(result.tau_actuated, dtype=float)
    grip_n = np.linalg.norm(np.asarray(result.lambda_grip)[:, :3], axis=1)
    root_n = np.linalg.norm(np.asarray(result.delta_tau_root)[:, :3], axis=1)
    frame, column = np.unravel_index(int(np.argmax(np.abs(tau))), tau.shape)
    actuated = list(adapter.actuated_indices)
    peaks = {
        "grip_force_n": float(grip_n.max()),
        "grip_force_time_s": float(times[int(np.argmax(grip_n))]),
        "joint_torque_n_m": float(abs(tau[frame, column])),
        "joint_torque_coordinate": adapter.coordinate_order[actuated[column]],
        "joint_torque_time_s": float(times[frame]),
        "root_residual_n": float(root_n.max()),
    }
    reasons = []
    failed = [i for i, ok in enumerate(result.frame_success) if not ok]
    if failed:
        reasons.append(
            f"allocation did not solve on {len(failed)} of {len(times)} frames"
        )
    elif not result.success:
        reasons.append("allocation did not solve")
    residual = float(result.max_equilibrium_residual)
    if not np.isfinite(residual) or residual > settings.max_equilibrium_residual:
        reasons.append(
            f"equilibrium residual {residual:.3g} over limit "
            f"{settings.max_equilibrium_residual:.3g}"
        )
    if peaks["grip_force_n"] > settings.max_grip_force_n:
        reasons.append(f"peak grip force {peaks['grip_force_n']:.0f} N over limit")
    if peaks["joint_torque_n_m"] > settings.max_joint_torque_n_m:
        reasons.append(
            f"peak joint torque {peaks['joint_torque_n_m']:.0f} N m on "
            f"{peaks['joint_torque_coordinate']} over limit"
        )
    if peaks["root_residual_n"] > settings.root_residual_limit_n:
        reasons.append(f"root residual {peaks['root_residual_n']:.0f} N over limit")
    return {
        "method": METHOD,
        "settings": asdict(settings),
        "null_space": NULL_SPACE_NOTE,
        "impact_time_s": bundle.provenance.get("impact_time_s"),
        "peaks": peaks,
        "root_residual_window_s": _root_window(
            times, root_n, settings.root_residual_limit_n
        ),
        "max_equilibrium_residual": residual,
        "allocation_success": bool(result.success),
        "failed_frames": {
            "count": len(failed),
            "first_time_s": None if not failed else float(times[failed[0]]),
        },
        "verdict": "implausible" if reasons else "plausible",
        "reasons": reasons,
    }


def _passive_states(bundle, adapter, perm, q, v) -> dict[str, np.ndarray]:
    """Bundle reference states with the passive columns from the response.

    Keeps the bundle invariant ``reference[0] == q0, v0`` when the bundle
    carries velocities and initial states.
    """
    names = [n for n in ("reference_q", "reference_v") if hasattr(bundle, n)]
    sources = {"reference_q": q, "reference_v": v}
    states = {n: np.array(getattr(bundle, n), dtype=float) for n in names}
    for native_index in passive_indices(adapter):
        for name in names:
            states[name][:, perm[native_index]] = sources[name][:, native_index]
    for name, initial in (("reference_q", "q0"), ("reference_v", "v0")):
        if name in states and hasattr(bundle, initial):
            states[initial] = states[name][0].copy()
    return states


def kinetic_match(
    bundle: Any,
    settings: KineticMatchSettings,
    adapter: Any,
    allocate: Callable[..., Any] = _allocate,
    close_pose: PoseCloser | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Return ``(bundle with efforts, receipt)`` for a kinematic bundle.

    Preconditions: the bundle and the adapter name the same coordinates; the
    bundle has at least ``MIN_FRAMES`` frames. ``ValueError`` otherwise.
    Postconditions: ``efforts`` holds the allocated actuated torques in the
    bundle's coordinate order (zeros on unactuated coordinates), sampled at
    the step times, with ``hold_efforts`` repeated to match when the bundle
    records a finer hold (#12279); ``provenance["kinetic_match"]`` is the
    receipt, with the largest closure gap closed (``closure_gap_max_m``) and
    the number of passive coordinates (``passive_coordinates``); the reference
    angles are unchanged except the passive ones (a flexible shaft), which
    become their response to the prescribed motion (with ``q0``/``v0`` kept
    equal to the first reference state). A run with any unsolved frame returns
    no bundle: :class:`AllocationFailedError` carries its receipt. ``close_pose`` maps a bundle-order
    pose to ``(closed pose, gap before)``; by default the MuJoCo closure of
    the bundle's spec.
    """
    perm = _native_order(bundle, adapter)
    frames = bundle.reference_q.shape[0]
    if frames < MIN_FRAMES:
        raise ValueError(f"need at least {MIN_FRAMES} frames, got {frames}")
    times = np.arange(frames) * bundle.dt_s
    closer = close_pose or _pose_closer(bundle.spec_bytes, settings.closure_tolerance_m)
    q = condition(bundle.reference_q, times, settings.cutoff_hz)
    gap = _close_poses(closer, q)
    q = q[:, perm]
    v = np.gradient(q, times, axis=0)
    a = np.gradient(v, times, axis=0)
    _project(adapter, q, v, a)
    passive = list(passive_indices(adapter))
    solver = adapter
    states: dict[str, np.ndarray] = {}
    if settings.shaft_source == "response":
        passive_response(adapter, times, q, v, a, settings.passive_substep_s)
        states = _passive_states(bundle, adapter, perm, q, v)
    elif passive:
        solver = _ShaftActuated(adapter, passive)
    result = allocate(solver, times, q, v, a, settings)
    receipt = {
        **_receipt(_body_view(result, solver, passive), adapter, settings, bundle),
        "closure_gap_max_m": gap,
        "passive_coordinates": len(passive),
        "shaft_source": settings.shaft_source,
        **_shaft_mismatch(result, solver, passive),
    }
    _refuse_failed_allocation(result, receipt)
    efforts = np.zeros((frames - 1, len(perm)))
    body, _ = _shaft_columns(solver, passive)
    tau = np.asarray(result.tau_actuated, dtype=float)
    for column in body:
        native_index = solver.actuated_indices[column]
        efforts[:, perm[native_index]] = np.interp(
            times[:-1], result.time_s, tau[:, column]
        )
    provenance = {
        **bundle.provenance,
        "kinetic_match": receipt,
        "replay_mode": REPLAY_MODE,
    }
    holds = int(getattr(bundle, "effort_holds", 1))
    hold_table = (
        {} if holds == 1 else {"hold_efforts": np.repeat(efforts, holds, axis=0)}
    )
    if hasattr(bundle, "__dataclass_fields__"):
        out = replace(
            bundle,
            efforts=efforts,
            provenance=provenance,
            **hold_table,
            **states,
        )
    else:
        out = bundle
        out.efforts, out.provenance = efforts, provenance
        for name, value in hold_table.items():
            setattr(out, name, value)
        for name, value in states.items():
            setattr(out, name, value)
    return out, receipt


TrackFn = Callable[[bytes, np.ndarray, np.ndarray, dict[str, Any]], Any]


def _tracker_gains(settings: KineticMatchSettings) -> dict[str, Any]:
    """The tracker settings of ``settings`` as one controller gains dict."""
    return {
        "cutoff_hz": settings.tracker_cutoff_hz,
        "upper_body_omega_rad_s": settings.tracker_upper_body_omega_rad_s,
        "lower_limb_omega_rad_s": settings.tracker_leg_omega_rad_s,
        "zeta": settings.tracker_zeta,
        "balance": settings.tracker_balance,
        "root_regulation": settings.tracker_root_regulation,
    }


def _passive_columns(names: tuple[str, ...], native: list[str]) -> np.ndarray:
    """Spec columns of the passive coordinates ``names``.

    ``ValueError`` unless they are distinct joints of ``native``: an unknown
    or root name must not drop out of the tracking bands unseen.
    """
    joints = native[ROOT_DOF:]
    if len(set(names)) != len(names) or not set(names) <= set(joints):
        raise ValueError(f"passive_names must be distinct spec joints, got {names}")
    return np.array([native.index(name) for name in names], dtype=int)


def _peak(series: np.ndarray | None, index: int | None = None) -> float | None:
    """Maximum of ``series``, or its value at ``index``; ``None`` without one."""
    if series is None:
        return None
    return float(series.max() if index is None else series[index])


def _tracking_errors(
    actual: np.ndarray, target: np.ndarray, passive: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Per-frame joint (rad), pelvis (m, rad) and passive-joint (rad) error.

    Both are in spec order: root translation, root ``Rx Ry Rz`` angles, then
    the joints. The rotation error is the geodesic angle between the two
    pelvis orientations, so equivalent angle triples score zero. The columns
    ``passive`` (a flexible shaft) have no actuator to track with, so they
    are left out of the joint error and returned last, ``None`` without any.
    """
    error = actual - target
    size = np.abs(error)
    tracked = np.setdiff1d(np.arange(ROOT_DOF, error.shape[1]), passive)
    joint = np.max(size[:, tracked], axis=1, initial=0.0)
    bend = np.max(size[:, passive], axis=1) if passive.size else None
    pelvis = np.linalg.norm(error[:, :3], axis=1)
    turned = Rotation.from_euler("XYZ", actual[:, 3:6])
    relative = Rotation.from_euler("XYZ", target[:, 3:6]).inv() * turned
    turn = np.atleast_1d(relative.magnitude())
    return joint, pelvis, turn, bend


def _fit_window(
    actual: np.ndarray,
    times: np.ndarray,
    fit: np.ndarray,
    fit_times: np.ndarray,
    impact: float | None,
    settings: KineticMatchSettings,
    passive: np.ndarray,
) -> dict[str, Any] | None:
    """Compare piecewise-linear trajectories at every knot through impact."""
    if impact is None:
        return None
    if impact > times[-1]:
        raise ValueError("tracked run ends before impact_time_s")
    knots = np.union1d(times[times < impact], fit_times[fit_times < impact])
    clock: np.ndarray = np.append(knots, impact)
    joint, pelvis, turn, bend = _tracking_errors(
        np.column_stack([np.interp(clock, times, state) for state in actual.T]),
        np.column_stack([np.interp(clock, fit_times, target) for target in fit.T]),
        passive,
    )
    return {
        "joint_max_abs_rad": float(joint.max()),
        "pelvis_translation_max_m": float(pelvis.max()),
        "pelvis_rotation_max_rad": float(turn.max()),
        "passive_max_abs_rad": _peak(bend),
        "within_bands": bool(
            joint.max() <= settings.tracking_joint_limit_rad
            and pelvis.max() <= settings.tracking_pelvis_limit_m
            and turn.max() <= settings.tracking_pelvis_rotation_limit_rad
        ),
        "at_impact": {
            "time_s": impact,
            "joint_max_abs_rad": float(joint[-1]),
            "pelvis_translation_m": float(pelvis[-1]),
            "pelvis_rotation_rad": float(turn[-1]),
            "passive_max_abs_rad": _peak(bend, -1),
        },
    }


def _tracking_receipt(
    tracked: Any, settings: KineticMatchSettings, bundle: Any, passive: np.ndarray
) -> dict[str, Any]:
    """Tracking error of the actual states against the kept target."""
    actual = np.asarray(tracked.reference_q, dtype=float)
    times = np.arange(actual.shape[0]) * float(tracked.dt_s)
    target_q = getattr(tracked, "target_q", None)
    target_t = getattr(tracked, "target_time_s", None)
    if target_q is None or target_t is None:
        raise ValueError("tracked bundle carries no target to score against")
    target = np.column_stack(
        [
            np.interp(times, np.asarray(target_t, dtype=float), target_q[:, j])
            for j in range(actual.shape[1])
        ]
    )
    joint, pelvis, turn, bend = _tracking_errors(actual, target, passive)
    impact_time = bundle.provenance.get("impact_time_s")
    at_impact = None
    if impact_time is not None:
        k = int(np.argmin(np.abs(times - float(impact_time))))
        at_impact = {
            "time_s": float(times[k]),
            "joint_max_abs_rad": float(joint[k]),
            "pelvis_translation_m": float(pelvis[k]),
            "pelvis_rotation_rad": float(turn[k]),
            "passive_max_abs_rad": _peak(bend, k),
        }
    stride = max(1, len(times) // 200)
    reasons: list[str] = []
    if float(joint.max()) > settings.tracking_joint_limit_rad:
        reasons.append(
            f"joint tracking error {joint.max():.3f} rad over "
            f"{settings.tracking_joint_limit_rad} rad limit"
        )
    if float(pelvis.max()) > settings.tracking_pelvis_limit_m:
        reasons.append(
            f"pelvis tracking error {pelvis.max():.3f} m over "
            f"{settings.tracking_pelvis_limit_m} m limit"
        )
    if float(turn.max()) > settings.tracking_pelvis_rotation_limit_rad:
        reasons.append(
            f"pelvis rotation error {turn.max():.3f} rad over "
            f"{settings.tracking_pelvis_rotation_limit_rad} rad limit"
        )
    return {
        "joint_max_abs_rad": float(joint.max()),
        "pelvis_translation_max_m": float(pelvis.max()),
        "pelvis_rotation_max_rad": float(turn.max()),
        "passive_max_abs_rad": _peak(bend),
        "at_impact": at_impact,
        "series": {
            "time_s": [float(t) for t in times[::stride]],
            "joint_max_abs_rad": [float(v) for v in joint[::stride]],
            "pelvis_translation_m": [float(v) for v in pelvis[::stride]],
            "pelvis_rotation_rad": [float(v) for v in turn[::stride]],
            "passive_max_abs_rad": (
                None if bend is None else [float(v) for v in bend[::stride]]
            ),
        },
        "reasons": reasons,
    }


def _closure_residual_reason(value: Any, limit_m: float) -> str | None:
    """Why ``value`` cannot be trusted as a closure residual (m), else ``None``.

    The tracker records the largest hand-on-club pose drift one step left
    before the integrator projected it away. That projection applies no
    force, so a drift over ``limit_m`` is motion the efforts did not produce.
    A missing, boolean, non-numeric, non-finite or negative value says
    nothing about the closure; the receipt reports it, never passes it.
    """
    if isinstance(value, bool) or not isinstance(value, int | float | np.number):
        return f"closure residual missing or not a number: {value!r}"
    if not np.isfinite(value) or value < 0:
        return f"closure residual must be finite and non-negative, got {value!r}"
    if value > limit_m:
        return f"closure residual {value:.3g} m over {limit_m} m limit"
    return None


def _capture_identity(bundle: Any) -> dict[str, Any]:
    """Which capture ``bundle`` tracked, when its clock is the capture clock.

    A tracked bundle restarts at the source bundle's time zero, so the identity
    is dropped for a source that starts elsewhere (a lead-in or an offset
    target clock): a consumer then refuses it instead of misaligning it.
    """
    provenance = bundle.provenance
    target = getattr(bundle, "target_time_s", None)
    if "lead_in" in provenance or (target is not None and float(target[0]) != 0.0):
        return {}
    return {k: provenance[k] for k in ("capture", "capture_sha256") if k in provenance}


def _spec_permutation(bundle: Any) -> tuple[list[str], list[int]]:
    """Spec coordinate order and the bundle columns that put it in that order.

    ``ValueError`` unless the bundle and spec name the same distinct joints.
    """
    native = list(getattr(bundle, "spec_order", ())) or None
    if native is None:
        spec = json.loads(bundle.spec_bytes)
        native = list(spec["coordinate_order"])
    order = list(bundle.coordinate_order)
    if len(set(order)) != len(order) or sorted(order) != sorted(native):
        raise ValueError("bundle and spec coordinate sets differ")
    return native, [order.index(name) for name in native]


def feedback_tracked_kinetic_match(
    bundle: Any,
    settings: KineticMatchSettings,
    track: TrackFn,
    *,
    passive_names: tuple[str, ...] = (),
) -> tuple[Any, dict[str, Any]]:
    """Return ``(tracked bundle, receipt)`` for a kinematic bundle (#15685 K1).

    Low-pass the reference at ``tracker_cutoff_hz``, reorder it into spec
    order and hand it to ``track`` (by default the pipeline computed-torque
    tracker). The tracked bundle carries the actual states (flexible-shaft
    deflection included), held efforts and the target; the receipt scores
    tracking over time and at impact, records peak effort and the closure
    residual, and labels the replay ``feedback_tracked_dynamics`` — one
    null-space solution chosen by the tracker settings, never unique.
    ``passive_names`` are the unactuated joints (a flexible shaft): their
    departure from the target is reported apart from the joint band.
    """
    native, perm = _spec_permutation(bundle)
    passive = _passive_columns(passive_names, native)
    frames = bundle.reference_q.shape[0]
    if frames < MIN_FRAMES:
        raise ValueError(f"need at least {MIN_FRAMES} frames, got {frames}")
    times = np.arange(frames) * bundle.dt_s
    impact = bundle.provenance.get("impact_time_s")
    if impact is not None:
        impact = float(impact)
        if not 0 <= impact <= times[-1]:
            raise ValueError("impact_time_s must be finite and inside the fit")
    fit = np.asarray(bundle.reference_q, dtype=float)[:, perm]
    q = condition(fit, times, settings.tracker_cutoff_hz)
    tracked = track(
        bundle.spec_bytes, times, np.ascontiguousarray(q), _tracker_gains(settings)
    )
    if list(tracked.coordinate_order) != native:
        raise ValueError("tracked coordinates must be in spec order")
    actual = np.asarray(tracked.reference_q, dtype=float)
    replay = getattr(tracked, "replay_efforts", None)
    efforts = np.asarray(replay() if replay else tracked.efforts, dtype=float)
    hold_s = float(getattr(tracked, "effort_hold_s", tracked.dt_s))
    if not np.isfinite(actual).all() or not np.isfinite(efforts).all():
        raise ValueError("tracked states and efforts must be finite")
    tracking = _tracking_receipt(tracked, settings, bundle, passive)
    window = _fit_window(
        actual,
        np.arange(len(actual)) * tracked.dt_s,
        fit,
        times,
        impact,
        settings,
        passive,
    )
    tracking["through_impact"] = window
    frame, column = np.unravel_index(int(np.argmax(np.abs(efforts))), efforts.shape)
    reasons = list(tracking.pop("reasons"))
    if window is not None and not window["within_bands"]:
        reasons.append("kinematic fit outside tracking bands through impact")
    peaks = {
        "effort_n_m": float(abs(efforts[frame, column])),
        "effort_coordinate": tracked.coordinate_order[column],
        "effort_time_s": float(frame * hold_s),
    }
    if peaks["effort_n_m"] > settings.max_joint_torque_n_m:
        reasons.append(f"peak effort {peaks['effort_n_m']:.0f} N m over limit")
    closure = tracked.provenance.get("max_pose_drift_m")
    closure_reason = _closure_residual_reason(closure, settings.max_closure_drift_m)
    if closure_reason is not None:
        reasons.append(closure_reason)
    receipt: dict[str, Any] = {
        "method": TRACKED_METHOD,
        "replay_mode": TRACKED_REPLAY_MODE,
        "settings": asdict(replace(settings, method=TRACKED_METHOD)),
        "tracker_gains": _tracker_gains(settings),
        "null_space": (
            "One solution in the null space of the closed arm loop chosen by "
            "the computed-torque controller and its gains, not unique or measured."
        ),
        "impact_time_s": bundle.provenance.get("impact_time_s"),
        "tracking_error": tracking,
        "peaks": peaks,
        "closure_residual_m": closure,
        "shaft_coordinates": list(passive_names),
        "verdict": "implausible" if reasons else "plausible",
        "reasons": reasons,
    }
    provenance = {
        **_capture_identity(bundle),
        **tracked.provenance,
        "kinetic_match": receipt,
        "replay_mode": TRACKED_REPLAY_MODE,
    }
    if hasattr(tracked, "__dataclass_fields__"):
        out = replace(tracked, provenance=provenance)
    else:
        out = tracked
        out.provenance = provenance
    return out, receipt


def _default_track(
    spec_bytes: bytes,
    times: np.ndarray,
    q_native: np.ndarray,
    gains: dict[str, Any],
    bundle: Any,
    *,
    generate: Callable[..., Any] | None = None,
) -> Any:
    """The pipeline computed-torque tracker (``generate_tracked_bundle``).

    ``generate`` replaces the bundle writer (a seam like ``allocate``). The
    run keeps ``bundle``'s step policy, so the tracked output is integrated
    like the bundle it derives from (a stiff plant records more substeps).
    """
    from src.shared.python.motion_matching.same_input.reference import (
        TrackingOptions,
        bundle_impact_plan,
        generate_tracked_bundle,
    )

    impact, split = bundle_impact_plan(bundle)
    options = TrackingOptions(
        impact=impact,
        split_time_s=split,
        tracker_gains=gains,
    )
    policy_of = getattr(bundle, "step_policy", None)
    if policy_of is not None:
        options = replace(options, policy=policy_of())
    return (generate or generate_tracked_bundle)(
        spec_bytes,
        times,
        q_native,
        options=options,
    )


def run_kinetic_match(
    bundle: Path,
    out: Path,
    *,
    settings_path: Path | str = SETTINGS_PATH,
    shaft_source: str | None = None,
    method: str | None = None,
) -> dict[str, Any]:
    """Kinetic match of a saved bundle: the one entry for CLI, REST and MCP.

    Loads the settings (``shaft_source`` and ``method`` override theirs when
    given) and the bundle, runs :func:`kinetic_match` (inverse dynamics) or
    :func:`feedback_tracked_kinetic_match` on the MuJoCo adapter, saves the
    bundle with efforts to ``out`` and the receipt beside it. Returns
    ``{"receipt", "out", "receipt_path"}``. ``ValueError`` for an unwired
    engine or an invalid ``shaft_source``/``method``.
    """
    from src.shared.python.motion_matching.multi_engine_torque_allocator import (
        MujocoForceAdapter,
    )
    from src.shared.python.motion_matching.same_input.bundle import InputBundle

    settings = load_settings(settings_path)
    if shaft_source is not None:
        settings = replace(settings, shaft_source=shaft_source)
    if method is not None:
        settings = replace(settings, method=method)
    if settings.engine != "mujoco":
        raise ValueError("only the mujoco engine is wired")
    loaded = InputBundle.load(bundle)
    if settings.method == TRACKED_METHOD:
        adapter = MujocoForceAdapter(loaded.spec_bytes)
        passive = tuple(adapter.coordinate_order[i] for i in passive_indices(adapter))
        matched, receipt = feedback_tracked_kinetic_match(
            loaded,
            settings,
            lambda spec, t, q, g: _default_track(spec, t, q, g, loaded),
            passive_names=passive,
        )
    else:
        matched, receipt = kinetic_match(
            loaded, settings, MujocoForceAdapter(loaded.spec_bytes)
        )
    matched.save(out)
    receipt_path = out.with_suffix(".kinetic_receipt.json")
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return {"receipt": receipt, "out": out, "receipt_path": receipt_path}


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python3 -m src.shared.python.motion_matching.kinetic_match``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", type=Path, help="kinematic input bundle (.npz)")
    parser.add_argument("out", type=Path, help="output bundle with efforts (.npz)")
    parser.add_argument("--settings", type=Path, default=SETTINGS_PATH)
    parser.add_argument(
        "--method",
        choices=METHODS,
        default=None,
        help="inverse_dynamics_allocation (default) or feedback_tracked_dynamics",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    try:
        receipt = run_kinetic_match(
            args.bundle, args.out, settings_path=args.settings, method=args.method
        )["receipt"]
    except AllocationFailedError as error:
        logger.exception("no bundle written")
        receipt = error.receipt
    logger.info("kinetic match %s: %s", receipt["verdict"], receipt["reasons"])
    return 0 if receipt["verdict"] == "plausible" else 1


if __name__ == "__main__":
    raise SystemExit(main())
