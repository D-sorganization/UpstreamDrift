"""Refit the arms of a pose to moved wrist joints with the club held still (#15255).

``skinned_hand_wrists.apply_skinned_hand_wrists`` moves the wrist joints on the
club. A pose fitted before the move then carries the club centimetres away and
leaves the trail hand off the grip. :func:`refit_arms_to_club` solves the
eighteen arm coordinates again, by bounded least squares on the MuJoCo model:

* the club frame returns to where the original pose had it;
* the trail hand's weld closes;
* with the freedom left over, each forearm turns toward the direction the
  skinned hand's wrist is posed in (:func:`skinned_club_hands.forearm_reach_m`).

Kinematics only. Nothing here says the refitted pose is a good address, and the
angle left between a forearm and its hand is reported, not hidden.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
    export_full_body_mjcf,
)
from src.shared.python.core.handedness import (
    Handedness,
    lead_side,
    subject_handedness,
    trail_side,
)
from src.shared.python.model_appearance.club_assembly import assembly_from_spec
from src.shared.python.model_appearance.hand_spec import spec_grip_pose
from src.shared.python.model_appearance.skinned_club_hands import forearm_reach_m

Array = NDArray[np.float64]

#: A coordinate is an arm coordinate when it starts with ``L`` or ``R`` and
#: carries one of these: elbow, forearm, scapula, shoulder, wrist.
ARM_COORDINATE_KEYS = ("EInput", "FInput", "ScapInput", "SInput", "WInput")
_SITE_ON_HAND, _SITE_ON_CLUB = "native_closure_a", "native_closure_b"
#: Residual scales: a millimetre of position counts like 5 mrad of turn.
_POSITION_SCALE_M, _TURN_SCALE_RAD = 1e-3, 5e-3
#: Pull of each arm coordinate toward the pose it came from (per radian).
_STAY_WEIGHT = 0.05
#: The same for the shoulder blades, held much harder: left free, the solver
#: shrugs a shoulder up to line a forearm with its hand.
_SCAPULA_KEY, _SCAPULA_STAY_WEIGHT = "ScapInput", 2.0
_MAX_EVALUATIONS = 600
#: Factor on the club and weld errors in the second, closing pass.
_CLOSING_STIFFNESS = 1000.0
_DEFAULT_POSTURE_CONFIG = (
    Path(__file__).resolve().parents[4] / "config" / "address_posture.json"
)
_FOOT_BODIES = ("calcn_l", "calcn_r")


@dataclass(frozen=True)
class AddressPostureSettings:
    """Configured address posture targets, allowed bands (deg), and weight."""

    targets_deg: dict[str, float]
    bands_deg: dict[str, tuple[float, float]]
    posture_weight: float


@dataclass(frozen=True)
class AddressPostureReadout:
    """Measured lumbar/thoracic flexion before and after address refit (#15277)."""

    before_deg: dict[str, float]
    after_deg: dict[str, float]
    bands_deg: dict[str, tuple[float, float]]
    within_bands_before: dict[str, bool]
    within_bands_after: dict[str, bool]
    all_within_bands_after: bool
    closure_m: float
    closure_deg: float
    feet_moved_m: float


def load_address_posture_settings(
    path: Path | None = None,
) -> AddressPostureSettings:
    """Load and validate address posture settings from JSON (#15277).

    Preconditions: ``path`` exists and contains finite ``targets_deg``,
    valid ``[low, high]`` ``bands_deg`` containing each target, and
    ``posture_weight >= 0``.
    """
    config_path = path if path is not None else _DEFAULT_POSTURE_CONFIG
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    raw_targets = raw.get("targets_deg")
    raw_bands = raw.get("bands_deg")
    weight = float(raw.get("posture_weight", -1.0))
    if not isinstance(raw_targets, Mapping) or not raw_targets:
        raise ValueError("address posture config requires non-empty targets_deg")
    if not isinstance(raw_bands, Mapping):
        raise ValueError("address posture config requires bands_deg mapping")
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("posture_weight must be finite and non-negative")
    targets: dict[str, float] = {}
    bands: dict[str, tuple[float, float]] = {}
    for name, val in raw_targets.items():
        t_deg = float(val)
        if not math.isfinite(t_deg):
            raise ValueError(f"target for {name!r} must be finite")
        band_raw = raw_bands.get(name)
        if not isinstance(band_raw, Sequence) or len(band_raw) != 2:
            raise ValueError(f"band for {name!r} must be a 2-element [low, high]")
        low, high = float(band_raw[0]), float(band_raw[1])
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ValueError(f"band for {name!r} must satisfy low <= high")
        if not (low <= t_deg <= high):
            raise ValueError(
                f"target {t_deg} for {name!r} lies outside band [{low}, {high}]"
            )
        targets[str(name)] = t_deg
        bands[str(name)] = (low, high)
    return AddressPostureSettings(
        targets_deg=targets, bands_deg=bands, posture_weight=weight
    )


_DEFAULT_POSTURE_SETTINGS = load_address_posture_settings()
#: Address posture (deg, flexion positive), loaded from ``src/config/address_posture.json``.
ADDRESS_POSTURE_DEG: dict[str, float] = dict(_DEFAULT_POSTURE_SETTINGS.targets_deg)
#: Allowed address bands (deg) from ``src/config/address_posture.json``.
ADDRESS_POSTURE_BANDS_DEG: dict[str, tuple[float, float]] = dict(
    _DEFAULT_POSTURE_SETTINGS.bands_deg
)
#: Default pull of a posture coordinate toward its target (per radian).
POSTURE_WEIGHT: float = _DEFAULT_POSTURE_SETTINGS.posture_weight


def _forearm_joints(handedness: Handedness) -> dict[str, tuple[str, str]]:
    """(wrist joint, elbow joint) names whose anchors give each forearm's line."""
    lead = lead_side(handedness)
    trail = trail_side(handedness)
    return {
        "lead": (f"{lead}WInputX", f"{lead}EInput"),
        "trail": (f"{trail}WInputX", f"{trail}EInput"),
    }


@dataclass(frozen=True)
class ArmRefit:
    """A refitted pose and how well it holds.

    ``q`` is in the spec's ``coordinate_order`` (radians, metres). Offsets and
    closure are of the refitted pose; the ``*_before_*`` fields are the same
    quantities with the original coordinates on the new model.
    ``forearm_to_cuff_deg`` is the angle between each model forearm and the
    forearm direction of the skinned hand it carries.
    """

    q: Array
    club_offset_m: float
    club_turn_deg: float
    closure_m: float
    closure_deg: float
    club_offset_before_m: float
    closure_before_m: float
    forearm_to_cuff_deg: dict[str, float]


class _Model:
    """A spec's MuJoCo model with the few kinematic readings the refit needs."""

    def __init__(self, spec: Mapping[str, Any]) -> None:
        """Build the MuJoCo model and index its coordinates and handedness."""
        xml, _ = export_full_body_mjcf(json.dumps(spec).encode())
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._handedness = subject_handedness(spec)
        self.order = list(spec["coordinate_order"])
        self._address = [
            int(self.model.jnt_qposadr[self.model.joint(name).id])
            for name in self.order
        ]
        self._weld = np.asarray(spec["closure"]["placement_b"], dtype=float)

    def pose(self, q: Array) -> None:
        """Set ``qpos`` in ``coordinate_order`` and run forward kinematics."""
        self.data.qpos[self._address] = q
        mujoco.mj_kinematics(self.model, self.data)

    def _site(self, name: str) -> tuple[Array, Array]:
        """Return world rotation matrix and position vector of site ``name``."""
        site = self.data.site(name)
        return np.array(site.xmat).reshape(3, 3), np.array(site.xpos)

    def club_frame(self) -> tuple[Array, Array]:
        """World rotation and origin of the spec's club frame."""
        rotation, point = self._site(_SITE_ON_CLUB)
        world = rotation @ self._weld[:3, :3].T
        return world, point - world @ self._weld[:3, 3]

    def closure(self) -> tuple[Array, Array]:
        """Weld error: hand point minus club point (m), and the turn (rotvec)."""
        hand_rotation, hand_point = self._site(_SITE_ON_HAND)
        club_rotation, club_point = self._site(_SITE_ON_CLUB)
        turn = Rotation.from_matrix(club_rotation.T @ hand_rotation).as_rotvec()
        return hand_point - club_point, turn

    def forearm_lines(self) -> dict[str, Array]:
        """Unit direction from wrist joint to elbow joint, per hand, world."""
        lines = {}
        for side, (wrist, elbow) in _forearm_joints(self._handedness).items():
            line = self.data.joint(elbow).xanchor - self.data.joint(wrist).xanchor
            lines[side] = line / np.linalg.norm(line)
        return lines


def _angle_deg(a: Array, b: Array) -> float:
    """Angle in degrees between two unit vectors."""
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


def _arm_indices(order: list[str]) -> list[int]:
    """Return coordinate indices belonging to either arm."""
    return [
        i
        for i, name in enumerate(order)
        if name[0] in "LR" and any(key in name for key in ARM_COORDINATE_KEYS)
    ]


def _check_handed_spec(spec: Mapping[str, Any], handedness: Handedness) -> None:
    """Verify ``spec`` has the closure and forearm joints for ``handedness``."""
    trail_suffix = f"{trail_side(handedness)}HandStandoff"
    closure = spec.get("closure")
    body_a = closure.get("body_a", "") if isinstance(closure, Mapping) else ""
    body_b = closure.get("body_b", "") if isinstance(closure, Mapping) else ""
    if not str(body_a).endswith(trail_suffix) or not str(body_b).endswith(
        "Clubface Vector"
    ):
        raise ValueError(
            f"{handedness}-handed skinned arm refit requires a mirrored spec "
            f"with {trail_suffix} closure (#15682)"
        )
    order = set(spec["coordinate_order"])
    needed = {joint for pair in _forearm_joints(handedness).values() for joint in pair}
    missing = sorted(needed - order)
    if missing:
        raise ValueError(
            f"{handedness}-handed skinned arm refit missing forearm "
            f"coordinates: {missing}"
        )


def _checked(
    spec_from: Mapping[str, Any],
    spec_to: Mapping[str, Any],
    q: Array,
    alignment_weight: float,
    also_free: Sequence[str],
    posture: Mapping[str, float],
    posture_weight: float,
) -> tuple[Array, Any]:
    """The start pose and the club, after the preconditions of the refit."""
    order = list(spec_to["coordinate_order"])
    start = np.asarray(q, dtype=float)
    if order != list(spec_from["coordinate_order"]):
        raise ValueError("the two specs do not share a coordinate order")
    if start.shape != (len(order),) or not np.isfinite(start).all():
        raise ValueError(f"q must hold {len(order)} finite coordinate values")
    if not alignment_weight >= 0.0:
        raise ValueError("alignment_weight must be non-negative")
    unknown = [name for name in also_free if name not in order]
    if unknown:
        raise ValueError(f"also_free names unknown coordinates: {unknown}")
    unknown = [name for name in posture if name not in order]
    if unknown or not np.isfinite(list(posture.values())).all():
        raise ValueError(
            f"posture needs finite targets of known coordinates: {unknown}"
        )
    if not posture_weight >= 0.0:
        raise ValueError("posture_weight must be non-negative")
    club = assembly_from_spec(spec_to)
    if club is None:
        raise ValueError("spec has no club to hold")
    if subject_handedness(spec_from) != club.handedness:
        raise ValueError("the two specs do not share handedness")
    _check_handed_spec(spec_from, club.handedness)
    _check_handed_spec(spec_to, club.handedness)
    return start, club


def _free_coordinates(
    spec: Mapping[str, Any], also_free: Sequence[str]
) -> tuple[list[int], Array, Array, Array]:
    """Indices solved for, their bounds (rad) and their pull toward the start."""
    order = list(spec["coordinate_order"])
    free = sorted({*_arm_indices(order), *(order.index(n) for n in also_free)})
    # A trunk coordinate has no hard range; its soft limits bound it here.
    ranges = {
        **spec.get("soft_limits_deg", {}),
        **spec.get("coordinate_ranges_deg", {}),
    }
    low, high = np.radians(
        [ranges.get(order[i], (-180.0, 180.0)) for i in free], dtype=float
    ).T
    stay = np.array(
        [
            _SCAPULA_STAY_WEIGHT if _SCAPULA_KEY in order[i] else _STAY_WEIGHT
            for i in free
        ]
    )
    return free, low, high, stay


def _report(
    q: Array,
    after: tuple[Array, Array, Array, Array],
    before: tuple[Array, Array],
    target: _Model,
    cuffs: Mapping[str, Array],
) -> ArmRefit:
    """The refit's result; ``target`` is still posed at the solution."""
    offset, turn, gap, twist = after
    lines = target.forearm_lines()
    return ArmRefit(
        q=q,
        club_offset_m=float(np.linalg.norm(offset)),
        club_turn_deg=float(np.degrees(np.linalg.norm(turn))),
        closure_m=float(np.linalg.norm(gap)),
        closure_deg=float(np.degrees(np.linalg.norm(twist))),
        club_offset_before_m=float(np.linalg.norm(before[0])),
        closure_before_m=float(np.linalg.norm(before[1])),
        forearm_to_cuff_deg={
            side: _angle_deg(lines[side], cuffs[side]) for side in cuffs
        },
    )


def address_posture(
    settings: AddressPostureSettings | None = None,
) -> dict[str, float]:
    """Configured address posture targets in radians for ``refit_arms_to_club``."""
    targets = settings.targets_deg if settings is not None else ADDRESS_POSTURE_DEG
    return {name: math.radians(deg) for name, deg in targets.items()}


def _foot_positions(model_wrap: _Model, q: Array) -> dict[str, Array]:
    """Return world positions of available foot bodies at ``q``."""
    model_wrap.pose(q)
    positions: dict[str, Array] = {}
    for body_name in _FOOT_BODIES:
        bid = mujoco.mj_name2id(model_wrap.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid >= 0:
            positions[body_name] = np.array(model_wrap.data.xpos[bid], dtype=float)
    return positions


def refit_address_posture(
    spec_from: Mapping[str, Any],
    spec_to: Mapping[str, Any],
    q: Array,
    *,
    settings: AddressPostureSettings | None = None,
    alignment_weight: float = 1.0,
    hold_club: bool = True,
) -> tuple[ArmRefit, AddressPostureReadout]:
    """Refit arms and trunk to configured address posture with before/after readout.

    Args:
        spec_from: Source golfer spec.
        spec_to: Target golfer spec (e.g. with skinned hand wrists).
        q: Starting coordinate vector in ``coordinate_order`` (radians, metres).
        settings: Optional ``AddressPostureSettings``; defaults to
            ``load_address_posture_settings()``.
        alignment_weight: Forearm alignment weight passed to ``refit_arms_to_club``.
        hold_club: Whether to hold the club frame at ``q``'s pose.

    Returns:
        Tuple of ``(ArmRefit, AddressPostureReadout)`` measuring lumbar and
        thoracic flexion before/after against the configured bands and
        verifying zero foot displacement.
    """
    cfg = settings if settings is not None else load_address_posture_settings()
    refit = refit_arms_to_club(
        spec_from,
        spec_to,
        q,
        alignment_weight=alignment_weight,
        hold_club=hold_club,
        posture=address_posture(cfg),
        posture_weight=cfg.posture_weight,
    )
    order = list(spec_to["coordinate_order"])
    start = np.asarray(q, dtype=float)
    before_deg: dict[str, float] = {}
    after_deg: dict[str, float] = {}
    within_before: dict[str, bool] = {}
    within_after: dict[str, bool] = {}
    for name, (low, high) in cfg.bands_deg.items():
        idx = order.index(name)
        b_deg = float(np.degrees(start[idx]))
        a_deg = float(np.degrees(refit.q[idx]))
        before_deg[name] = b_deg
        after_deg[name] = a_deg
        within_before[name] = low <= b_deg <= high
        within_after[name] = low <= a_deg <= high

    target_model = _Model(spec_to)
    feet_before = _foot_positions(target_model, start)
    feet_after = _foot_positions(target_model, refit.q)
    feet_moved_m = max(
        (float(np.linalg.norm(feet_after[k] - feet_before[k])) for k in feet_before),
        default=0.0,
    )
    readout = AddressPostureReadout(
        before_deg=before_deg,
        after_deg=after_deg,
        bands_deg=dict(cfg.bands_deg),
        within_bands_before=within_before,
        within_bands_after=within_after,
        all_within_bands_after=all(within_after.values()),
        closure_m=refit.closure_m,
        closure_deg=refit.closure_deg,
        feet_moved_m=feet_moved_m,
    )
    return refit, readout


def refit_arms_to_club(
    spec_from: Mapping[str, Any],
    spec_to: Mapping[str, Any],
    q: Array,
    *,
    alignment_weight: float = 1.0,
    hold_club: bool = True,
    also_free: Sequence[str] = (),
    posture: Mapping[str, float] | None = None,
    posture_weight: float = POSTURE_WEIGHT,
) -> ArmRefit:
    """Arm coordinates on ``spec_to`` that put the club where ``q`` had it.

    The club's target is its frame on ``spec_from`` at ``q``, carried by the
    lead arm. ``alignment_weight`` scales the pull of each forearm toward its
    skinned hand's forearm direction (per radian, against a millimetre of
    club error counted as 1); ``0`` leaves the spare freedom near ``q``.
    ``hold_club=False`` drops the club target, so both arms may carry the club
    to wherever the trail hand closes nearest ``q``: the way to close a pose
    that was never closed, such as a spec's address seed.

    ``also_free`` names further coordinates solved with the arms, for
    example the trunk's flexion: the skinned wrists sit nearer the shoulders
    than the joints they replace, so arms alone must bend at the elbow.

    ``posture`` gives coordinates an angle (rad) to sit at (#15277): solved
    with the arms, pulled there by ``posture_weight`` in place of toward ``q``.

    Preconditions: both specs share ``coordinate_order`` and handedness, hold a
    club, and match the mirrored left-handed structure when left-handed; ``q``
    has one finite value per coordinate; ``alignment_weight >= 0``; every
    ``also_free`` and ``posture`` name is a coordinate, posture targets are
    finite and ``posture_weight >= 0`` (``ValueError`` otherwise).
    Postconditions: only arm, ``also_free`` and ``posture`` coordinates differ
    from ``q``; each lies inside its ``coordinate_ranges_deg`` or, without
    one, its ``soft_limits_deg``.
    """
    posture = dict(posture or {})
    start, club = _checked(
        spec_from, spec_to, q, alignment_weight, also_free, posture, posture_weight
    )
    source, target = _Model(spec_from), _Model(spec_to)
    source.pose(start)
    club_rotation, club_origin = source.club_frame()
    cuffs = {
        side: club_rotation @ along
        for side, (_, along) in forearm_reach_m(
            club, spec_grip_pose(spec_to), handedness=club.handedness
        ).items()
    }
    arms, low, high, stay = _free_coordinates(spec_to, (*also_free, *posture))
    order = list(spec_to["coordinate_order"])
    rest = start[arms].copy()  # where each solved coordinate is pulled to
    for name, angle in posture.items():
        at = arms.index(order.index(name))
        rest[at], stay[at] = angle, posture_weight
    problem = _RefitProblem(
        start=start,
        arms=arms,
        club_rotation=club_rotation,
        club_origin=club_origin,
        cuffs=cuffs,
        low=low,
        high=high,
        rest=rest,
        stay=stay,
    )
    return _solve_refit(
        target,
        problem,
        alignment_weight=alignment_weight,
        hold_club=hold_club,
    )


@dataclass(frozen=True)
class _RefitProblem:
    """Kinematics targets, bounds, and coordinate pulls for ``_solve_refit``."""

    start: Array
    arms: list[int]
    club_rotation: Array
    club_origin: Array
    cuffs: Mapping[str, Array]
    low: Array
    high: Array
    rest: Array
    stay: Array


def _solve_refit(
    target: _Model,
    problem: _RefitProblem,
    *,
    alignment_weight: float,
    hold_club: bool,
) -> ArmRefit:
    """Solve the two-pass bounded least-squares arm refit and build the report."""
    start = problem.start
    arms = problem.arms
    club_rotation = problem.club_rotation
    club_origin = problem.club_origin
    cuffs = problem.cuffs
    low, high = problem.low, problem.high

    def errors(x: Array) -> tuple[Array, Array, Array, Array]:
        """Club offset, club turn, weld gap, and weld twist at ``x``."""
        pose = start.copy()
        pose[arms] = x
        target.pose(pose)
        rotation, origin = target.club_frame()
        turn = Rotation.from_matrix(club_rotation.T @ rotation).as_rotvec()
        gap, twist = target.closure()
        return origin - club_origin, turn, gap, twist

    held = 1.0 if hold_club else 0.0

    def residuals(x: Array, stiffness: float) -> Array:
        """Weighted least-squares residual vector at ``x`` and ``stiffness``."""
        offset, turn, gap, twist = errors(x)
        lines = target.forearm_lines()
        # The difference of unit vectors grows with the angle all the way to
        # 180 degrees; a cross product would fall again past 90.
        pull = [lines[side] - cuffs[side] for side in sorted(cuffs)]
        return np.concatenate(
            [
                held * stiffness * offset / _POSITION_SCALE_M,
                held * stiffness * turn / _TURN_SCALE_RAD,
                stiffness * gap / _POSITION_SCALE_M,
                stiffness * twist / _TURN_SCALE_RAD,
                np.concatenate(pull) * alignment_weight,
                (x - problem.rest) * problem.stay,
            ]
        )

    first = np.clip(start[arms], low + 1e-9, high - 1e-9)
    offset_before, _, gap_before, _ = errors(start[arms])
    # Two passes: the first balances closing against the forearm pull, the
    # second holds that balance and closes the club and the weld tightly.
    solved = least_squares(
        residuals, first, bounds=(low, high), max_nfev=_MAX_EVALUATIONS, args=(1.0,)
    )
    solved = least_squares(
        residuals,
        np.clip(solved.x, low + 1e-9, high - 1e-9),
        bounds=(low, high),
        max_nfev=_MAX_EVALUATIONS,
        args=(_CLOSING_STIFFNESS,),
    )
    refitted = start.copy()
    refitted[arms] = solved.x
    after = errors(solved.x)
    return _report(refitted, after, (offset_before, gap_before), target, cuffs)
