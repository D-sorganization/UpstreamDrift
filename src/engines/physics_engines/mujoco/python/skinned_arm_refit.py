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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, least_squares
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.mujoco.python.address_posture_settings import (
    load_address_posture_settings,
    posture_targets_rad,
)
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
_ELBOW_KEY = "EInput"
_WRIST_KEY = "WInput"
_SITE_ON_HAND, _SITE_ON_CLUB = "native_closure_a", "native_closure_b"
#: Residual scales: a millimetre of position counts like 5 mrad of turn.
_POSITION_SCALE_M, _TURN_SCALE_RAD = 1e-3, 5e-3
#: Pull of each arm coordinate toward the pose it came from (per radian).
_STAY_WEIGHT = 0.05
#: The same for the shoulder blades, held much harder: left free, the solver
#: shrugs a shoulder up to line a forearm with its hand.
_SCAPULA_KEY, _SCAPULA_STAY_WEIGHT = "ScapInput", 2.0
#: The shoulder's axial coordinate (humeral twist) and its pull toward the
#: pose it came from (per radian, #15297). With the elbow bent the twist is
#: spare freedom: left at ``_STAY_WEIGHT`` the forearm pull spends some sixty
#: degrees of it on the trail arm. Twice the forearm pull keeps it near the fit.
_HUMERAL_TWIST_KEY, HUMERAL_TWIST_WEIGHT = "SInputZ", 2.0
_MAX_EVALUATIONS = 600
#: Factor on the club and weld errors in the second, closing pass.
_CLOSING_STIFFNESS = 1000.0
#: Address posture (deg, flexion positive), owner 2026-11-18 (#15277): the lower
#: back near neutral and a slight forward bend in the thoracic region, not an
#: arch in the lumbar joint. Pass ``address_posture()`` as ``posture``.
ADDRESS_POSTURE_DEG: dict[str, float] = load_address_posture_settings()["targets_deg"]
#: Default pull of a posture coordinate toward its target (per radian): a
#: degree off counts like a third of a millimetre of club error, far more than
#: the forearm pull, far less than closing the hands.
POSTURE_WEIGHT: float = load_address_posture_settings()["posture_weight"]


def isb_address_arm_priors_deg() -> dict[str, float]:
    """ISB address priors (deg) for arm DOFs from the #15297 norms; lazy import."""
    from src.shared.python.motion_matching.address_position_audit import (
        load_golf_address_joint_norms,
    )

    norms = load_golf_address_joint_norms()
    return {
        k: v.norm_deg
        for k, v in norms.items()
        if "shoulder_axial" in k or "elbow" in k or "wrist" in k
    }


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


@dataclass(frozen=True)
class RefitOptions:
    """Tuning for :func:`refit_arms_to_club`, grouped to keep its signature small."""

    alignment_weight: float = 1.0
    hold_club: bool = True
    also_free: Sequence[str] = ()
    posture: Mapping[str, float] | None = None
    posture_weight: float = POSTURE_WEIGHT
    twist_weight: float = HUMERAL_TWIST_WEIGHT
    bent_trail_elbow_start_deg: float | None = None


def _resolve_options(
    options: RefitOptions | None, legacy: Mapping[str, Any]
) -> RefitOptions:
    """Merge the grouped ``options`` with legacy keyword arguments."""
    fields = {
        "alignment_weight",
        "hold_club",
        "also_free",
        "posture",
        "posture_weight",
        "twist_weight",
        "bent_trail_elbow_start_deg",
    }
    unknown = sorted(set(legacy) - fields)
    if unknown:
        raise TypeError(
            f"unexpected keyword argument(s) for refit_arms_to_club: {unknown}"
        )
    base = options if options is not None else RefitOptions()
    return replace(base, **dict(legacy)) if legacy else base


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

    def body_points(self, names: Sequence[str]) -> Array:
        """World origins (m) of the named bodies, one row each."""
        return np.array([self.data.body(name).xpos for name in names])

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


def _stay_weight(name: str, twist_weight: float) -> float:
    """Pull of coordinate ``name`` toward the pose it came from (per radian)."""
    if _SCAPULA_KEY in name:
        return _SCAPULA_STAY_WEIGHT
    if _HUMERAL_TWIST_KEY in name:
        return twist_weight
    return _STAY_WEIGHT


def coordinate_limits_deg(spec: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """Declared (low, high) degree band per coordinate; the range beats a soft limit."""
    return {
        **spec.get("soft_limits_deg", {}),
        **spec.get("coordinate_ranges_deg", {}),
    }


def _wrist_joint_frames(
    spec: Mapping[str, Any],
) -> dict[str, tuple[Array, tuple[str, ...]]]:
    """Map each wrist joint child body to its follower rotation and coordinates."""
    frames: dict[str, tuple[Array, tuple[str, ...]]] = {}
    for joint in spec.get("joints", ()):
        coords = tuple(
            str(prim["coordinate"])
            for prim in joint.get("primitives", ())
            if _WRIST_KEY in str(prim.get("coordinate", ""))
        )
        if not coords:
            continue
        follower = np.asarray(joint["child_to_follower"], dtype=np.float64)
        frames[str(joint["child"])] = (follower[:3, :3], coords)
    return frames


def _rotated_wrist_coordinates(
    spec_from: Mapping[str, Any], spec_to: Mapping[str, Any]
) -> frozenset[str]:
    """Wrist coordinates whose joint follower frame turned from ``spec_from`` to ``spec_to``.

    When ``align_wrist_zero_to_forearm_cuffs`` turns a wrist joint's zero onto
    the skinned cuff, the numeric wrist angles from ``spec_from`` live in the
    old frame. Returning those coordinate names lets the refit start and pull
    them from aligned neutral (0 rad) instead of the old unaligned angles.
    """
    before = _wrist_joint_frames(spec_from)
    after = _wrist_joint_frames(spec_to)
    rotated: list[str] = []
    for child, (rot_to, coords) in after.items():
        if child not in before:
            continue
        rot_from, _ = before[child]
        if not np.allclose(rot_from, rot_to, atol=1e-6):
            rotated.extend(coords)
    return frozenset(rotated)


def _free_coordinates(
    spec: Mapping[str, Any], also_free: Sequence[str], twist_weight: float
) -> tuple[list[int], Array, Array, Array]:
    """Indices solved for, their bounds (rad) and their pull toward the start."""
    order = list(spec["coordinate_order"])
    free = sorted({*_arm_indices(order), *(order.index(n) for n in also_free)})
    # A trunk coordinate has no hard range; its soft limits bound it here.
    ranges = coordinate_limits_deg(spec)
    low, high = np.radians(
        [ranges.get(order[i], (-180.0, 180.0)) for i in free], dtype=float
    ).T
    stay = np.array([_stay_weight(order[i], twist_weight) for i in free])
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


def body_positions_m(spec: Mapping[str, Any], q: Array, names: Sequence[str]) -> Array:
    """World origins (m) of the named bodies of ``spec`` posed at ``q``."""
    model = _Model(spec)
    model.pose(np.asarray(q, dtype=float))
    return model.body_points(names)


def address_posture() -> dict[str, float]:
    """The address posture targets (settings) in radians, as the refit takes them."""
    return dict(posture_targets_rad())


def refit_arms_to_club(
    spec_from: Mapping[str, Any],
    spec_to: Mapping[str, Any],
    q: Array,
    options: RefitOptions | None = None,
    **legacy: Any,
) -> ArmRefit:
    """Arm coordinates on ``spec_to`` that put the club where ``q`` had it.

    Tuning lives in ``options`` (:class:`RefitOptions`); the same names as
    keyword arguments are still accepted. The club's target is its frame on
    ``spec_from`` at ``q``, carried by the lead arm. ``alignment_weight``
    scales the pull of each forearm toward its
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

    ``twist_weight`` pulls each shoulder's axial coordinate toward ``q``
    (#15297), so the forearm pull cannot twist an upper arm away from the
    fit; ``0.05`` gives the earlier, nearly free twist.

    ``bent_trail_elbow_start_deg`` solves a second time with the trail elbow
    started at least that far bent and keeps the solution with the lower cost (#15251):
    from a nearly straight one it can settle in a worse, overextended solution.
    The lead elbow keeps its start, because a lead arm is straight at impact.

    When ``spec_to`` rotates a wrist joint's ``child_to_follower`` frame
    relative to ``spec_from`` (for example after
    :func:`skinned_hand_wrists.align_wrist_zero_to_forearm_cuffs`), those
    wrist coordinates start and pull toward ``0.0`` rad (the aligned cuff
    neutral) unless overridden by ``posture``, rather than toward ``q``'s
    unaligned numeric angles.

    Preconditions: both specs share ``coordinate_order`` and handedness, hold a
    club, and match the mirrored left-handed structure when left-handed; ``q``
    has one finite value per coordinate; ``alignment_weight >= 0``; every
    ``also_free`` and ``posture`` name is a coordinate, posture targets are
    finite, ``posture_weight >= 0`` and ``twist_weight >= 0``;
    ``bent_trail_elbow_start_deg`` is ``None`` or finite and positive
    (``ValueError`` otherwise).
    Postconditions: only arm, ``also_free`` and ``posture`` coordinates differ
    from ``q``; each lies inside its ``coordinate_ranges_deg`` or, without
    one, its ``soft_limits_deg``.
    """
    opts = _resolve_options(options, legacy)
    if not opts.twist_weight >= 0.0:
        raise ValueError("twist_weight must be non-negative")
    bend = opts.bent_trail_elbow_start_deg
    if bend is not None and not (np.isfinite(bend) and bend > 0.0):
        raise ValueError("bent_trail_elbow_start_deg must be finite and positive")
    posture = dict(opts.posture or {})
    start, club = _checked(
        spec_from,
        spec_to,
        q,
        opts.alignment_weight,
        opts.also_free,
        posture,
        opts.posture_weight,
    )
    problem = _build_refit_problem(spec_from, spec_to, start, club, opts)
    return _solve_refit(
        _Model(spec_to),
        problem,
        alignment_weight=opts.alignment_weight,
        hold_club=opts.hold_club,
        bent_start_deg={}
        if bend is None
        else {f"{trail_side(club.handedness)}{_ELBOW_KEY}": bend},
    )


def _build_refit_problem(
    spec_from: Mapping[str, Any],
    spec_to: Mapping[str, Any],
    start: Array,
    club: Any,
    opts: RefitOptions,
) -> _RefitProblem:
    """Assemble target club frame, forearm cuffs, bounds, and pull targets."""
    posture = dict(opts.posture or {})
    source = _Model(spec_from)
    source.pose(start)
    club_rotation, club_origin = source.club_frame()
    cuffs = {
        side: club_rotation @ along
        for side, (_, along) in forearm_reach_m(
            club, spec_grip_pose(spec_to), handedness=club.handedness
        ).items()
    }
    arms, low, high, stay = _free_coordinates(
        spec_to, (*opts.also_free, *posture), opts.twist_weight
    )
    order = list(spec_to["coordinate_order"])
    initial = start[arms].copy()
    rotated_wrists = _rotated_wrist_coordinates(spec_from, spec_to)
    for at, coord_index in enumerate(arms):
        if order[coord_index] in rotated_wrists:
            initial[at] = 0.0
    rest = initial.copy()  # where each solved coordinate is pulled to
    for name, angle in posture.items():
        at = arms.index(order.index(name))
        rest[at], stay[at] = angle, opts.posture_weight
    return _RefitProblem(
        start=start,
        initial=initial,
        arms=arms,
        club_rotation=club_rotation,
        club_origin=club_origin,
        cuffs=cuffs,
        low=low,
        high=high,
        rest=rest,
        stay=stay,
    )


@dataclass(frozen=True)
class _RefitProblem:
    """Kinematics targets, bounds, and coordinate pulls for ``_solve_refit``."""

    start: Array
    initial: Array
    arms: list[int]
    club_rotation: Array
    club_origin: Array
    cuffs: Mapping[str, Array]
    low: Array
    high: Array
    rest: Array
    stay: Array


def _solver_starts(
    order: Sequence[str], problem: _RefitProblem, bent_start_deg: Mapping[str, float]
) -> list[Array]:
    """Start points inside the bounds: the pose itself, then one with elbows bent.

    ``bent_start_deg`` gives the least flexion of named elbow coordinates in the
    second start, which is left out when it would repeat the first.
    """
    low, high = problem.low + 1e-9, problem.high - 1e-9
    own = np.clip(problem.initial, low, high)
    bent = own.copy()
    for name, flexion in bent_start_deg.items():
        at = problem.arms.index(order.index(name))
        bent[at] = min(own[at], -np.radians(flexion))  # flexion is negative
    bent = np.clip(bent, low, high)
    return [own] if np.array_equal(bent, own) else [own, bent]


def _solve_refit(
    target: _Model,
    problem: _RefitProblem,
    *,
    alignment_weight: float,
    hold_club: bool,
    bent_start_deg: Mapping[str, float],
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

    offset_before, _, gap_before, _ = errors(start[arms])

    def solve(first: Array) -> OptimizeResult:
        """Two passes: the first balances closing against the forearm pull, the
        second holds that balance and closes the club and the weld tightly."""
        balanced = least_squares(
            residuals, first, bounds=(low, high), max_nfev=_MAX_EVALUATIONS, args=(1.0,)
        )
        return least_squares(
            residuals,
            np.clip(balanced.x, low + 1e-9, high - 1e-9),
            bounds=(low, high),
            max_nfev=_MAX_EVALUATIONS,
            args=(_CLOSING_STIFFNESS,),
        )

    starts = _solver_starts(target.order, problem, bent_start_deg)
    solved = min((solve(first) for first in starts), key=lambda result: result.cost)
    refitted = start.copy()
    refitted[arms] = solved.x
    after = errors(solved.x)
    return _report(refitted, after, (offset_before, gap_before), target, cuffs)
