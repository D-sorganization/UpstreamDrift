"""Bring the best-match delivery face down onto a teed ball (#16055).

The committed best-match rollout leaves the face about 90 mm above the
tee at its post-top pass, so the export reports ``closest approach, no
contact``. This module moves the arm coordinates and the two trunk flexion
angles so that pass meets the ball, and it keeps the trail hand on the grip
offset it already had. Root and legs are not in the solve, so the foot
contact (and the ground reaction read from it) is untouched.

The ball sits mid tee band (``ball_strike_settings.json``, driver 35-55 mm,
#16386), the band the strike placement holds it in: aiming at the 4-inch
rules ceiling left the face 48 mm above it, recorded as a miss.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.contracts import ensure, require
from src.shared.python.model_appearance.ball import BALL_RADIUS_M
from src.shared.python.model_appearance.ball_strike import load_ball_strike_settings
from src.shared.python.model_appearance.club_face import top_of_backswing_index
from src.tools.native_viewer_export.club_pose import ClubPoseModel
from src.tools.native_viewer_export.core import SwingInput

logger = logging.getLogger(__name__)

Array = NDArray[np.float64]
_ARM_MARKS = ("EInput", "FInput", "ScapInput", "SInput", "WInput")
_TRAIL_HAND_SUFFIX = "RHandStandoff"
#: Shoulder Euler angles have no per-axis anatomical range
#: (``range_of_motion``); the cap only stops the gimbal from winding.
_SHOULDER_CAP_RAD = math.radians(20.0)
#: Trunk flexion the solve may add or remove per spine joint ("staying down"):
#: 8 degrees each is what the best-match pass needs to reach a band tee after
#: the pelvis drop of ``weight_shift``.
_TRUNK_FLEXION = ("lumbar_flexion", "thoracic_flexion")
_TRUNK_CAP_RAD = math.radians(8.0)
_CONTACT_GAP_M = 2e-3
_HAND_GAP_M = 5e-3
_FD_EPS = 1e-3
_STEP_CAP_RAD = math.radians(4.0)
_SOLVE_STEPS = 22
_DAMP = 1e-4
_HAND_WEIGHT = 0.35
_BEFORE_S = 0.12
#: Impact zone (s before/after contact) solved frame by frame onto a straight
#: face path through the ball along the target line, at the swing's attack
#: angle and speed: one frame's joint offset blended over its neighbours
#: bends the fast face path, and the captured path turns from 17 deg
#: out-to-in to 7 deg in-to-out within 8 ms. 6 ms covers the impact state's
#: six-sample stencil; after contact the arms cannot follow the line longer.
_ZONE_BEFORE_S = 0.006
_ZONE_AFTER_S = 0.002
_AFTER_S = 0.05
_STRIDE = 4
_TASK_WEIGHT = np.array([1.0, 1.0, 1.0, _HAND_WEIGHT, _HAND_WEIGHT, _HAND_WEIGHT])


def _is_arm(name: str) -> bool:
    """True for a lead or trail arm coordinate, including the shoulder gimbal."""
    return name[:1] in "LR" and any(mark in name for mark in _ARM_MARKS)


def _in_solve(name: str) -> bool:
    """True for a coordinate the delivery solve moves: arms and trunk flexion."""
    return _is_arm(name) or name in _TRUNK_FLEXION


def _cap_rad(name: str) -> float:
    """Largest move from the sample of a coordinate without a stated range."""
    return _TRUNK_CAP_RAD if name in _TRUNK_FLEXION else _SHOULDER_CAP_RAD


def _trail_hand(spec: Mapping[str, Any]) -> str | None:
    """Body whose name ends in the trail-hand standoff, if the spec has one."""
    bodies = spec.get("bodies")
    if not isinstance(bodies, list):
        return None
    for body in bodies:
        if isinstance(body, dict) and str(body.get("name", "")).endswith(
            _TRAIL_HAND_SUFFIX
        ):
            return str(body["name"])
    return None


def _ranges_rad(spec: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    """Stated coordinate ranges, in radians. Absent names are shoulder gimbals.

    Raises ``ValueError`` when a stated range is not a pair of numbers.
    """
    raw = spec.get("coordinate_ranges_deg")
    if not isinstance(raw, dict):
        return {}
    ranges: dict[str, tuple[float, float]] = {}
    for name, pair in raw.items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"coordinate range for {name} must be a pair")
        ranges[str(name)] = (
            math.radians(float(pair[0])),
            math.radians(float(pair[1])),
        )
    return ranges


def _limits(
    name: str, base: float, ranges: dict[str, tuple[float, float]]
) -> tuple[float, float]:
    """Inclusive limits that always contain ``base``.

    A sample already outside a stated range may move back in, not further out.
    A shoulder gimbal or trunk flexion stays within its cap of ``base``.
    """
    if name in ranges:
        lo, hi = ranges[name]
        return min(lo, base), max(hi, base)
    return base - _cap_rad(name), base + _cap_rad(name)


def _pose(
    model: ClubPoseModel, order: list[str], row: Array, trail_hand: str
) -> tuple[Array, Array, Array, Array]:
    """Face centre, unit normal, grip midpoint and trail-hand origin."""
    coords = dict(zip(order, map(float, row), strict=True))
    face = model.face_world(coords)
    grip = np.asarray(model.grip_midpoint_world(coords), dtype=float)
    hand = np.asarray(
        model.body_positions(coords, [trail_hand])[trail_hand], dtype=float
    )
    normal = np.asarray(face.normal, dtype=float)
    return np.asarray(face.centre_m, dtype=float), normal, grip, hand


def delivery_tee_height_m(head: str) -> float:
    """Tee height (m) the delivery aims at: the middle of ``head``'s tee band."""
    band = load_ball_strike_settings().tee_band_m(head)
    tee = 0.5 * (band.min_m + band.max_m)
    ensure(band.min_m <= tee <= band.max_m, "tee must lie in the band", tee)
    return tee


def _teed_ball(address_centre: Array, ground_m: float, tee_m: float) -> Array:
    """Ball centre at the address plan position on a ``tee_m`` tee."""
    require(math.isfinite(tee_m) and tee_m >= 0.0, "tee must be >= 0", tee_m)
    return np.array(
        [
            float(address_centre[0]),
            float(address_centre[1]),
            ground_m + BALL_RADIUS_M + tee_m,
        ]
    )


def _task(
    centre: Array,
    normal: Array,
    grip: Array,
    hand: Array,
    ball: Array,
    offset: Array,
    goal: Array | None = None,
) -> Array:
    """Face error (to ``goal``, else contact with ``ball``), then the trail hand's."""
    target = ball - BALL_RADIUS_M * normal if goal is None else goal
    face_error = target - centre
    hand_error = (grip + offset) - hand
    return np.concatenate([face_error, hand_error])


def _delivery_index(
    model: ClubPoseModel,
    order: list[str],
    q: Array,
    times: Array,
    trail_hand: str,
    ball: Array,
) -> int | None:
    """Full-resolution index of the post-top pass nearest ``ball``, or None."""
    rows = np.arange(0, q.shape[0], _STRIDE)
    centres = np.vstack([_pose(model, order, q[int(i)], trail_hand)[0] for i in rows])
    try:
        top = top_of_backswing_index(times[rows], centres)
    except ValueError:
        return None
    post = centres[top:]
    nearest = int(rows[top + int(np.argmin(np.linalg.norm(post - ball, axis=1)))])
    lo = max(int(rows[top]), nearest - _STRIDE)
    hi = min(q.shape[0] - 1, nearest + _STRIDE)
    best, gap = nearest, math.inf
    for index in range(lo, hi + 1):
        centre = _pose(model, order, q[index], trail_hand)[0]
        distance = float(np.linalg.norm(centre - ball))
        if distance < gap:
            best, gap = index, distance
    return best


def _tracked(pose: tuple[Array, Array, Array, Array]) -> tuple[Array, Array]:
    """Face centre and trail-hand offset from the grip, the two solved points."""
    centre, _normal, grip, hand = pose
    return centre, hand - grip


@dataclass(frozen=True)
class _SolveContext:
    """Static per-swing inputs shared by every frame solve."""

    model: ClubPoseModel
    order: list[str]
    arms: list[int]
    ranges: dict[str, tuple[float, float]]
    trail_hand: str


@dataclass(frozen=True)
class _FrameTarget:
    """Per-frame solve target: ball, trail-hand offset, optional path goal."""

    ball: Array
    offset: Array
    goal: Array | None = None
    base: Array | None = None


def _solve_frame(ctx: _SolveContext, row: Array, target: _FrameTarget) -> Array | None:
    """``row`` with the face on ``target.ball`` (or ``target.goal``), or None.

    The step follows the face centre and the trail-hand grip offset. The face
    target is recomputed from the normal at the start of each step. A solve
    that meets the face and loses the hand is refused.
    """
    model, order, arms = ctx.model, ctx.order, ctx.arms
    ranges, trail_hand = ctx.ranges, ctx.trail_hand
    ball, offset, goal = target.ball, target.offset, target.goal
    solved = np.array(row, dtype=float, copy=True)
    limit_base = row if target.base is None else target.base  # caps from sample

    def residual(pose: tuple[Array, Array, Array, Array]) -> Array:
        centre, normal, grip, hand = pose
        return _task(centre, normal, grip, hand, ball, offset, goal)

    for _ in range(_SOLVE_STEPS):
        pose = _pose(model, order, solved, trail_hand)
        error = residual(pose)
        if float(np.linalg.norm(error[:3])) <= _CONTACT_GAP_M:
            if float(np.linalg.norm(error[3:])) > _HAND_GAP_M:
                return None
            return solved
        centre, hand_offset = _tracked(pose)
        columns = []
        for joint in arms:
            probe = solved.copy()
            probe[joint] += _FD_EPS
            probed_centre, probed_offset = _tracked(
                _pose(model, order, probe, trail_hand)
            )
            columns.append(
                np.concatenate([probed_centre - centre, probed_offset - hand_offset])
            )
        jacobian = np.array(columns, dtype=float).T / _FD_EPS
        weighted = jacobian.T * _TASK_WEIGHT
        step = np.linalg.solve(
            weighted @ jacobian + _DAMP * np.eye(len(arms)),
            weighted @ error,
        )
        peak = float(np.max(np.abs(step)))
        if peak > _STEP_CAP_RAD:
            step *= _STEP_CAP_RAD / peak
        solved[arms] += step
        for joint in arms:
            lo, hi = _limits(order[joint], float(limit_base[joint]), ranges)
            solved[joint] = float(np.clip(solved[joint], lo, hi))
    pose = _pose(model, order, solved, trail_hand)
    error = residual(pose)
    if (
        float(np.linalg.norm(error[:3])) <= _CONTACT_GAP_M
        and float(np.linalg.norm(error[3:])) <= _HAND_GAP_M
    ):
        return solved
    return None


def _blend(times: Array, centre_s: float) -> Array:
    """Raised-cosine weight, 1 at ``centre_s`` and 0 outside the delivery window."""
    weight = np.zeros(times.shape[0], dtype=float)
    rise = (times >= centre_s - _BEFORE_S) & (times <= centre_s)
    u = (times[rise] - (centre_s - _BEFORE_S)) / _BEFORE_S
    weight[rise] = 0.5 - 0.5 * np.cos(np.pi * u)
    fall = (times > centre_s) & (times <= centre_s + _AFTER_S)
    u = (times[fall] - centre_s) / _AFTER_S
    weight[fall] = 0.5 + 0.5 * np.cos(np.pi * u)
    return weight


def _apply(
    q: Array,
    solved: dict[int, Array],
    arms: list[int],
    order: list[str],
    ranges: dict[str, tuple[float, float]],
    times: Array,
) -> Array:
    """Solved zone rows, with their end offsets blended in before and after."""
    first, last = min(solved), max(solved)
    before = np.where(times < times[first], _blend(times, float(times[first])), 0.0)
    after = np.where(times > times[last], _blend(times, float(times[last])), 0.0)
    out = np.array(q, dtype=float, copy=True)
    out[:, arms] += before[:, None] * (solved[first] - q[first])[arms]
    out[:, arms] += after[:, None] * (solved[last] - q[last])[arms]
    for joint in arms:
        base = q[:, joint]
        if order[joint] in ranges:
            lo_r, hi_r = ranges[order[joint]]
            lo, hi = np.minimum(lo_r, base), np.maximum(hi_r, base)
        else:
            lo, hi = base - _cap_rad(order[joint]), base + _cap_rad(order[joint])
        out[:, joint] = np.clip(out[:, joint], lo, hi)
    for index, row in solved.items():
        out[index, arms] = row[arms]
    return out


def _solve_zone(
    model: ClubPoseModel,
    order: list[str],
    q: Array,
    times: Array,
    delivery: int,
    arms: list[int],
    trail_hand: str,
    ball: Array,
) -> dict[int, Array] | None:
    """Rows of the impact zone: the face on the ball, then on a straight path.

    The delivery frame is solved onto the ball; every other zone frame puts
    the face on the line through that contact along the address target
    direction, pitched by the swing's attack angle, at its pre-contact speed.
    ``None`` when a frame cannot be solved.
    """
    ranges = _ranges_rad(model.spec)
    ctx = _SolveContext(model, order, arms, ranges, trail_hand)
    _centre, _normal, grip, hand = _pose(model, order, q[delivery], trail_hand)
    first = _solve_frame(ctx, q[delivery], _FrameTarget(ball, hand - grip))
    if first is None:
        return None
    gap = times - times[delivery]
    zone = np.nonzero((gap >= -_ZONE_BEFORE_S) & (gap <= _ZONE_AFTER_S))[0]
    lo, hi = int(zone.min()), delivery + 1
    chord = (
        _pose(model, order, q[hi], trail_hand)[0]
        - _pose(model, order, q[lo], trail_hand)[0]
    )
    speed = float(np.linalg.norm(chord)) / float(times[hi] - times[lo])
    pitch = math.atan2(float(chord[2]), float(np.linalg.norm(chord[:2])))
    aim = np.asarray(_pose(model, order, q[0], trail_hand)[1], dtype=float)[:2]
    aim /= np.linalg.norm(aim)
    line = np.array(
        [aim[0] * math.cos(pitch), aim[1] * math.cos(pitch), math.sin(pitch)]
    )
    contact = _pose(model, order, first, trail_hand)[0]
    solved = {delivery: first}
    for side in (zone[zone > delivery], zone[zone < delivery][::-1]):
        prev = delivery
        for index in map(int, side):
            row = q[index].copy()
            row[arms] += (solved[prev] - q[prev])[arms]  # warm start
            _c, _n, g, h = _pose(model, order, q[index], trail_hand)
            goal = contact + speed * float(times[index] - times[delivery]) * line
            row = _solve_frame(ctx, row, _FrameTarget(ball, h - g, goal, q[index]))
            if row is None:
                return None
            solved[index], prev = row, index
    return solved


def align_delivery_swing(swing: SwingInput) -> SwingInput:
    """``swing`` whose post-top face pass meets a ball on its band tee.

    Preconditions: ``swing`` is a :class:`SwingInput`. A spec without a club,
    a trail hand or a backswing is returned unchanged, as is a pass that
    already meets the ball or an arm solve that cannot reach it inside the
    stated ranges and the shoulder cap.

    Postcondition: root, leg and non-flexion trunk samples are unchanged. When the result
    is a different pose, the delivery face is within :data:`_CONTACT_GAP_M`
    of the teed ball and the trail hand is within :data:`_HAND_GAP_M` of
    the grip offset it had before the solve.
    """
    if not isinstance(swing, SwingInput):
        raise TypeError(f"swing must be a SwingInput, got {type(swing).__name__}")
    try:
        model = ClubPoseModel(swing.bundle.spec_bytes)
    except (ImportError, ValueError, KeyError, TypeError):
        return swing
    trail_hand = _trail_hand(model.spec)
    order = list(swing.bundle.coordinate_order)
    q = np.asarray(swing.q, dtype=float)
    require(
        q.ndim == 2 and q.shape[1] == len(order),
        "q must match the coordinate order",
        q.shape,
    )
    arms = [index for index, name in enumerate(order) if _in_solve(name)]
    if trail_hand is None or not arms or q.shape[0] < 8:
        return swing
    times = np.array([swing.time_s(i) for i in range(q.shape[0])])
    ball = _teed_ball(
        _pose(model, order, q[0], trail_hand)[0],
        model.ground_height_m,
        delivery_tee_height_m(model.head_alias),
    )
    delivery = _delivery_index(model, order, q, times, trail_hand, ball)
    if delivery is None:
        return swing
    centre, normal, grip, hand = _pose(model, order, q[delivery], trail_hand)
    before = float(np.linalg.norm((ball - BALL_RADIUS_M * normal) - centre))
    if before <= _CONTACT_GAP_M:
        return swing
    solved = _solve_zone(model, order, q, times, delivery, arms, trail_hand, ball)
    if solved is None:
        return swing
    ranges = _ranges_rad(model.spec)
    aligned = _apply(q, solved, arms, order, ranges, times)
    frozen = [index for index in range(len(order)) if index not in set(arms)]
    after_pose = _pose(model, order, aligned[delivery], trail_hand)
    after = float(np.linalg.norm(_task(*after_pose, ball, hand - grip)[:3]))
    hand_gap = float(np.linalg.norm(_task(*after_pose, ball, hand - grip)[3:]))
    ensure(after <= _CONTACT_GAP_M, "delivery face must meet the teed ball", after)
    ensure(hand_gap <= _HAND_GAP_M, "trail hand must keep its grip offset", hand_gap)
    ensure(
        bool(np.array_equal(aligned[:, frozen], q[:, frozen])),
        "delivery alignment must not move the root, legs or trunk turn",
    )
    logger.info(
        "delivery face aligned from %.0f mm to %.1f mm", before * 1e3, after * 1e3
    )
    return replace(swing, q=aligned)
