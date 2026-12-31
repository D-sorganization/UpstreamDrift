"""Refit every frame of a swing onto the moved skinned wrists (#15251 item 3).

``skinned_hand_wrists.apply_skinned_hand_wrists`` moves the wrist joints onto
the skinned hands' wrists; a swing fitted before that revision carries the club
centimetres off and leaves the wrist anchor open at every frame, not only at
address. :func:`refit_arms_over_swing` runs the single-pose refit of
:mod:`skinned_arm_refit` over a sequence: per frame it first marries the trail
hand to the club on the capture's own model (the closing pass the #15255
address pipeline runs on its seed), then re-solves the arms so the moved model
carries the club where that pose had it and the anchor closes. Warm-start
chaining was measured on the committed driver swing and rejected: the previous
frame's solution drags later frames into bound-stuck minima the cold per-frame
solve avoids. A frame whose trail elbow is nearly straight is also solved from
a bent one, and the lower-cost solution is kept: from the straight start a single
follow-through frame flipped to overextended. The lead elbow is left alone; bent
starts made it flip at impact, where the lead arm is straight.

The report is per frame -- club carried, anchor closed, each tracked
elbow/wrist coordinate's room to its declared limit, the elbow flexions -- plus
worsts over the sequence, so locks the capture itself drove into stay visible.
Kinematic evidence only: reaching the moved wrists at the solved frames does not
make the swing dynamically consistent.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.engines.physics_engines.mujoco.python.skinned_arm_refit import (
    ArmRefit,
    RefitOptions,
    coordinate_limits_deg,
    refit_arms_to_club,
)
from src.shared.python.core.handedness import lead_side, subject_handedness, trail_side

Array = NDArray[np.float64]

#: The wrist anchor of #15251: joined within 2 mm at every refitted frame
#: (the defect it replaces measured 57 mm raw / 75 mm squared).
WRIST_ANCHOR_TOL_M = 2.0e-3
#: The refit may carry the club no more than 2 mm off the swing's own pose.
CLUB_CARRY_TOL_M = 2.0e-3
#: Elbow and wrist coordinates whose limit margins this report tracks.
_TRACKED_ARM_KEYS = ("EInput", "WInput")
#: The closing pass per #15255: the club is let go, the arms bring hand and
#: club together on the capture's own model.
_CLOSE_OPTIONS = RefitOptions(alignment_weight=0.0, hold_club=False)
#: The solve onto the moved wrists, also started from a trail elbow bent this far.
_SWING_OPTIONS = RefitOptions(bent_trail_elbow_start_deg=40.0)


def joint_limit_margin_deg(
    order: Sequence[str],
    ranges: Mapping[str, tuple[float, float]],
    q: Array,
) -> dict[str, float]:
    """Degrees of room each tracked elbow/wrist coordinate has left at ``q``.

    Precondition: ``q`` holds one finite value per name in ``order`` (radians);
    ``ranges`` maps coordinate names to (low, high) degrees. Postcondition: one
    entry per tracked arm coordinate, the signed distance to the nearer limit:
    positive inside the band, 0 at a limit, negative past it (an out-of-band
    pose reads as negative room, distinguishable from a pose locked at the
    limit itself -- never clamped, so the reading can fail a check).
    """
    out: dict[str, float] = {}
    for i, name in enumerate(order):
        if name[0] not in "LR" or not any(key in name for key in _TRACKED_ARM_KEYS):
            continue
        low, high = ranges.get(name, (-180.0, 180.0))
        value = float(np.degrees(q[i]))
        out[name] = min(value - low, high - value)
    return out


def _elbow_flexion_deg(
    order: Sequence[str], q: Array, handedness: str
) -> dict[str, float]:
    """Elbow flexion (deg, positive as the elbow bends) of each hand at ``q``.

    The declared elbow bands run negative for flexion (e.g. ``[-150, 5]``), so
    the reading is turned; a value near the top edge is a straight arm.
    """
    sides = {"lead": lead_side(handedness), "trail": trail_side(handedness)}
    return {
        side: float(-np.degrees(q[list(order).index(f"{prefix}EInput")]))
        for side, prefix in sides.items()
    }


def _checked_frames(frames: Sequence[Sequence[float]], n: int) -> Array:
    """The swing as a float64 (frames, n) matrix; ``ValueError`` if empty, a
    row misses ``n`` values, or a coordinate is not finite -- before solving."""
    rows = [np.asarray(row, dtype=np.float64) for row in frames]
    if not rows:
        raise ValueError("the swing has no frames to refit")
    for i, row in enumerate(rows):
        if row.shape != (n,):
            raise ValueError(
                f"frame {i} holds {row.size} values, not one per coordinate ({n})"
            )
    q = np.vstack(rows)
    if not np.isfinite(q).all():
        raise ValueError("every swing coordinate must be finite")
    return q


@dataclass(frozen=True)
class CoordinateStep:
    """A coordinate's change (deg) from sample ``index`` to the next one."""

    coordinate: str
    index: int
    step_deg: float


def largest_coordinate_step(order: Sequence[str], q: Array) -> CoordinateStep:
    """The largest change of any angle between neighbouring samples of ``q``.

    Frames are solved one by one, so nothing in the solve keeps a swing smooth;
    this reading shows where it jumps. Precondition: ``q`` holds at least two
    finite samples (rows, radians) with one angle per name in ``order``
    (``ValueError`` otherwise). Postcondition: ``step_deg >= 0``.
    """
    samples = np.asarray(q, dtype=np.float64)
    if samples.ndim != 2 or len(samples) < 2 or samples.shape[1] != len(order):
        raise ValueError(f"need two or more samples of {len(order)} angles each")
    if not np.isfinite(samples).all():
        raise ValueError("every swing coordinate must be finite")
    steps = np.degrees(np.abs(np.diff(samples, axis=0)))
    row, column = (int(i) for i in np.unravel_index(int(np.argmax(steps)), steps.shape))
    return CoordinateStep(order[column], row, float(steps[row, column]))


@dataclass(frozen=True)
class SwingFrame:
    """One refitted swing frame: the pose's :class:`ArmRefit` plus the
    flexions and limit margins (deg) taken on the refitted coordinates."""

    refit: ArmRefit
    elbow_flexion_deg: Mapping[str, float]
    joint_limit_margin_deg: Mapping[str, float]


@dataclass(frozen=True)
class SwingRefit:
    """The refitted swing: one frame per input, in order, plus the worst carry
    and anchor error over the sequence."""

    frames: tuple[SwingFrame, ...]
    worst_club_carry_m: float
    worst_anchor_error_m: float


def refit_arms_over_swing(
    spec_from: Mapping[str, Any],
    spec_to: Mapping[str, Any],
    frames: Sequence[Sequence[float]],
    options: RefitOptions | None = None,
) -> SwingRefit:
    """Refit the arms at every frame of ``frames`` onto the moved wrists.

    ``frames`` are poses on ``spec_from`` in ``coordinate_order`` (radians).
    Each is closed on ``spec_from`` and solved onto ``spec_to`` with
    :func:`refit_arms_to_club`; ``options`` tunes that second solve and by
    default also starts it from a bent trail elbow
    (``bent_trail_elbow_start_deg``). The club target of a frame is its closed
    pose, the convention #15255 set for the address.

    Preconditions: ``spec_to`` declares ``coordinate_order``; ``frames`` is
    non-empty with one finite value per coordinate per row (``ValueError``
    otherwise, before any model is built); the single-pose refit preconditions
    hold at every frame. Postconditions: one frame per input in input order;
    each frame's coordinates differ from its closed pose only where the
    single-pose refit may move them; the worsts are the per-frame maxima.
    """
    tuning = options if options is not None else _SWING_OPTIONS
    order = list(spec_to["coordinate_order"])
    poses = _checked_frames(frames, len(order))
    handedness = subject_handedness(spec_to)
    ranges = coordinate_limits_deg(spec_to)
    solved: list[SwingFrame] = []
    for row in poses:
        closed = refit_arms_to_club(spec_from, spec_from, row, options=_CLOSE_OPTIONS)
        refit = refit_arms_to_club(spec_from, spec_to, closed.q, options=tuning)
        solved.append(
            SwingFrame(
                refit=refit,
                elbow_flexion_deg=_elbow_flexion_deg(order, refit.q, handedness),
                joint_limit_margin_deg=joint_limit_margin_deg(order, ranges, refit.q),
            )
        )
    return SwingRefit(
        frames=tuple(solved),
        worst_club_carry_m=max(f.refit.club_offset_m for f in solved),
        worst_anchor_error_m=max(f.refit.closure_m for f in solved),
    )
