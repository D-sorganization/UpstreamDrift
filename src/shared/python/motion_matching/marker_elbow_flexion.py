"""Elbow flexion read directly from shoulder, elbow and wrist markers (#15296).

#15296 asks for lead elbow flexion at address and at impact "against what the
markers show directly". This module supplies that marker-side reference angle
for the kinematic-fit receipt gate (:mod:`kinematic_fit_receipt`); it fits
nothing and makes no claim about the model.

The skin-to-joint geometry is the one :class:`ArmMarkerSettings` states for
arm sizing (#15258):

* the shoulder marker lies on the upper arm's line, so it does not move the
  upper-arm direction seen from the elbow;
* the elbow marker sits ``elbow_marker_from_joint_m`` off the elbow joint,
  at right angles to both segments, i.e. off the arm's plane. Its offset is
  removed exactly: each marker chord from the elbow marker loses that offset
  in quadrature and the angle follows from the in-plane triangle;
* the wrist marker sits ``wrist_marker_from_joint_m`` off the wrist joint in
  the arm's plane, at right angles to the forearm. Which side of the forearm
  is not fixed by one marker, so the nominal angle leaves it out and the
  reported range carries it with either sign.

``angle_range_rad`` is the spread of the angle when the elbow and wrist
offsets are wrong by ``offset_doubt_m``. Flexion is ``0`` for a straight arm
and lies in ``[0, pi]``. This is an estimate with stated assumptions, not a
measurement of the joint centres, and it qualifies nothing about dynamics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.shared.python.motion_matching.marker_arm_sizing import (
    SIDES,
    ArmMarkerSettings,
    arm_marker_columns,
)

Array = NDArray[np.float64]
#: The events the kinematic-fit receipt reads (``kinematic_fit_receipt``).
ELBOW_EVENTS = ("address", "impact")


@dataclass(frozen=True)
class MarkerElbowFlexion:
    """Marker-derived elbow flexion at one event.

    ``angle_rad`` is the median nominal flexion over the valid frames within
    ``half_window_frames`` of ``event_frame``; ``frames_used`` counts them.
    """

    side: str
    event_frame: int
    angle_rad: float
    angle_range_rad: tuple[float, float]
    frames_used: int


def _flexion(chords: Array, elbow_m: float, wrist_signed_m: float) -> Array:
    """Flexion per frame from ``(upper, fore, shoulder-wrist)`` marker chords."""
    upper_sq = chords[:, 0] ** 2 - elbow_m**2
    fore_sq = chords[:, 1] ** 2 - elbow_m**2
    finite = np.isfinite(chords).all(axis=1)
    bad = finite & (
        (upper_sq <= 0.0) | (fore_sq <= wrist_signed_m**2) | (chords[:, 2] <= 0.0)
    )
    if bad.any():
        raise ValueError("a marker offset is longer than the marker distance")
    a, b = np.sqrt(upper_sq), np.sqrt(fore_sq)
    cos_inside = (a**2 + b**2 - chords[:, 2] ** 2) / (2.0 * a * b)
    inside = np.arccos(np.clip(cos_inside, -1.0, 1.0))
    tilt = np.arctan2(wrist_signed_m, np.sqrt(fore_sq - wrist_signed_m**2))
    return np.clip(math.pi - inside + tilt, 0.0, math.pi)


def _chords(
    points_m: Array, valid: NDArray[np.bool_], labels: Sequence[str], side: str, s
) -> Array:
    """Marker chords per frame for ``side``; ``nan`` where a marker is invalid."""
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    points, mask = np.asarray(points_m, dtype=float), np.asarray(valid, dtype=bool)
    cols = arm_marker_columns(points, mask, labels, s)[side]
    arm = points[:, cols]
    chords = np.stack(
        [
            np.linalg.norm(arm[:, 0] - arm[:, 1], axis=-1),
            np.linalg.norm(arm[:, 2] - arm[:, 1], axis=-1),
            np.linalg.norm(arm[:, 0] - arm[:, 2], axis=-1),
        ],
        axis=1,
    )
    chords[~mask[:, cols].all(axis=1)] = np.nan
    return chords


def elbow_flexion_series(
    points_m: Array,
    valid: NDArray[np.bool_],
    labels: Sequence[str],
    side: str,
    settings: ArmMarkerSettings | None = None,
) -> Array:
    """Nominal marker-derived elbow flexion per frame for ``side`` (radians).

    Preconditions: ``points_m`` is ``(frames, markers, 3)`` and ``valid``
    ``(frames, markers)`` in ``labels`` order, the six arm markers present and
    ``side`` in ``SIDES`` (``ValueError`` otherwise). Postcondition: a frame
    missing any of that side's three markers is ``nan``; every other frame
    lies in ``[0, pi]``.
    """
    s = settings or ArmMarkerSettings()
    return _flexion(
        _chords(points_m, valid, labels, side, s), s.elbow_marker_from_joint_m, 0.0
    )


def _event_window(chords: Array, frame: int, half: int, event: str) -> Array:
    lo, hi = max(0, frame - half), min(len(chords), frame + half + 1)
    window = chords[lo:hi]
    window = window[np.isfinite(window).all(axis=1)]
    if not len(window):
        raise ValueError(f"no frame near {event} has the arm markers valid")
    return window


def elbow_flexion_at_events(
    points_m: Array,
    valid: NDArray[np.bool_],
    labels: Sequence[str],
    events: Mapping[str, int],
    *,
    lead_side: str = "L",
    half_window_frames: int = 2,
    settings: ArmMarkerSettings | None = None,
) -> dict[str, MarkerElbowFlexion]:
    """Lead-arm marker elbow flexion at address and impact (#15296).

    ``events`` maps ``"address"`` and ``"impact"`` to frame indices; extra
    events are measured too. Preconditions: as :func:`elbow_flexion_series`,
    ``lead_side`` in ``SIDES``, ``half_window_frames`` a non-negative int,
    every event frame inside the capture and at least one valid frame in each
    event window (``ValueError`` naming the event otherwise). Postcondition:
    ``angle_range_rad`` brackets ``angle_rad`` and lies in ``[0, pi]``.
    """
    if lead_side not in SIDES:
        raise ValueError(f"lead_side must be one of {SIDES}, got {lead_side!r}")
    if type(half_window_frames) is not int or half_window_frames < 0:
        raise ValueError("half_window_frames must be a non-negative int")
    missing = [event for event in ELBOW_EVENTS if event not in events]
    if missing:
        raise ValueError(f"events lack {missing}")
    s = settings or ArmMarkerSettings()
    chords = _chords(points_m, valid, labels, lead_side, s)
    e, w, doubt = (
        s.elbow_marker_from_joint_m,
        s.wrist_marker_from_joint_m,
        s.offset_doubt_m,
    )
    elbow_options = (max(0.0, e - doubt), e, e + doubt)
    wrist_options = (-(w + doubt), 0.0, w + doubt)
    result: dict[str, MarkerElbowFlexion] = {}
    for event, frame in events.items():
        if type(frame) is not int or not 0 <= frame < len(chords):
            raise ValueError(f"{event} frame {frame!r} is outside the capture")
        window = _event_window(chords, frame, half_window_frames, event)
        nominal = float(np.median(_flexion(window, e, 0.0)))
        spread = [
            float(np.median(_flexion(window, eo, wo)))
            for eo in elbow_options
            for wo in wrist_options
        ]
        result[event] = MarkerElbowFlexion(
            side=lead_side,
            event_frame=frame,
            angle_rad=nominal,
            angle_range_rad=(min(spread + [nominal]), max(spread + [nominal])),
            frames_used=len(window),
        )
    return result


def elbow_flexion_receipt_rows(
    marker: Mapping[str, MarkerElbowFlexion], model_angle_rad: Mapping[str, float]
) -> dict[str, dict[str, float]]:
    """``lead_elbow_flexion`` rows of a kinematic-fit receipt (#16821).

    Pairs each event's model angle with the marker-derived angle; the error is
    model minus marker. Preconditions: both mappings hold ``address`` and
    ``impact``, both events observe the same arm, and every model angle is
    finite in ``[0, pi]``. Invalid inputs raise ``ValueError``. The receipt gate
    applies the named tolerances.
    """
    rows: dict[str, dict[str, float]] = {}
    for event in ELBOW_EVENTS:
        if event not in marker or event not in model_angle_rad:
            raise ValueError(f"{event} angle missing")
        observation = marker[event]
        if observation.side not in SIDES or observation.side != marker["address"].side:
            raise ValueError("address and impact must observe the same lead arm")
        if type(observation.frames_used) is not int or observation.frames_used < 1:
            raise ValueError(f"{event} frames_used must be a positive integer")
        model = float(model_angle_rad[event])
        if not (math.isfinite(model) and 0.0 <= model <= math.pi):
            raise ValueError(f"{event} model angle must be finite in [0, pi]")
        derived = observation.angle_rad
        rows[event] = {
            "model_angle_rad": model,
            "marker_derived_angle_rad": derived,
            "angle_error_rad": model - derived,
        }
    return rows


@dataclass(frozen=True)
class ModelElbowTrace:
    """Model flexion on its native clock, with zero radians for a straight arm."""

    side: str
    time_s: Array
    angle_rad: Array

    def aligned_angles(self, time_s: Array, name: str) -> Array:
        """Return finite angles for exactly the capture samples, without interpolation."""
        own_time_s = self.time_s
        if own_time_s.dtype.kind not in "fiu" or not np.array_equal(own_time_s, time_s):
            raise ValueError(f"{name} time grid must match capture time_s")
        angles = self.angle_rad
        if angles.shape != time_s.shape or angles.dtype.kind not in "fiu":
            raise ValueError(f"{name} needs one real angle per frame")
        if not np.all((angles >= 0.0) & (angles <= math.pi)):
            raise ValueError(f"{name} model angles must be finite in [0, pi]")
        return angles


@dataclass(frozen=True)
class ElbowFrame:
    """One time sample. A missing marker leaves both signed errors unavailable."""

    time_s: float
    marker_rad: float | None
    before_rad: float
    after_rad: float

    @property
    def before_error_rad(self) -> float | None:
        """Model minus marker before fitting."""
        return None if self.marker_rad is None else self.before_rad - self.marker_rad

    @property
    def after_error_rad(self) -> float | None:
        """Model minus marker after fitting."""
        return None if self.marker_rad is None else self.after_rad - self.marker_rad


@dataclass(frozen=True)
class ElbowComparison:
    """Whole-swing errors on common observed frames, without a fit verdict."""

    side: str
    frames: tuple[ElbowFrame, ...]
    frames_used: int
    before_rms_rad: float
    after_rms_rad: float


def compare_elbow_flexion(
    time_s: Array,
    points_m: Array,
    valid: NDArray[np.bool_],
    labels: Sequence[str],
    *,
    before: ModelElbowTrace,
    after: ModelElbowTrace,
    settings: ArmMarkerSettings | None = None,
) -> ElbowComparison:
    """Compare the same arm before and after fitting on the capture clock.

    Both model traces must share the capture's finite, strictly increasing
    times and supply flexion in [0, pi] for every frame. Marker gaps retain
    both model values and contribute to neither RMS. At least one observation
    is required. Violations raise ValueError. Event windows are unchanged.
    """
    if before.side != after.side:
        raise ValueError("both model traces must use the same side")
    if (
        time_s.ndim != 1
        or time_s.dtype.kind not in "fiu"
        or not np.isfinite(time_s).all()
        or not np.all(time_s[1:] > time_s[:-1])
    ):
        raise ValueError("capture time_s must be finite and strictly increasing")
    if valid.shape != (time_s.size, len(labels)) or valid.dtype.kind != "b":
        raise ValueError("valid must be a boolean mask for each frame and marker")
    if len(set(labels)) != len(labels):
        raise ValueError("marker labels must be unique")
    old = before.aligned_angles(time_s, "before")
    new = after.aligned_angles(time_s, "after")
    if points_m.dtype.kind not in "fiu":
        raise ValueError("marker coordinates must be real numbers")
    config = settings or ArmMarkerSettings()
    marker = elbow_flexion_series(points_m, valid, labels, before.side, config)
    columns = arm_marker_columns(points_m, valid, labels, config)[before.side]
    observed = np.asarray(valid[:, columns].all(axis=1), dtype=bool)
    if not np.isfinite(marker[observed]).all():
        raise ValueError("valid arm observations must yield finite flexion")
    if not observed.any():
        raise ValueError("no valid marker frames for elbow comparison")

    def rms(angles: Array) -> float:
        return float(np.sqrt(np.mean((angles[observed] - marker[observed]) ** 2)))

    frames = tuple(
        ElbowFrame(float(t), float(m) if seen else None, float(b), float(a))
        for t, m, seen, b, a in zip(time_s, marker, observed, old, new, strict=True)
    )
    return ElbowComparison(before.side, frames, int(observed.sum()), rms(old), rms(new))
