"""Marker-fitted arm segment dimensions for subject-specific golfer models.

The fit solves the "elbows are forced to bend" class of error described in
UpstreamDrift#15296: a golfer whose modelled upper-arm and forearm lengths
do not match the optical markers is driven into implausible elbow flexion
when the hands are constrained to the club.  This module

1. estimates each segment's marker-derived length (median chord),
2. searches the subject-settings bounds for the length pair that best
   matches the marker-derived elbow flexion at address and impact while
   staying close to the marker-derived lengths,
3. reports per-segment length error and elbow flexion before/after, and
4. refuses the fitted dimensions when the elbow-marker RMS residual would
   get worse.

Every scale-bearing number (model lengths, bounds, tolerances) comes from
:class:`ArmSegmentSettings`; the module holds no subject literals.  Marker
trajectories are consumed anonymously, and no private capture data is
required or embedded.

The bounded search is a deterministic coarse grid followed by a shrinking
local refinement, so results do not depend on an optimiser's initial guess
or random state.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .estimators.from_inertia_calc import inertia_from_gyration_radii
from .estimators.from_mocap import SegmentDef, estimate_segment_lengths_from_markers

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# Value objects.                                                              #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SegmentLengthSetting:
    """Subject setting for one segment's modelled length.

    Attributes:
        name: Segment name, used as the report key.
        model_length_m: Length currently used by the golfer model (m).
        min_length_m: Lower plausible bound for this subject (m).
        max_length_m: Upper plausible bound for this subject (m).
        length_tolerance_m: Acceptance tolerance on ``|fitted - marker|``.
    """

    name: str
    model_length_m: float
    min_length_m: float
    max_length_m: float
    length_tolerance_m: float


@dataclass(frozen=True)
class ArmSegmentSettings:
    """Subject settings for the two-segment arm chain and its audit tolerances.

    Attributes:
        upper_arm: Setting for the shoulder-to-elbow segment.
        forearm: Setting for the elbow-to-wrist segment.
        shoulder_marker: Marker name at the shoulder.
        elbow_marker: Marker name at the elbow.
        wrist_marker: Marker name at the wrist.
        elbow_tolerance_deg: Acceptance tolerance on elbow flexion (degrees).
        marker_rms_tolerance_m: Allowed RMS increase when re-fitting (m).
    """

    upper_arm: SegmentLengthSetting
    forearm: SegmentLengthSetting
    shoulder_marker: str
    elbow_marker: str
    wrist_marker: str
    elbow_tolerance_deg: float
    marker_rms_tolerance_m: float


@dataclass(frozen=True)
class SegmentLengthRecord:
    """Per-segment length audit for one segment."""

    name: str
    marker_length_m: float
    model_length_m: float
    fitted_length_m: float
    tolerance_m: float

    @property
    def error_before_m(self) -> float:
        """Signed model-minus-marker error before fitting (m)."""
        return self.model_length_m - self.marker_length_m

    @property
    def error_after_m(self) -> float:
        """Signed fitted-minus-marker error after fitting (m)."""
        return self.fitted_length_m - self.marker_length_m

    @property
    def within_tolerance_after(self) -> bool:
        """Whether the fitted length is within the subject tolerance."""
        return abs(self.error_after_m) <= self.tolerance_m


@dataclass(frozen=True)
class ElbowFlexionRecord:
    """Elbow-flexion audit at one swing event."""

    event: str
    marker_deg: float
    model_before_deg: float
    model_after_deg: float
    tolerance_deg: float

    @property
    def within_tolerance_after(self) -> bool:
        """Whether the fitted model matches the marker flexion."""
        return abs(self.model_after_deg - self.marker_deg) <= self.tolerance_deg


@dataclass(frozen=True)
class MarkerSegmentFitReport:
    """Audit of a marker-fitted arm segment pair."""

    segments: tuple[SegmentLengthRecord, ...]
    elbow: tuple[ElbowFlexionRecord, ...]
    marker_rms_before_m: float
    marker_rms_after_m: float
    marker_rms_tolerance_m: float
    accepted: bool
    refusal_reason: str | None

    @property
    def marker_rms_not_worse(self) -> bool:
        """Whether the fitted residual stayed inside the non-regression gate."""
        if not math.isfinite(self.marker_rms_after_m):
            return False
        if not math.isfinite(self.marker_rms_before_m):
            return True
        return (
            self.marker_rms_after_m
            <= self.marker_rms_before_m + self.marker_rms_tolerance_m
        )

    @property
    def all_segments_within_tolerance(self) -> bool:
        """Whether every fitted segment length is within tolerance."""
        return all(record.within_tolerance_after for record in self.segments)

    @property
    def all_elbow_within_tolerance(self) -> bool:
        """Whether every event's fitted elbow flexion is within tolerance."""
        return all(record.within_tolerance_after for record in self.elbow)

    @property
    def ok(self) -> bool:
        """Whether the fit was accepted and every acceptance tolerance met."""
        return (
            self.accepted
            and self.all_segments_within_tolerance
            and self.all_elbow_within_tolerance
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable audit payload (non-finite RMS as null)."""

        def _finite_or_none(value: float) -> float | None:
            return value if math.isfinite(value) else None

        return {
            "accepted": self.accepted,
            "ok": self.ok,
            "refusal_reason": self.refusal_reason,
            "marker_rms_before_m": _finite_or_none(self.marker_rms_before_m),
            "marker_rms_after_m": _finite_or_none(self.marker_rms_after_m),
            "marker_rms_tolerance_m": self.marker_rms_tolerance_m,
            "segments": [
                {
                    "name": record.name,
                    "marker_length_m": record.marker_length_m,
                    "model_length_m": record.model_length_m,
                    "fitted_length_m": record.fitted_length_m,
                    "tolerance_m": record.tolerance_m,
                    "error_before_m": record.error_before_m,
                    "error_after_m": record.error_after_m,
                    "within_tolerance_after": record.within_tolerance_after,
                }
                for record in self.segments
            ],
            "elbow": [
                {
                    "event": record.event,
                    "marker_deg": record.marker_deg,
                    "model_before_deg": record.model_before_deg,
                    "model_after_deg": record.model_after_deg,
                    "tolerance_deg": record.tolerance_deg,
                    "within_tolerance_after": record.within_tolerance_after,
                }
                for record in self.elbow
            ],
        }


@dataclass(frozen=True)
class _EventGeometry:
    """Finite marker geometry at one swing event."""

    name: str
    marker_deg: float
    shoulder_wrist_m: float


# --------------------------------------------------------------------------- #
# Design-by-Contract guards.                                                  #
# --------------------------------------------------------------------------- #
def _require_positive_finite(value: float, label: str) -> None:
    """Raise ``ValueError`` unless *value* is a strictly positive finite number."""
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
        raise ValueError(f"{label} must be a positive finite number, got {value!r}")


def _require_non_negative_finite(value: float, label: str) -> None:
    """Raise ``ValueError`` unless *value* is a finite number ``>= 0``."""
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value >= 0):
        raise ValueError(f"{label} must be a non-negative finite number, got {value!r}")


def _point3(point: Sequence[float] | np.ndarray, label: str) -> np.ndarray:
    """Validate and return a finite ``(3,)`` marker position."""
    array = np.asarray(point, dtype=float)
    if array.shape != (3,):
        raise ValueError(f"{label} must have shape (3,), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must be finite, got {array!r}")
    return array


def _validate_segment_setting(setting: SegmentLengthSetting) -> None:
    """Validate one subject segment setting."""
    if not isinstance(setting, SegmentLengthSetting):
        raise ValueError(f"expected SegmentLengthSetting, got {type(setting).__name__}")
    if not isinstance(setting.name, str) or not setting.name:
        raise ValueError("segment name must be a non-empty string")
    for label, value in (
        (f"{setting.name}.model_length_m", setting.model_length_m),
        (f"{setting.name}.min_length_m", setting.min_length_m),
        (f"{setting.name}.max_length_m", setting.max_length_m),
        (f"{setting.name}.length_tolerance_m", setting.length_tolerance_m),
    ):
        _require_positive_finite(value, label)
    if setting.min_length_m > setting.max_length_m:
        raise ValueError(
            f"{setting.name} bounds are inverted: "
            f"min={setting.min_length_m}, max={setting.max_length_m}"
        )
    if not setting.min_length_m <= setting.model_length_m <= setting.max_length_m:
        raise ValueError(
            f"{setting.name} model length {setting.model_length_m} lies outside "
            f"[{setting.min_length_m}, {setting.max_length_m}]"
        )


def _validate_settings(settings: ArmSegmentSettings) -> None:
    """Validate the subject settings for the arm chain."""
    if not isinstance(settings, ArmSegmentSettings):
        raise ValueError(f"expected ArmSegmentSettings, got {type(settings).__name__}")
    _validate_segment_setting(settings.upper_arm)
    _validate_segment_setting(settings.forearm)
    if settings.upper_arm.name == settings.forearm.name:
        raise ValueError("upper_arm and forearm must have distinct segment names")
    marker_names = (
        settings.shoulder_marker,
        settings.elbow_marker,
        settings.wrist_marker,
    )
    if any(not isinstance(name, str) or not name for name in marker_names):
        raise ValueError("marker names must be non-empty strings")
    if len(set(marker_names)) != 3:
        raise ValueError(f"marker names must be distinct, got {marker_names}")
    _require_positive_finite(settings.elbow_tolerance_deg, "elbow_tolerance_deg")
    _require_non_negative_finite(
        settings.marker_rms_tolerance_m, "marker_rms_tolerance_m"
    )


def _validate_markers(
    markers: Mapping[str, Any], required: Sequence[str]
) -> tuple[dict[str, np.ndarray], int]:
    """Validate marker trajectories and return float arrays plus frame count."""
    if not isinstance(markers, Mapping):
        raise ValueError(f"markers must be a mapping, got {type(markers).__name__}")
    arrays: dict[str, np.ndarray] = {}
    frame_counts: set[int] = set()
    for name in required:
        if name not in markers:
            raise ValueError(f"missing required marker {name!r}")
        array = np.asarray(markers[name], dtype=float)
        if array.ndim != 2 or array.shape[1] != 3:
            raise ValueError(
                f"marker {name!r} must have shape (T, 3), got {array.shape}"
            )
        if array.shape[0] == 0:
            raise ValueError(f"marker {name!r} must have at least one frame")
        arrays[name] = array
        frame_counts.add(array.shape[0])
    if len(frame_counts) != 1:
        raise ValueError(
            f"markers must share one frame count, got {sorted(frame_counts)}"
        )
    return arrays, frame_counts.pop()


def _validate_event_frames(
    event_frames: Mapping[str, int], n_frames: int
) -> dict[str, int]:
    """Validate event names and frame indices."""
    if not isinstance(event_frames, Mapping) or not event_frames:
        raise ValueError("event_frames must be a non-empty mapping")
    validated: dict[str, int] = {}
    for name, index in event_frames.items():
        if not isinstance(name, str) or not name:
            raise ValueError("event names must be non-empty strings")
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise ValueError(f"event {name!r} frame must be an integer, got {index!r}")
        frame = int(index)
        if not 0 <= frame < n_frames:
            raise ValueError(f"event {name!r} frame {frame} is outside [0, {n_frames})")
        validated[name] = frame
    return validated


# --------------------------------------------------------------------------- #
# Elbow geometry.                                                             #
# --------------------------------------------------------------------------- #
def elbow_flexion_deg(
    shoulder: Sequence[float] | np.ndarray,
    elbow: Sequence[float] | np.ndarray,
    wrist: Sequence[float] | np.ndarray,
) -> float:
    """Marker-derived elbow flexion in degrees (0 deg = straight arm).

    Args:
        shoulder: Shoulder marker position in metres.
        elbow: Elbow marker position in metres.
        wrist: Wrist marker position in metres.

    Returns:
        Flexion angle in degrees: ``180 - interior_angle`` at the elbow.

    Raises:
        ValueError: If any point is not a finite ``(3,)`` vector, or the
            elbow coincides with the shoulder or wrist.
    """
    shoulder_v = _point3(shoulder, "shoulder")
    elbow_v = _point3(elbow, "elbow")
    wrist_v = _point3(wrist, "wrist")
    upper = shoulder_v - elbow_v
    forearm = wrist_v - elbow_v
    upper_norm = float(np.linalg.norm(upper))
    forearm_norm = float(np.linalg.norm(forearm))
    if upper_norm <= _EPS:
        raise ValueError("elbow marker coincides with the shoulder marker")
    if forearm_norm <= _EPS:
        raise ValueError("elbow marker coincides with the wrist marker")
    cosine = float(np.dot(upper, forearm) / (upper_norm * forearm_norm))
    interior = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    return 180.0 - interior


def implied_elbow_flexion_deg(
    upper_arm_m: float, forearm_m: float, shoulder_wrist_m: float
) -> float:
    """Elbow flexion implied by a segment pair and a shoulder-wrist distance.

    Uses the law of cosines.  When the triangle cannot close the cosine is
    clamped, so an over-long shoulder-wrist distance reports a straight
    arm (0 deg) and an impossible one reports a fully folded elbow
    (180 deg) rather than raising mid-audit.

    Args:
        upper_arm_m: Shoulder-to-elbow length in metres.
        forearm_m: Elbow-to-wrist length in metres.
        shoulder_wrist_m: Distance from shoulder to wrist marker in metres.

    Returns:
        Implied flexion angle in degrees.

    Raises:
        ValueError: If any length is not strictly positive and finite.
    """
    _require_positive_finite(upper_arm_m, "upper_arm_m")
    _require_positive_finite(forearm_m, "forearm_m")
    _require_positive_finite(shoulder_wrist_m, "shoulder_wrist_m")
    cosine = (upper_arm_m**2 + forearm_m**2 - shoulder_wrist_m**2) / (
        2.0 * upper_arm_m * forearm_m
    )
    interior = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    return 180.0 - interior


# --------------------------------------------------------------------------- #
# Residuals and bounded search.                                                #
# --------------------------------------------------------------------------- #
def _marker_lengths(
    arrays: Mapping[str, np.ndarray], settings: ArmSegmentSettings
) -> dict[str, float]:
    """Marker-derived median chord lengths for both arm segments."""
    definitions = [
        SegmentDef(
            settings.upper_arm.name,
            settings.shoulder_marker,
            settings.elbow_marker,
        ),
        SegmentDef(
            settings.forearm.name,
            settings.elbow_marker,
            settings.wrist_marker,
        ),
    ]
    return estimate_segment_lengths_from_markers(dict(arrays), definitions)


def _event_geometry(
    arrays: Mapping[str, np.ndarray],
    events: Mapping[str, int],
    settings: ArmSegmentSettings,
) -> list[_EventGeometry]:
    """Finite marker geometry at every event that can be evaluated."""
    geometry: list[_EventGeometry] = []
    for name, frame in events.items():
        shoulder = arrays[settings.shoulder_marker][frame]
        elbow = arrays[settings.elbow_marker][frame]
        wrist = arrays[settings.wrist_marker][frame]
        if not (
            np.all(np.isfinite(shoulder))
            and np.all(np.isfinite(elbow))
            and np.all(np.isfinite(wrist))
        ):
            continue
        shoulder_wrist = float(np.linalg.norm(wrist - shoulder))
        if shoulder_wrist <= _EPS:
            continue
        if np.linalg.norm(shoulder - elbow) <= _EPS:
            continue
        if np.linalg.norm(wrist - elbow) <= _EPS:
            continue
        geometry.append(
            _EventGeometry(
                name=name,
                marker_deg=elbow_flexion_deg(shoulder, elbow, wrist),
                shoulder_wrist_m=shoulder_wrist,
            )
        )
    return geometry


def _any_perpendicular(unit: np.ndarray) -> np.ndarray:
    """Return an arbitrary unit vector perpendicular to *unit*."""
    axis = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(unit, axis))) > 0.9:
        axis = np.array([0.0, 1.0, 0.0])
    perpendicular = np.cross(unit, axis)
    return perpendicular / np.linalg.norm(perpendicular)


def _marker_rms(
    arrays: Mapping[str, np.ndarray],
    upper_arm_m: float,
    forearm_m: float,
    settings: ArmSegmentSettings,
) -> float:
    """RMS elbow-marker reconstruction residual for a segment pair (m).

    For each finite frame the elbow is rebuilt from shoulder, wrist and the
    candidate lengths in the marker plane; frames whose triangle cannot be
    closed are skipped.  Returns ``inf`` when no frame is reconstructable.
    """
    residuals: list[float] = []
    shoulder_all = arrays[settings.shoulder_marker]
    elbow_all = arrays[settings.elbow_marker]
    wrist_all = arrays[settings.wrist_marker]
    for shoulder, elbow, wrist in zip(shoulder_all, elbow_all, wrist_all, strict=True):
        if not (
            np.all(np.isfinite(shoulder))
            and np.all(np.isfinite(elbow))
            and np.all(np.isfinite(wrist))
        ):
            continue
        delta = wrist - shoulder
        distance = float(np.linalg.norm(delta))
        if distance <= _EPS:
            continue
        direction = delta / distance
        relative = elbow - shoulder
        along = (upper_arm_m**2 - forearm_m**2 + distance**2) / (2.0 * distance)
        height_sq = upper_arm_m**2 - along**2
        perpendicular = relative - float(np.dot(relative, direction)) * direction
        perpendicular_norm = float(np.linalg.norm(perpendicular))
        if height_sq <= 0.0:
            if perpendicular_norm > _EPS:
                continue
            residuals.append((abs(float(np.linalg.norm(relative)) - along)) ** 2)
            continue
        normal = (
            perpendicular / perpendicular_norm
            if perpendicular_norm > _EPS
            else _any_perpendicular(direction)
        )
        rebuilt = shoulder + along * direction + math.sqrt(height_sq) * normal
        residuals.append(float(np.sum((rebuilt - elbow) ** 2)))
    if not residuals:
        return math.inf
    return math.sqrt(sum(residuals) / len(residuals))


def _objective(
    upper_arm_m: float,
    forearm_m: float,
    geometry: Sequence[_EventGeometry],
    marker_lengths: Mapping[str, float],
    settings: ArmSegmentSettings,
) -> float:
    """Tolerance-scaled least-squares objective for one candidate pair."""
    total = 0.0
    for event in geometry:
        flexion_error = (
            implied_elbow_flexion_deg(upper_arm_m, forearm_m, event.shoulder_wrist_m)
            - event.marker_deg
        )
        total += (flexion_error / settings.elbow_tolerance_deg) ** 2
    upper_error = (
        upper_arm_m - marker_lengths[settings.upper_arm.name]
    ) / settings.upper_arm.length_tolerance_m
    forearm_error = (
        forearm_m - marker_lengths[settings.forearm.name]
    ) / settings.forearm.length_tolerance_m
    return total + upper_error**2 + forearm_error**2


def _bounded_search(
    objective: Any,
    upper_bounds: tuple[float, float],
    forearm_bounds: tuple[float, float],
    *,
    grid_steps: int,
    refine_iterations: int,
) -> tuple[float, float]:
    """Deterministic coarse grid plus shrinking local refinement."""
    best_value = math.inf
    best_upper = upper_bounds[0]
    best_forearm = forearm_bounds[0]
    for upper in np.linspace(*upper_bounds, grid_steps):
        for forearm in np.linspace(*forearm_bounds, grid_steps):
            value = objective(float(upper), float(forearm))
            if value < best_value:
                best_value = value
                best_upper = float(upper)
                best_forearm = float(forearm)

    upper_span = (upper_bounds[1] - upper_bounds[0]) / (grid_steps - 1)
    forearm_span = (forearm_bounds[1] - forearm_bounds[0]) / (grid_steps - 1)
    low_upper = max(upper_bounds[0], best_upper - upper_span)
    high_upper = min(upper_bounds[1], best_upper + upper_span)
    low_forearm = max(forearm_bounds[0], best_forearm - forearm_span)
    high_forearm = min(forearm_bounds[1], best_forearm + forearm_span)

    for _ in range(refine_iterations):
        for upper in np.linspace(low_upper, high_upper, 5):
            for forearm in np.linspace(low_forearm, high_forearm, 5):
                value = objective(float(upper), float(forearm))
                if value < best_value:
                    best_value = value
                    best_upper = float(upper)
                    best_forearm = float(forearm)
        half_upper = (high_upper - low_upper) * 0.2
        half_forearm = (high_forearm - low_forearm) * 0.2
        low_upper = max(upper_bounds[0], best_upper - half_upper)
        high_upper = min(upper_bounds[1], best_upper + half_upper)
        low_forearm = max(forearm_bounds[0], best_forearm - half_forearm)
        high_forearm = min(forearm_bounds[1], best_forearm + half_forearm)

    return best_upper, best_forearm


# --------------------------------------------------------------------------- #
# Public fit and marker-fitted inertia.                                        #
# --------------------------------------------------------------------------- #
def fit_arm_segment_dimensions(
    markers: Mapping[str, Any],
    settings: ArmSegmentSettings,
    event_frames: Mapping[str, int],
    *,
    grid_steps: int = 41,
    refine_iterations: int = 30,
) -> MarkerSegmentFitReport:
    """Fit upper-arm and forearm lengths to anonymous marker trajectories.

    Args:
        markers: Mapping of marker name to ``(T, 3)`` trajectories in
            metres.  Must contain the three markers named by *settings*;
            non-finite rows are treated as missing samples.
        settings: Subject settings supplying model lengths, bounds and
            tolerances.  No length or tolerance is hard-coded here.
        event_frames: Mapping of event name (e.g. ``"address"``,
            ``"impact"``) to frame index.
        grid_steps: Coarse grid points per axis (``>= 5``).
        refine_iterations: Local refinement passes (``>= 0``).

    Returns:
        A :class:`MarkerSegmentFitReport`.  When the marker RMS residual
        would get worse (or is unreconstructable) the fit is refused,
        ``accepted`` is ``False``, and the model lengths are reported
        unchanged with a ``refusal_reason``.

    Raises:
        ValueError: If settings, markers or event frames violate their
            contracts.
    """
    _validate_settings(settings)
    if isinstance(grid_steps, bool) or not isinstance(grid_steps, int):
        raise ValueError(f"grid_steps must be an integer, got {grid_steps!r}")
    if grid_steps < 5:
        raise ValueError(f"grid_steps must be >= 5, got {grid_steps}")
    if isinstance(refine_iterations, bool) or not isinstance(refine_iterations, int):
        raise ValueError(
            f"refine_iterations must be an integer, got {refine_iterations!r}"
        )
    if refine_iterations < 0:
        raise ValueError(f"refine_iterations must be >= 0, got {refine_iterations}")

    required = (
        settings.shoulder_marker,
        settings.elbow_marker,
        settings.wrist_marker,
    )
    arrays, n_frames = _validate_markers(markers, required)
    events = _validate_event_frames(event_frames, n_frames)
    marker_lengths = _marker_lengths(arrays, settings)
    geometry = _event_geometry(arrays, events, settings)

    model_upper = settings.upper_arm.model_length_m
    model_forearm = settings.forearm.model_length_m
    fitted_upper, fitted_forearm = model_upper, model_forearm
    refusal_reason: str | None = None

    rms_before = _marker_rms(arrays, model_upper, model_forearm, settings)
    if not geometry:
        refusal_reason = "no_finite_event_frames"
        rms_after = rms_before
    else:
        candidate_upper, candidate_forearm = _bounded_search(
            lambda upper, forearm: _objective(
                upper, forearm, geometry, marker_lengths, settings
            ),
            (settings.upper_arm.min_length_m, settings.upper_arm.max_length_m),
            (settings.forearm.min_length_m, settings.forearm.max_length_m),
            grid_steps=grid_steps,
            refine_iterations=refine_iterations,
        )
        rms_after = _marker_rms(arrays, candidate_upper, candidate_forearm, settings)
        if not math.isfinite(rms_after) and not math.isfinite(rms_before):
            refusal_reason = "no_reconstructable_frames"
            rms_after = rms_before
        elif not math.isfinite(rms_after) or (
            rms_after > rms_before + settings.marker_rms_tolerance_m
        ):
            refusal_reason = "marker_rms_worse"
            rms_after = rms_before
        else:
            fitted_upper, fitted_forearm = candidate_upper, candidate_forearm

    segments = (
        SegmentLengthRecord(
            name=settings.upper_arm.name,
            marker_length_m=marker_lengths[settings.upper_arm.name],
            model_length_m=model_upper,
            fitted_length_m=fitted_upper,
            tolerance_m=settings.upper_arm.length_tolerance_m,
        ),
        SegmentLengthRecord(
            name=settings.forearm.name,
            marker_length_m=marker_lengths[settings.forearm.name],
            model_length_m=model_forearm,
            fitted_length_m=fitted_forearm,
            tolerance_m=settings.forearm.length_tolerance_m,
        ),
    )
    elbow = tuple(
        ElbowFlexionRecord(
            event=event.name,
            marker_deg=event.marker_deg,
            model_before_deg=implied_elbow_flexion_deg(
                model_upper, model_forearm, event.shoulder_wrist_m
            ),
            model_after_deg=implied_elbow_flexion_deg(
                fitted_upper, fitted_forearm, event.shoulder_wrist_m
            ),
            tolerance_deg=settings.elbow_tolerance_deg,
        )
        for event in geometry
    )

    return MarkerSegmentFitReport(
        segments=segments,
        elbow=elbow,
        marker_rms_before_m=rms_before,
        marker_rms_after_m=rms_after,
        marker_rms_tolerance_m=settings.marker_rms_tolerance_m,
        accepted=refusal_reason is None,
        refusal_reason=refusal_reason,
    )


def fitted_segment_inertia(
    *,
    length_m: float,
    mass_kg: float,
    gyration_ratios: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Principal inertia moments for a marker-fitted segment length.

    Args:
        length_m: Fitted segment length in metres.
        mass_kg: Segment mass in kilograms.
        gyration_ratios: de-Leva-style radius-of-gyration ratios.

    Returns:
        The three principal moments ``(Ixx, Iyy, Izz)`` in kg*m^2.

    Raises:
        ValueError: If mass, length or any ratio is not strictly positive
            and finite.
    """
    tensor = inertia_from_gyration_radii(mass_kg, length_m, gyration_ratios)
    return (
        float(tensor[0, 0]),
        float(tensor[1, 1]),
        float(tensor[2, 2]),
    )
