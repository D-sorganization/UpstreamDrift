"""Analyze one :class:`SwingCapture` into the capture manifest (#17824).

Every metric shares one Top, one plane and one clock. A metric that cannot be
computed is published with a reason, never as zero.

Bounds are first-order limits. A segment orientation error of at most ``u``
moves a relative angle by at most ``2u``, or ``2u / cos(middle angle)`` for the
outer Cardan angles, and a central-difference rate by about ``u / dt``. Peak
timing covers every frame whose rate is within that error of the peak, and never
less than one frame. Top itself is taken as exact. A fit residual is propagated
the same way. Noisy captures should be filtered first, with the limit describing
the filtered orientations.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from src.shared.python.anatomical_angles.wrist_release import (
    WristRelease,
    wrist_release,
)
from src.shared.python.biomechanics.conventions import (
    ORDER_CONVENTIONS,
    FunctionalSwingPlane,
    SegmentRotation,
    SequenceConvention,
    SequencePeak,
    SequenceReport,
    analyze_sequence,
    find_shaft_horizontal,
    find_top,
    fit_functional_swing_plane,
    project_segment,
)
from src.shared.python.biomechanics.golf_trajectory import Array
from src.shared.python.biomechanics.x_factor_conventions import (
    XFactorConvention,
    x_factor_series,
    x_factor_stretch,
)
from src.shared.python.core.handedness import lead_side, trail_side

from .capture import SwingCapture
from .capture_curves import (
    ARM_ROLES,
    AXIAL_ROLL_SEGMENTS,
    LONG_AXIS,
    SEQUENCE_SEGMENTS,
    WRIST_COMPONENTS,
    Curve,
    arm_rotations,
    capture_curves,
    rate_error,
)
from .manifest import SwingReportManifest, validate_manifest

WRIST_EVENTS: tuple[str, ...] = ("Top", "P6", "Impact")
_LEFT_HAND, _RIGHT_HAND = [1, 1], [-1, -1]

Channel = dict[str, Any]
Error = Callable[[float], float]


@dataclass(frozen=True)
class SwingCaptureAnalysis:
    """The validated manifest and the full series behind its numbers."""

    manifest: SwingReportManifest
    sequence: SequenceReport
    x_factor_deg: Mapping[XFactorConvention, Array]
    wrists: Mapping[str, WristRelease]
    curves: Mapping[str, Curve]


def _missing(units: str, detail: str, reason: str = "missing_input") -> Channel:
    return {"units": units, "reason": reason, "detail": detail}


class _Channels:
    """Builds channels that carry the capture's provenance and errors."""

    def __init__(self, capture: SwingCapture) -> None:
        self._capture = capture
        self.times_s = capture.times_s
        self._limit = capture.context.rotation_limit_rad
        self._residual = capture.context.rotation_residual_rad

    def estimate(
        self, units: str, value: float, error: Error, event: str | None = None
    ) -> Channel:
        """Publish ``value``; ``error`` maps an orientation error to channel units."""
        limit = error(self._limit)
        if not np.isfinite([value, limit]).all():
            return _missing(units, "Missing or indeterminate at this event")
        channel: Channel = {
            "units": units,
            "value": float(value),
            "bounds": [float(value - limit), float(value + limit)],
            "provenance": self._capture.provenance,
        }
        if self._capture.provenance == "fitted" and self._residual is not None:
            channel["residual"] = float(error(self._residual))
        if event is not None:
            channel["event"] = event
        return channel


def _linear(slope: float) -> Error:
    """Error in channel units that grows by ``slope`` per radian."""
    return lambda u: slope * u


def _timing_error(peak: SequencePeak, rate: Array, clock: Array, gain: Array) -> Error:
    """Reach (ms) of the frames whose rate the error could lift to the peak."""
    at_peak = float(gain[np.argmin(np.abs(clock - peak.time_s))])

    def error(u: float) -> float:
        near = rate + (gain + at_peak) * u >= peak.speed_rad_s
        reach = float(np.abs(clock[near] - peak.time_s).max(initial=0.0))
        return max(reach * 1e3, peak.resolution_ms)

    return error


def _club(capture: SwingCapture) -> tuple[FunctionalSwingPlane, float, float]:
    """Return the swing plane, Top and P6, all in capture seconds."""
    context = capture.context
    plane = fit_functional_swing_plane(
        capture.times_s, capture.clubhead_m, context.plane_window_s
    )
    club = SegmentRotation(capture.rotations["club"], np.array(LONG_AXIS))
    rate = project_segment(capture.times_s, club, plane).series()
    after_address = capture.times_s >= context.address_s
    top = find_top(
        capture.times_s[after_address], rate[after_address], impact_s=context.impact_s
    )
    grip_to_head_up = -club.rotations[:, 2, 1]
    p6 = find_shaft_horizontal(
        capture.times_s, grip_to_head_up, top_s=top, impact_s=context.impact_s
    )
    return plane, top, p6


def _complete(capture: SwingCapture, name: str, start_s: float, end_s: float) -> bool:
    """Whether a segment has every rate between two times (one frame margin)."""
    if name not in capture.rotations:
        return False
    first = max(int(np.searchsorted(capture.times_s, start_s)) - 1, 0)
    last = int(np.searchsorted(capture.times_s, end_s)) + 2
    return bool(np.isfinite(capture.rotations[name][first:last]).all())


def _sequence(
    capture: SwingCapture, plane: FunctionalSwingPlane, top_s: float
) -> SequenceReport:
    impact = capture.context.impact_s
    segments = {
        name: SegmentRotation(capture.rotations[name], np.array(LONG_AXIS))
        for name in SEQUENCE_SEGMENTS
        if _complete(capture, name, top_s, impact)
    }
    return analyze_sequence(
        capture.times_s, segments, plane, top_s=top_s, impact_s=impact
    )


def _peak_channels(
    capture: SwingCapture, report: SequenceReport, top_s: float, make: _Channels
) -> dict[str, Channel]:
    """Peak speed, timing before Impact and speed gain for each convention."""
    times, impact = capture.times_s, capture.context.impact_s
    inside = (times >= top_s) & (times <= impact)
    per_radian = rate_error(times)
    channels: dict[str, Channel] = {}
    for convention in ORDER_CONVENTIONS:
        peaks = report.peaks[convention]
        for position, name in enumerate(SEQUENCE_SEGMENTS):
            key = f"sequence_{convention.value}_{name}"
            peak = peaks.get(name)
            if peak is None:
                detail = f"No complete {name} rotation between Top and Impact"
                channels[f"{key}_peak_speed"] = _missing("deg/s", detail)
                channels[f"{key}_peak_before_impact"] = _missing("ms", detail)
            else:
                gain = float(per_radian[np.argmin(np.abs(times - peak.time_s))])
                channels[f"{key}_peak_speed"] = make.estimate(
                    "deg/s",
                    np.rad2deg(peak.speed_rad_s),
                    _linear(float(np.rad2deg(gain))),
                )
                rate = np.abs(report.projections[name].series(convention)[inside])
                timing = _timing_error(peak, rate, times[inside], per_radian[inside])
                channels[f"{key}_peak_before_impact"] = (
                    make.estimate("ms", peak.before_impact_ms, timing)
                    if peak.timing == "resolved"
                    else _missing(
                        "ms",
                        "Peak lies within one frame of Top or Impact",
                        "unresolved",
                    )
                )
            if position:
                channels[f"{key}_speed_gain"] = _gain_channel(
                    peaks,
                    SEQUENCE_SEGMENTS[position - 1],
                    name,
                    times,
                    per_radian,
                    make,
                )
    return channels


def _gain_channel(
    peaks: Mapping[str, Any],
    proximal: str,
    distal: str,
    times: Array,
    per_radian: Array,
    make: _Channels,
) -> Channel:
    """Ratio of a segment's peak speed to its proximal neighbour's."""
    if proximal not in peaks or distal not in peaks:
        return _missing("ratio", f"Needs both {proximal} and {distal} peaks")
    slow, fast = peaks[proximal], peaks[distal]
    errors = [
        float(per_radian[np.argmin(np.abs(times - peak.time_s))])
        for peak in (slow, fast)
    ]
    if slow.speed_rad_s <= 0:
        return _missing("ratio", f"{proximal} never turns downswing", "not_applicable")
    ratio = fast.speed_rad_s / slow.speed_rad_s

    def error(u: float) -> float:
        floor = slow.speed_rad_s - errors[0] * u
        return (errors[1] + ratio * errors[0]) * u / floor if floor > 0 else np.inf

    return make.estimate("ratio", ratio, error)


def _curve_channel(
    curves: Mapping[str, Curve],
    name: str,
    events: Mapping[str, float],
    event: str,
    make: _Channels,
) -> Channel:
    """Read one curve and its error at an event."""
    curve = curves[name]
    value, slope = (
        float(np.interp(events[event], make.times_s, series))
        for series in (curve.values, curve.slope)
    )
    return make.estimate(curve.units, value, _linear(slope), event)


def _event_channels(
    curves: Mapping[str, Curve], events: Mapping[str, float], make: _Channels
) -> dict[str, Channel]:
    """Roll of the arm and club at Impact; wrist and forearm at every event."""
    channels = {
        f"axial_roll_{name}_impact": _curve_channel(
            curves, f"axial_roll_{name}", events, "Impact", make
        )
        if f"axial_roll_{name}" in curves
        else _missing("deg/s", f"No {name} rotation")
        for name in AXIAL_ROLL_SEGMENTS
    }
    names = [
        f"{role}_{name}"
        for role in ARM_ROLES
        for component in WRIST_COMPONENTS
        for name in (component, f"{component}_rate")
    ]
    names += [f"{role}_helical_rate" for role in ARM_ROLES]
    for name in names:
        for event in WRIST_EVENTS:
            channels[f"{name}_{event.lower()}"] = _curve_channel(
                curves, name, events, event, make
            )
    return channels


def _x_factor(
    capture: SwingCapture, top_s: float, p6_s: float
) -> Mapping[XFactorConvention, Array]:
    """Both X-Factor series, or none unless both segments span Top to P6."""
    if not all(_complete(capture, n, top_s, p6_s) for n in ("pelvis", "thorax")):
        return MappingProxyType({})
    pelvis, thorax = capture.rotations["pelvis"], capture.rotations["thorax"]
    return x_factor_series(capture.times_s, pelvis, thorax, capture.context.handedness)


def _x_factor_channels(
    curves: Mapping[str, Curve], events: Mapping[str, float], make: _Channels
) -> dict[str, Channel]:
    """X-Factor at Top and stretch to P6, each within one convention."""
    top_s, p6_s, times = events["Top"], events["P6"], make.times_s
    transition = (times >= top_s) & (times <= p6_s)
    channels = {}
    for convention in XFactorConvention:
        key = f"x_factor_{convention.value}"
        if key not in curves:
            detail = "Needs pelvis and thorax rotations from Top to P6"
            channels[f"{key}_top"] = _missing("deg", detail)
            channels[f"{key}_stretch"] = _missing("deg", detail)
            continue
        curve = curves[key]
        found = x_factor_stretch(
            times, curve.values, top_s=top_s, transition_end_s=p6_s
        )
        at_top = float(np.interp(top_s, times, curve.slope))
        worst = float(np.max(curve.slope[transition]))
        channels[f"{key}_top"] = _curve_channel(curves, key, events, "Top", make)
        channels[f"{key}_stretch"] = make.estimate(
            "deg", found.stretch_deg, _linear(at_top + worst)
        )
    return channels


def _wrists(capture: SwingCapture) -> Mapping[str, WristRelease]:
    handedness = capture.context.handedness
    sides = {"lead": lead_side(handedness), "trail": trail_side(handedness)}
    return MappingProxyType(
        {
            role: wrist_release(
                capture.times_s,
                *arm_rotations(capture, role),
                sides[role],
                receipt_path=f"swing_capture:{capture.provenance}",
            )
            for role in ARM_ROLES
        }
    )


def _shaft(capture: SwingCapture) -> dict[str, Any]:
    """Flexible-shaft deflection at Impact, or why there is none."""
    fit = capture.context.shaft
    shaft: dict[str, Any] = {"model": "flexible", "frame": "club"}
    if fit is None:
        absent = _missing("mm", "No flexible-shaft fit was supplied")
        return {**shaft, "lead_lag": absent, "toe_up_droop": dict(absent)}
    # The manifest counts toe-up as positive; the bend trace counts toe-down.
    for name, value in (("lead_lag", fit.lead_mm), ("toe_up_droop", -fit.droop_mm)):
        shaft[name] = {
            "units": "mm",
            "value": value,
            "bounds": [value - fit.limit_mm, value + fit.limit_mm],
            "provenance": "fitted",
            "residual": fit.residual_mm,
            "event": "Impact",
        }
    return shaft


def analyze_capture(capture: SwingCapture) -> SwingCaptureAnalysis:
    """Compute every convention once and publish a validated manifest.

    Raises:
        ValueError: If the clubhead path has no plane, Top or P6 cannot be found,
            or fewer than two sequence segments are complete.
        SwingReportContractError: If the result breaks the manifest contract.
    """
    context, times = capture.context, capture.times_s
    plane, top, p6 = _club(capture)
    events = {
        "Address": context.address_s,
        "Top": top,
        "P6": p6,
        "Impact": context.impact_s,
    }
    if context.finish_s is not None:
        events["Finish"] = context.finish_s

    def elapsed_ms(time_s: float) -> float:
        return float((time_s - times[0]) * 1e3)

    make = _Channels(capture)
    sequence = _sequence(capture, plane, top)
    x_factor, arms = _x_factor(capture, top, p6), _wrists(capture)
    curves = capture_curves(capture, plane, x_factor, arms)
    left_leads = lead_side(context.handedness) == "L"
    manifest = validate_manifest(
        {
            "schema_version": "1.0.0",
            "handedness": context.handedness,
            "signs": {
                "lead": list(_LEFT_HAND if left_leads else _RIGHT_HAND),
                "trail": list(_RIGHT_HAND if left_leads else _LEFT_HAND),
            },
            "clock": {
                "time_base": "capture_start",
                "dt_ms": float(np.diff(times).max() * 1e3),
                "impact_offset_ms": -elapsed_ms(context.impact_s),
            },
            "events": {
                name: {
                    "elapsed_ms": elapsed_ms(time_s),
                    "provenance": capture.provenance,
                }
                for name, time_s in events.items()
            },
            "conventions": {
                "top": "shaft_angular_velocity_reversal_in_fsp",
                "sequence": [convention.value for convention in SequenceConvention],
                "wrist_forearm": "ISB_Wu_2005",
                "x_factor": [convention.value for convention in XFactorConvention],
                "plane": {
                    "window_ms": [elapsed_ms(t) for t in plane.window_s],
                    "normal": plane.normal.tolist(),
                    "rms_m": plane.rms_m,
                },
            },
            "shaft": _shaft(capture),
            "metrics": {
                **_peak_channels(capture, sequence, top, make),
                **_x_factor_channels(curves, events, make),
                **_event_channels(curves, events, make),
            },
        }
    )
    return SwingCaptureAnalysis(
        manifest=manifest,
        sequence=sequence,
        x_factor_deg=x_factor,
        wrists=arms,
        curves=curves,
    )
