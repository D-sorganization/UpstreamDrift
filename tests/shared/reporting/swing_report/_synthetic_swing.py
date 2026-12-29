"""One analytic swing, as segment rotations or as landmark points (#17824).

World axes: Z up, golfer faces +X, target along +Y (right-handed golfer).
Segment axes: X volar or anterior, Y proximal or up, Z toward the subject's
right in the anatomical position. Nothing here comes from a real capture.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from src.shared.python.anatomical_angles.wrist import SIDE_SIGN
from src.shared.python.motion_pipeline.contracts import (
    Calibration,
    Keypoint,
    KeypointFrame,
    KeypointSequence,
    Marker,
    MarkerFrame,
    MarkerTrajectory,
)
from src.shared.python.reporting.swing_report.capture import (
    FittedShaft,
    LandmarkMap,
    SegmentLandmarks,
    SwingCapture,
    SwingContext,
)

DT = 0.004
TIMES = 0.5 + np.arange(376) * DT  # the capture clock does not start at zero
ADDRESS_S, TOP_S, IMPACT_S, FINISH_S = 0.5, 1.3, 1.6, 1.9
CLUB_LENGTH_M = 1.1
PEAK_S = {"pelvis": 1.46, "thorax": 1.50, "lead_upper_arm": 1.54, "club": 1.58}
PEAK_RATE = {"pelvis": 8.0, "thorax": 12.0, "lead_upper_arm": 16.0, "club": 35.0}
UPRIGHT = np.column_stack([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
UP = np.array([0.0, 0.0, 1.0])
LANDMARK_OFFSETS = {"origin": (0, 0, 0), "up": (0, 0.2, 0), "right": (0, 0, 0.1)}


def rate(name: str, times: np.ndarray = TIMES) -> np.ndarray:
    """Rotation rate that reverses exactly at Top and peaks at ``PEAK_S``."""
    phase = (times - TOP_S) / (PEAK_S[name] - TOP_S)
    wave = np.sin(np.pi / 2 * np.clip(phase, 0.0, 2.0))
    downswing = PEAK_RATE[name] * (0.15 * wave + 0.85 * wave**8)
    backswing = -np.pi * np.sin(np.pi * (times - ADDRESS_S) / (TOP_S - ADDRESS_S))
    share = {"pelvis": 0.2, "thorax": 0.45, "lead_upper_arm": 0.7, "club": 1.1}[name]
    return np.where(times < TOP_S, share * backswing, downswing)


def angle(name: str) -> np.ndarray:
    """Integral of :func:`rate`, zero at Impact."""
    fine = np.linspace(TIMES[0], TIMES[-1], (len(TIMES) - 1) * 40 + 1)
    values = rate(name, fine)
    total = np.concatenate([[0.0], np.cumsum((values[1:] + values[:-1]) / 2)])
    total *= fine[1] - fine[0]
    return (total - np.interp(IMPACT_S, fine, total))[::40]


@dataclass(frozen=True)
class SyntheticSwing:
    handedness: str
    normal: np.ndarray
    rotations: dict[str, np.ndarray]
    clubhead_m: np.ndarray
    wrist_deg: dict[str, np.ndarray]


def _spin(axis: np.ndarray, turn: np.ndarray, start: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(turn[:, None] * axis).as_matrix() @ start


def _reflect(rotations: np.ndarray) -> np.ndarray:
    """Mirror across the sagittal plane, keeping each frame right-handed."""
    return np.diag([1.0, -1.0, 1.0]) @ rotations @ np.diag([1.0, 1.0, -1.0])


def make_swing(handedness: str = "right") -> SyntheticSwing:
    """Build a right-handed swing; a left-handed one is its exact mirror image."""
    tilt = np.radians(40.0)
    normal = np.array([np.sin(tilt), 0.0, np.cos(tilt)])
    shaft = np.array([np.cos(tilt), 0.0, -np.sin(tilt)])
    club = np.column_stack([np.cross(-shaft, normal), -shaft, normal])
    lean = Rotation.from_euler("y", 25.0, degrees=True).as_matrix() @ UPRIGHT
    spine = lean[:, 1]
    rotations = {
        "pelvis": _spin(spine, angle("pelvis"), lean),
        "thorax": _spin(spine, angle("thorax"), lean),
        "lead_upper_arm": _spin(normal, angle("lead_upper_arm"), UPRIGHT),
        "trail_upper_arm": _spin(normal, angle("lead_upper_arm"), UPRIGHT),
        "club": _spin(normal, angle("club"), club),
    }
    phase = (TIMES - ADDRESS_S) * 4.0
    wrist = {
        "flexion": 20.0 * np.sin(phase),
        "ulnar_deviation": -25.0 * np.cos(phase),
        "pronation": 30.0 * np.sin(0.7 * phase),
    }
    zero = np.zeros(len(TIMES))
    for role, side in (("lead", "L"), ("trail", "R")):
        elbow = np.radians(np.column_stack([zero + 10.0, zero, wrist["pronation"]]))
        hinge = np.radians(
            np.column_stack([wrist["flexion"], wrist["ulnar_deviation"], zero])
        )
        for segment, parent, joint in (
            ("forearm", "upper_arm", elbow),
            ("hand", "forearm", hinge),
        ):
            local = Rotation.from_euler("ZXY", joint * SIDE_SIGN[side]).as_matrix()
            rotations[f"{role}_{segment}"] = rotations[f"{role}_{parent}"] @ local
    if handedness == "left":
        rotations = {name: _reflect(value) for name, value in rotations.items()}
        # Mirroring reverses the sense of every rotation in the plane.
        normal = -np.diag([1.0, -1.0, 1.0]) @ normal
    clubhead = UP - CLUB_LENGTH_M * rotations["club"][:, :, 1]
    return SyntheticSwing(handedness, normal, rotations, clubhead, wrist)


def landmark_map(names: list[str], up_axis: str | None = None) -> LandmarkMap:
    return LandmarkMap(
        segments={
            name: SegmentLandmarks(
                up=(f"{name}_origin", f"{name}_up"),
                right=(f"{name}_origin", f"{name}_right"),
            )
            for name in names
        },
        clubhead="clubhead",
        up_axis=up_axis,
    )


def landmark_points(swing: SyntheticSwing) -> dict[str, np.ndarray]:
    points = {"clubhead": swing.clubhead_m}
    for index, (name, rotation) in enumerate(swing.rotations.items()):
        origin = np.array([0.1 * index, 0.0, 1.0])
        for suffix, offset in LANDMARK_OFFSETS.items():
            points[f"{name}_{suffix}"] = origin + rotation @ np.array(offset, float)
    return points


def _y_up(points: np.ndarray) -> np.ndarray:
    return np.column_stack([points[:, 0], points[:, 2], -points[:, 1]])


def marker_trajectory(swing: SyntheticSwing) -> MarkerTrajectory:
    """The swing as a Y-up marker capture, the C3D convention in this repo."""
    points = {name: _y_up(p) for name, p in landmark_points(swing).items()}
    return MarkerTrajectory(
        id="synthetic",
        frames=[
            MarkerFrame(
                timestamp=float(time),
                markers={
                    name: Marker(name=name, x=p[i, 0], y=p[i, 1], z=p[i, 2])
                    for name, p in points.items()
                },
            )
            for i, time in enumerate(TIMES)
        ],
        calibration=Calibration(id="synthetic", source_fps=1 / DT, world_up_axis="+Y"),
    )


def keypoint_sequence(swing: SyntheticSwing, *, depth: bool = True) -> KeypointSequence:
    """The swing as named video keypoints in metres, Z up."""
    points = landmark_points(swing)
    return KeypointSequence(
        id="synthetic-video",
        frames=[
            KeypointFrame(
                timestamp=float(time),
                schema_name="custom",
                keypoints=[
                    Keypoint(
                        name=name, x=p[i, 0], y=p[i, 1], z=p[i, 2] if depth else None
                    )
                    for name, p in points.items()
                ],
            )
            for i, time in enumerate(TIMES)
        ],
        metadata={"unit_system": "meters"},
    )


LIMIT_RAD = 1e-6
SHAFT = FittedShaft(lead_mm=12.0, droop_mm=-7.0, limit_mm=1.5, residual_mm=0.4)


def make_context(handedness: str = "right", **changes: Any) -> SwingContext:
    values: dict[str, Any] = {
        "handedness": handedness,
        "address_s": ADDRESS_S,
        "impact_s": IMPACT_S,
        "finish_s": FINISH_S,
        "plane_window_s": (1.4, 1.6),
        "rotation_limit_rad": LIMIT_RAD,
    }
    return SwingContext(**{**values, **changes})


def make_capture(handedness: str = "right", **changes: Any) -> SwingCapture:
    swing = make_swing(handedness)
    return SwingCapture(
        times_s=TIMES,
        rotations=swing.rotations,
        clubhead_m=swing.clubhead_m,
        provenance="measured",
        context=make_context(handedness, **changes),
        lines_m=playback_lines(swing),
    )


def bow_lead_wrist(capture: SwingCapture, degrees: float) -> SwingCapture:
    """The same right-handed swing with the lead wrist bowed further throughout."""
    bow = Rotation.from_euler("z", np.radians(degrees) * SIDE_SIGN["L"][0]).as_matrix()
    forearm, hand = (capture.rotations[f"lead_{n}"] for n in ("forearm", "hand"))
    bowed = forearm @ bow @ forearm.transpose(0, 2, 1) @ hand
    return replace(capture, rotations={**capture.rotations, "lead_hand": bowed})


def averaged_reference() -> dict[str, Any]:
    """An invented averaged profile: event values with their spread, no curves."""

    def channel(value: float, spread: float) -> dict[str, Any]:
        return {
            "units": "deg",
            "value": value,
            "bounds": [value - spread, value + spread],
            "provenance": "measured",
            "event": "Top",
        }

    return {
        "kind": "averaged",
        "schema_version": "1.0.0",
        "label": "Synthetic Average",
        "sample_count": 12,
        "events": {
            "Top": {"from_impact_ms": -270.0, "limit_ms": 15.0},
            "Impact": {"from_impact_ms": 0.0, "limit_ms": 0.0},
        },
        "metrics": {
            "lead_flexion_top": channel(5.0, 4.0),
            "x_factor_cardan_axial_top": channel(45.0, 6.0),
        },
    }


VIDEO = "data:video/mp4;base64,AAAA"


def playback_lines(swing: SyntheticSwing) -> dict[str, np.ndarray]:
    """A stick figure around the analytic swing, with a bending shaft."""

    def along(name: str, start: np.ndarray, offset: tuple[float, ...]) -> np.ndarray:
        return start + swing.rotations[name] @ np.array(offset, float)

    grip = np.broadcast_to(UP, (len(TIMES), 3))
    hips = grip + np.array([-0.55, 0.0, -0.05])
    neck = along("thorax", hips, (0, 0.5, 0))
    sway = 0.03 * np.sin(np.pi * (TIMES - ADDRESS_S) / (IMPACT_S - ADDRESS_S))
    bend = [
        grip
        + share * (swing.clubhead_m - grip)
        + (4 * share * (1 - share) * sway)[:, None] * swing.rotations["club"][:, :, 0]
        for share in np.linspace(0.0, 1.0, 6)
    ]
    lines = {
        "pelvis": [along("pelvis", hips, (0, 0, z)) for z in (-0.15, 0.15)],
        "thorax": [hips, neck],
        "club": bend,
    }
    for role, side in (("lead", -0.2), ("trail", 0.2)):
        lines[f"{role}_arm"] = [along("thorax", neck, (0, 0, side)), grip]
    return {name: np.stack(points, axis=1) for name, points in lines.items()}


def portfolio(*reports: dict[str, Any]) -> dict[str, Any]:
    """An offline portfolio of the given reports, the first two compared."""
    names = [f"swing-{index}" for index in range(1, len(reports) + 1)]
    turns = np.linspace(0.0, 6.0, 24)
    return {
        "kind": "portfolio",
        "schema_version": "1.0.0",
        "title": "Synthetic Swings",
        "reports": [
            {"id": name, "report": report, "video": None}
            for name, report in zip(names, reports, strict=True)
        ],
        "comparisons": [
            {"baseline": names[0], "comparison": name, "pairing": None}
            for name in names[1:]
        ],
        "what_if": {
            "dispersion": {
                "report": names[0],
                "label": "Synthetic Dispersion",
                "provenance": "simulated",
                "shots_m": [
                    [float(9 * np.sin(3 * t) + 2), float(210 + 14 * np.cos(2 * t))]
                    for t in turns
                ],
            },
            "sensitivity": {
                "report": names[0],
                "label": "Synthetic Sensitivity",
                "provenance": "simulated",
                "rows": [
                    {
                        "parameter": name,
                        "change": change,
                        "units": units,
                        "metric": "Face Angle at Impact",
                        "metric_units": "deg",
                        "delta": delta,
                        "bounds": [delta - 0.4, delta + 0.4],
                    }
                    for name, change, units, delta in (
                        ("Grip Rotation", 5.0, "deg", 2.1),
                        ("Stance Width", 40.0, "mm", -0.2),
                        ("Ball Position", 20.0, "mm", -0.9),
                    )
                ],
            },
        },
    }


def thinned(report: dict[str, Any], step: int = 25) -> dict[str, Any]:
    """Keep every ``step``-th sample of a few curves, for a small UI fixture."""
    keep = re.compile(
        r"(sequence|axial_roll|x_factor)_|lead_(flexion|ulnar_deviation|pronation)$"
    )
    curves, playback = report["curves"], report["playback"]
    return {
        **report,
        "curves": {
            "elapsed_ms": curves["elapsed_ms"][::step],
            "series": {
                name: {
                    **curve,
                    "values": curve["values"][::step],
                    "limits": curve["limits"][::step],
                }
                for name, curve in curves["series"].items()
                if keep.match(name)
            },
        },
        "playback": {
            "elapsed_ms": playback["elapsed_ms"][::step],
            "lines": {n: line[::step] for n, line in playback["lines"].items()},
        },
    }
