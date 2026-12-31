"""Native-clock SwingLab curves for explicitly reviewed frame conventions (#17939)."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.motion_capture import swinglab_kinetics as kinetics
from src.shared.python.biomechanics.golf_trajectory import angular_velocity
from src.shared.python.biomechanics.joint_conventions import anatomical_joint_angles
from src.shared.python.biomechanics.x_factor_conventions import (
    XFactorConvention,
    x_factor_series,
)
from src.shared.python.core.handedness import Handedness, lead_side, trail_side
from src.shared.python.motion_pipeline import MarkerTrajectory

Array = NDArray[np.float64]


class Derivation(BaseModel):
    """Frame review for the batch. ISB means the stored segment axes are calibrated."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    frame: Literal["Z-up"]
    isb_handedness: Handedness | None = None
    club_preset: Literal["driver", "3_wood", "7_iron", "sand_wedge"] | None = None


def marker_positions(stream: MarkerTrajectory, name: str) -> Array:
    """Return the named SI path in file order, with no gap filling."""
    if not name.strip():
        raise ValueError("Identify a marker by name")
    xyz = np.full((len(stream.frames), 3), np.nan)
    for i, frame in enumerate(stream.frames):
        point = frame.markers.get(name)
        if point is not None and not point.occluded:
            xyz[i] = point.x, point.y, point.z
    return xyz


def _basis(stream: MarkerTrajectory, name: str) -> Array:
    basis = np.full((len(stream.frames), 3, 3), np.nan)
    if stream.rotations:
        for i, poses in enumerate(stream.rotations):
            point = stream.frames[i].markers.get(name)
            if name in poses and point is not None and not point.occluded:
                basis[i] = poses[name]
    return basis


def _wrist(stream: MarkerTrajectory, side: str) -> Array:
    """ISB radius to third metacarpal. Flexion and ulnar deviation are positive."""
    radius = _basis(stream, side + "ForeArm")
    relative = radius.transpose(0, 2, 1) @ _basis(stream, side + "Hand")
    valid = np.isfinite(relative).all(axis=(1, 2))
    angles = np.full((len(relative), 2), np.nan)
    if valid.any():
        result = anatomical_joint_angles(relative[valid], "isb_wrist", degrees=True)
        angles[valid] = np.where(result.singular[:, None], np.nan, result.values[:, :2])
    return angles.T


def _isp(stream: MarkerTrajectory, club: Array, rate: float, preset: str) -> Array:
    """Signed projections onto the same oriented ISP axes as the viewer."""
    grip = (marker_positions(stream, "LHand") + marker_positions(stream, "RHand")) / 2
    grip[np.linalg.norm(grip - club, axis=1) < 1e-6] = np.nan
    force = kinetics.club_net_wrench(club, grip, rate, kinetics.CLUB_PRESETS[preset])
    plane = kinetics.osculating_planes(club, rate)
    speed = np.linalg.norm(plane.velocity_mps, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        tangent = plane.velocity_mps / speed
    axes = (tangent, np.cross(plane.normal, tangent), plane.normal)
    parts = np.einsum("ij,kij->ki", force.force_n, np.stack(axes))
    parts[:, ~np.isfinite(plane.normal).all(axis=1)] = np.nan
    return parts


def derive_curves(
    stream: MarkerTrajectory, club: Array, settings: Derivation
) -> dict[str, list[float | None]]:
    """Return reviewed per-frame estimates. Absent evidence produces null samples."""
    times = np.asarray([f.timestamp for f in stream.frames])
    intervals = np.diff(times)
    if len(times) < 10 or club.shape != (len(times), 3) or np.any(intervals <= 0):
        raise ValueError("Require ten or more ordered samples and an aligned club path")
    frame = stream.metadata.get("coordinate_frame", {})
    if frame.get("up_axis", "+Z") != "+Z" or stream.metadata.get("screen_mismatch"):
        raise ValueError("Resolve the capture frame before confirming Z-up")
    curves: dict[str, Array] = {}
    pelvis, thorax = _basis(stream, "Pelvis"), _basis(stream, "UprBody")
    for segment, basis in (("Pelvis", pelvis), ("Thorax", thorax)):
        omega = angular_velocity(times, basis)
        curves[f"{segment} (deg/s)"] = np.rad2deg(omega[:, 2])
    if hand := settings.isb_handedness:
        separation = x_factor_series(times, pelvis, thorax, hand)
        curves["X-Factor (deg)"] = separation[XFactorConvention.HORIZONTAL_PROJECTION]
        for role, side in (("Lead", lead_side(hand)), ("Trail", trail_side(hand))):
            flexion, deviation = _wrist(stream, side)
            curves[f"{role} wrist FE (deg)"] = flexion
            curves[f"{role} wrist RUD (deg)"] = deviation
    if preset := settings.club_preset:
        if not np.allclose(intervals, intervals[0], rtol=1e-6, atol=1e-10):
            raise ValueError("ISP forces require uniform capture timing")
        values = _isp(stream, club, 1.0 / intervals[0], preset)
        for axis, component in zip(
            ("tangential", "radial", "normal"), values, strict=True
        ):
            curves[f"ISP {axis} (N, {preset} preset)"] = component
    return {
        label: [float(v) if np.isfinite(v) else None for v in values]
        for label, values in curves.items()
    }
