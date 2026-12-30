"""Encode segment axes as tagged virtual markers at the C3D output boundary."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from ..contracts import MarkerTrajectory
from .base import ConversionPlan, MocapSinkAdapter, SinkWriteResult
from .trc_sink import _infer_fps

_LENGTH_M = 0.1
_AXIS_TOLERANCE_M = _LENGTH_M * 1e-2


def _triad_axes(matrix: Any) -> np.ndarray:
    """Return local X and Y rows after an explicit SO(3) check at the point of use."""
    basis = np.asarray(matrix, dtype=np.float64)
    if basis.shape != (3, 3) or not np.isfinite(basis).all():
        raise ValueError("Rotation must be a finite 3x3 matrix")
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-6):
        raise ValueError("Rotation must be orthonormal (R.T @ R == I)")
    if not np.isclose(np.linalg.det(basis), 1.0, atol=1e-6):
        raise ValueError("Rotation must be a proper rotation in SO(3) (det == +1)")
    return basis.T[:2]


def _check_poses(data: dict[str, Any]) -> None:
    """Reject malformed rotations from the dumped stream, naming the segment."""
    rotations = data.get("rotations")
    if not rotations:
        return
    frames = data.get("frames") or []
    if len(frames) != len(rotations):
        raise ValueError("Rotations must align one-to-one with frames")
    for frame, poses in zip(frames, rotations, strict=True):
        markers = frame.get("markers") or {}
        for name, matrix in poses.items():
            if name not in markers:
                raise ValueError(f"Rotation references missing segment origin {name!r}")
            _triad_axes(matrix)


@dataclass(frozen=True)
class _Layout:
    """Validated sample stream and ordered point labels shared by preview and export."""

    trajectory: MarkerTrajectory
    labels: list[str]
    triads: list[str]
    rate: float
    up_axis: str


def _layout(channel: MarkerTrajectory) -> _Layout:
    """Recheck mutable samples and identify axes without inventing missing poses."""
    data = channel.model_dump()
    _check_poses(data)
    traj = MarkerTrajectory.model_validate(data)
    rate = _infer_fps(traj)
    if traj.num_frames == 1:
        fallback = traj.calibration.source_fps if traj.calibration else rate
        rate = getattr(channel, "rate_hz", traj.metadata.get("fps", fallback))
    if (
        isinstance(rate, bool)
        or not isinstance(rate, (int, float))
        or not 0 < rate <= np.finfo(np.float32).max
    ):
        raise ValueError("Invalid C3D sample rate")
    if not np.allclose(
        np.diff([f.timestamp for f in traj.frames]), 1 / rate, rtol=1e-6, atol=1e-10
    ):
        raise ValueError("C3D requires uniform sample timing")
    up = traj.calibration.world_up_axis if traj.calibration else "+Z"
    if up not in ("+Y", "+Z"):
        raise ValueError("C3D export supports only +Y or +Z up")
    segments: set[str] = set()
    if traj.rotations:
        for frame, rotations in zip(traj.frames, traj.rotations, strict=True):
            if any(frame.markers[name].occluded for name in rotations):
                raise ValueError("Cannot encode a pose at an occluded origin")
            segments.update(rotations)
    labels: list[str] = []
    triads: list[str] = []
    for name in sorted({key for frame in traj.frames for key in frame.markers}):
        if name in segments:
            group = [name, name + "_X", name + "_Y"]
            labels.extend(group)
            triads.extend(group)
        else:
            labels.append(name)
    # One-byte dimensions and a signed 16-bit record offset including the header.
    if (
        not labels
        or len(labels) > 255
        or len(labels) * max(map(len, labels)) > 32750
        or len({s.casefold() for s in labels}) != len(labels)
        or any(
            not s
            or not s.isascii()
            or not s.isprintable()
            or s.strip() != s
            or len(s) > 255
            for s in labels
        )
    ):
        raise ValueError("Invalid or colliding C3D marker labels")
    return _Layout(traj, labels, triads, rate, up[-1])


class C3DSinkAdapter(MocapSinkAdapter):
    """Write positions and optional right-handed segment triads through CC-16."""

    format_name: ClassVar[str] = "c3d"
    file_extensions: ClassVar[tuple[str, ...]] = (".c3d",)
    preserves_pose = True

    def plan(
        self, payload: Any, source_path: Path | None, allow_lossy: bool
    ) -> tuple[_Layout, ConversionPlan]:
        """Report pose encoding without overwriting prior reconstruction or loss."""
        channel, plan = super().plan(payload, source_path, allow_lossy)
        layout = _layout(channel)
        if layout.triads and plan.fidelity == "exact":
            plan = replace(plan, fidelity="encoded")
        return layout, plan

    def _serialize(
        self, traj: _Layout, dst: Path, dropped: list[str]
    ) -> SinkWriteResult:
        """Place measured axes in adjacent columns and keep gaps as missing points."""
        from src.motion_capture.canonical_c3d_exporter import export_markers_to_c3d

        stream = traj.trajectory
        index = {name: i for i, name in enumerate(traj.labels)}
        points = np.full((stream.num_frames, len(index), 3), np.nan)
        for i, frame in enumerate(stream.frames):
            rotations = stream.rotations[i] if stream.rotations else {}
            for name, marker in frame.markers.items():
                if marker.occluded:
                    continue
                j = index[name]
                points[i, j] = marker.x, marker.y, marker.z
                if name in rotations:
                    axes = _triad_axes(rotations[name])
                    points[i, j + 1 : j + 3] = points[i, j] + _LENGTH_M * axes
        if np.isinf(points).any():
            raise ValueError("C3D coordinates must be finite or missing")
        with np.errstate(over="ignore", invalid="ignore"):
            narrowed = points.astype(np.float32)
        finite = np.isfinite(points)
        if not np.isfinite(narrowed[finite]).all():
            raise ValueError(
                "C3D stores float32 coordinates; a value overflows float32"
            )
        for origin in traj.triads[::3]:
            j = index[origin]
            written = np.isfinite(narrowed[:, j]).all(axis=1)
            for k in (j + 1, j + 2):
                gap = np.linalg.norm(
                    (narrowed[:, k] - narrowed[:, j])[written].astype(np.float64),
                    axis=1,
                )
                if (np.abs(gap - _LENGTH_M) > _AXIS_TOLERANCE_M).any():
                    raise ValueError(
                        "C3D stores float32 coordinates; the triad axis at "
                        f"{origin!r} is not representable"
                    )
        dst.parent.mkdir(parents=True, exist_ok=True)
        export_markers_to_c3d(
            points,
            traj.labels,
            traj.rate,
            dst,
            up_axis=traj.up_axis,
            triad_parameters={
                "SCHEMA": ["ud-triad-v1"],
                "LABELS": traj.triads,
                "LENGTH": [_LENGTH_M],
                "UNITS": ["m"],
                "HANDEDNESS": ["right"],
                "AXES": ["local X,Y columns / Z up"],
                "FIDELITY": ["encoded"],
            }
            if traj.triads
            else None,
        )
        return SinkWriteResult(
            dst, self.format_name, stream.num_frames, bool(dropped), tuple(dropped)
        )
