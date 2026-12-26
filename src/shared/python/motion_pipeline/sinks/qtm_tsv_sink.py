"""Qualisys QTM ASCII ``.tsv`` marker-trajectory sink adapter (#17412)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, ClassVar

from src.shared.python.motion_pipeline.contracts import MarkerTrajectory

from .base import LossyConversionError, MocapSinkAdapter, SinkWriteResult
from .trc_sink import _infer_fps


def _has_populated_residual(traj: MarkerTrajectory) -> bool:
    """Return True if any marker across *traj* carries a non-None residual."""
    for frame in traj.frames:
        markers = frame.markers
        for marker in markers.values():
            if marker.residual is not None:
                return True
    return False


def _extract_marker_trajectory(payload: Any) -> tuple[MarkerTrajectory, list[str]]:
    """Extract a ``MarkerTrajectory`` and record fields dropped by QTM TSV."""
    dropped: list[str] = []
    if isinstance(payload, MarkerTrajectory):
        traj = payload
    elif callable(getattr(payload, "to_marker_trajectory", None)):
        projected = payload.to_marker_trajectory()
        if not isinstance(projected, MarkerTrajectory):
            raise TypeError(
                "to_marker_trajectory() must return MarkerTrajectory, "
                f"got {type(projected).__name__}"
            )
        traj = projected
        dropped.append("projected_to_markers")
    else:
        raise TypeError(
            "QTMTSVSinkAdapter requires MarkerTrajectory or a payload with "
            f"to_marker_trajectory(), got {type(payload).__name__}"
        )

    if traj.calibration is not None:
        dropped.append("calibration")
    if _has_populated_residual(traj):
        dropped.append("residual")
    return traj, dropped


def _marker_names(traj: MarkerTrajectory) -> list[str]:
    """Collect ordered, non-empty, whitespace/tab-free marker names."""
    if not traj.frames:
        raise ValueError("Cannot write an empty MarkerTrajectory to QTM TSV")
    names: list[str] = []
    seen: set[str] = set()
    for frame in traj.frames:
        for name in frame.markers:
            if name not in seen:
                if not name or any(ch.isspace() for ch in name):
                    raise ValueError(
                        f"QTM TSV marker name {name!r} must be non-empty with no whitespace"
                    )
                seen.add(name)
                names.append(name)
    if not names:
        raise ValueError("MarkerTrajectory contains no markers to write to QTM TSV")
    return names


def _format_qtm_tsv(traj: MarkerTrajectory, names: list[str], fps: float) -> str:
    """Format a QTM ASCII ``.tsv`` table in exact SI meters (``UNITS\\tm``)."""
    lines = [
        f"NO_OF_FRAMES\t{len(traj.frames)}",
        "NO_OF_CAMERAS\t0",
        f"NO_OF_MARKERS\t{len(names)}",
        f"FREQUENCY\t{repr(float(fps))}",
        "NO_OF_ANALOG\t0",
        "ANALOG_FREQUENCY\t0",
        f"DESCRIPTION\t{traj.id}",
        "UNITS\tm",
        "DATA_INCLUDED\t3D",
        "\t".join(["MARKER_NAMES", *names]),
    ]
    col_header = ["Frame", "Time"]
    for name in names:
        col_header.extend([f"{name} X", f"{name} Y", f"{name} Z"])
    lines.append("\t".join(col_header))

    for idx, frame in enumerate(traj.frames, start=1):
        if not math.isfinite(frame.timestamp):
            raise ValueError(f"Frame {idx} has non-finite timestamp {frame.timestamp}")
        row = [
            str(frame.frame_index if frame.frame_index is not None else idx),
            repr(float(frame.timestamp)),
        ]
        for name in names:
            marker = frame.markers.get(name)
            if marker is None or marker.occluded:
                row.extend(["NaN", "NaN", "NaN"])
                continue
            for coord in (marker.x, marker.y, marker.z):
                if not math.isfinite(coord):
                    raise ValueError(
                        f"Frame {idx} marker {name!r} has non-finite coordinate {coord}"
                    )
            row.extend(
                [repr(float(marker.x)), repr(float(marker.y)), repr(float(marker.z))]
            )
        lines.append("\t".join(row))
    return "\n".join(lines) + "\n"


class QTMTSVSinkAdapter(MocapSinkAdapter):
    """Write a ``MarkerTrajectory`` as a Qualisys QTM ASCII ``.tsv`` file (meters)."""

    format_name: ClassVar[str] = "qtm_tsv"
    file_extensions: ClassVar[tuple[str, ...]] = (".tsv",)

    def write(
        self,
        payload: Any,
        dst: Path,
        *,
        allow_lossy: bool = False,
    ) -> SinkWriteResult:
        """Write *payload* as QTM ASCII TSV, failing closed on lossy drops."""
        traj, dropped = _extract_marker_trajectory(payload)
        if dropped and not allow_lossy:
            raise LossyConversionError(
                f"Writing to QTM TSV drops fields {tuple(dropped)}; "
                "pass allow_lossy=True to opt in"
            )
        names = _marker_names(traj)
        fps = _infer_fps(traj)
        content = _format_qtm_tsv(traj, names, fps)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
        return SinkWriteResult(
            path=dst,
            format_name=self.format_name,
            frame_count=len(traj.frames),
            lossy=bool(dropped),
            dropped_fields=tuple(dropped),
        )
