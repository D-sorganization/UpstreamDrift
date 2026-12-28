"""CSV and JSON mocap sink adapters (#17412).

``CSVSinkAdapter`` writes ``MarkerTrajectory`` payloads in the exact
``frame,timestamp,x_<name>,y_<name>,z_<name>`` layout consumed by
:class:`src.shared.python.motion_pipeline.sources.csv_adapter.CSVAdapter`.
``JSONSinkAdapter`` writes lossless JSON via Pydantic v2 serialization with
``allow_nan=False`` so non-finite floats fail closed.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from src.shared.python.motion_pipeline.contracts import MarkerTrajectory

from .base import LossyConversionError, MocapSinkAdapter, SinkWriteResult


def _build_write_result(
    dst: Path,
    format_name: str,
    frame_count: int,
    dropped: list[str],
) -> SinkWriteResult:
    """Construct an immutable :class:`SinkWriteResult` from dropped-field tracking."""
    return SinkWriteResult(
        path=dst,
        format_name=format_name,
        frame_count=frame_count,
        lossy=bool(dropped),
        dropped_fields=tuple(dropped),
    )


def _resolve_marker_trajectory(
    payload: Any,
    *,
    format_label: str,
    allow_lossy: bool,
) -> tuple[MarkerTrajectory, list[str]]:
    """Return ``(trajectory, dropped_fields)`` or fail closed on lossy projection."""
    if isinstance(payload, MarkerTrajectory):
        return payload, []
    projector = getattr(payload, "to_marker_trajectory", None)
    if callable(projector):
        if not allow_lossy:
            raise LossyConversionError(
                f"Projecting payload to {format_label} drops orientation/non-marker channels; "
                "pass allow_lossy=True to opt in"
            )
        projected = projector()
        if not isinstance(projected, MarkerTrajectory):
            raise TypeError(
                f"to_marker_trajectory() must return MarkerTrajectory, "
                f"got {type(projected).__name__}"
            )
        return projected, ["projected_to_markers"]
    raise LossyConversionError(
        f"{format_label} sink cannot losslessly serialize {type(payload).__name__}"
    )


def _check_finite_marker_trajectory(traj: MarkerTrajectory) -> None:
    """Validate that every timestamp and non-occluded marker coordinate is finite."""
    if not traj.frames:
        raise ValueError("MarkerTrajectory must contain at least one frame")
    for idx, frame in enumerate(traj.frames, start=1):
        frame_no = frame.frame_index if frame.frame_index is not None else idx
        if not math.isfinite(frame.timestamp):
            raise ValueError(f"Non-finite timestamp at frame {frame_no}")
        for name, marker in frame.markers.items():
            if marker.occluded:
                continue
            if not (
                math.isfinite(marker.x)
                and math.isfinite(marker.y)
                and math.isfinite(marker.z)
            ):
                raise ValueError(
                    f"Non-finite coordinate for marker {name!r} at frame {frame_no}"
                )


def _csv_unsupported_fields(traj: MarkerTrajectory) -> list[str]:
    """Return the fields present in *traj* that a CSV table has no column for."""
    markers = (marker for frame in traj.frames for marker in frame.markers.values())
    present = {
        "calibration": traj.calibration is not None,
        "subject_id": traj.subject_id is not None,
        "residual": any(marker.residual is not None for marker in markers),
    }
    return [name for name, is_present in present.items() if is_present]


def _csv_marker_names(traj: MarkerTrajectory) -> list[str]:
    """Return sorted marker names, refusing a table ``CSVAdapter`` cannot reopen."""
    names = sorted({name for frame in traj.frames for name in frame.markers})
    for name in names:
        # CSVAdapter splits the raw header line, so quoting cannot protect these.
        if len(name.splitlines()) != 1 or any(char in name for char in ',;"\r\n'):
            raise ValueError(
                f"CSV marker name {name!r} must be one non-empty line "
                "without commas, semicolons or double quotes"
            )
    if all(marker.occluded for f in traj.frames for marker in f.markers.values()):
        raise ValueError("MarkerTrajectory must contain at least one visible marker")
    return names


def _check_finite_values(value: Any, path: str) -> None:
    """Recursively reject non-finite floats before JSON mode converts them to null."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _check_finite_values(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple, set)):
        for idx, item in enumerate(value):
            _check_finite_values(item, f"{path}[{idx}]")


class CSVSinkAdapter(MocapSinkAdapter):
    """Write a :class:`MarkerTrajectory` as a generic mocap CSV (units: meters)."""

    format_name: ClassVar[str] = "csv"
    file_extensions: ClassVar[tuple[str, ...]] = (".csv",)

    def write(
        self,
        payload: Any,
        dst: Path,
        *,
        allow_lossy: bool = False,
    ) -> SinkWriteResult:
        """Write *payload* as ``frame,timestamp,x_*,y_*,z_*`` CSV, failing closed."""
        traj, dropped = _resolve_marker_trajectory(
            payload, format_label="CSV", allow_lossy=allow_lossy
        )
        dropped.extend(_csv_unsupported_fields(traj))
        if dropped and not allow_lossy:
            raise LossyConversionError(
                f"CSV cannot store {', '.join(dropped)}; pass allow_lossy=True"
            )

        _check_finite_marker_trajectory(traj)
        marker_names = _csv_marker_names(traj)

        header = ["frame", "timestamp"]
        for name in marker_names:
            header.extend((f"x_{name}", f"y_{name}", f"z_{name}"))

        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for idx, frame in enumerate(traj.frames, start=1):
                frame_no = frame.frame_index if frame.frame_index is not None else idx
                row: list[str | int] = [frame_no, repr(float(frame.timestamp))]
                for name in marker_names:
                    marker = frame.markers.get(name)
                    if marker is None or marker.occluded:
                        row.extend(("", "", ""))
                    else:
                        row.extend(
                            (
                                repr(float(marker.x)),
                                repr(float(marker.y)),
                                repr(float(marker.z)),
                            )
                        )
                writer.writerow(row)

        return _build_write_result(dst, self.format_name, len(traj.frames), dropped)


class JSONSinkAdapter(MocapSinkAdapter):
    """Write a :class:`MarkerTrajectory` losslessly as canonical UTF-8 JSON."""

    format_name: ClassVar[str] = "json"
    file_extensions: ClassVar[tuple[str, ...]] = (".json",)

    def write(
        self,
        payload: Any,
        dst: Path,
        *,
        allow_lossy: bool = False,
    ) -> SinkWriteResult:
        """Write *payload* as strict JSON (``allow_nan=False``), failing closed."""
        traj, dropped = _resolve_marker_trajectory(
            payload, format_label="JSON", allow_lossy=allow_lossy
        )
        _check_finite_marker_trajectory(traj)
        _check_finite_values(traj.model_dump(mode="python"), "trajectory")
        serialized = json.dumps(
            traj.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(serialized + "\n", encoding="utf-8")
        return _build_write_result(dst, self.format_name, len(traj.frames), dropped)


__all__ = ["CSVSinkAdapter", "JSONSinkAdapter"]
