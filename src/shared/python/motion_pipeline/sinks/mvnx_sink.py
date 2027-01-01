"""Xsens MVNX XML (``.mvnx``) marker-trajectory sink adapter (#17412)."""

from __future__ import annotations

import math
from html import escape as _xml_escape
from pathlib import Path
from typing import Any, ClassVar

from src.shared.python.motion_pipeline.contracts import MarkerTrajectory

from .base import ConversionPlan, MocapSinkAdapter, SinkWriteResult
from .base import UnsupportedSinkFormatError
from .trc_sink import _infer_fps


def _validate_xml_text(value: str, field_name: str) -> None:
    """Reject characters forbidden by XML 1.0 (including control chars and surrogates)."""
    for ch in value:
        cp = ord(ch)
        is_valid = (
            cp in (0x9, 0xA, 0xD)
            or 0x20 <= cp <= 0xD7FF
            or 0xE000 <= cp <= 0xFFFD
            or 0x10000 <= cp <= 0x10FFFF
        )
        if not is_valid:
            raise ValueError(
                f"{field_name} contains forbidden XML 1.0 character U+{cp:04X}"
            )


def _quote_attr(value: str) -> str:
    """Return a double-quoted XML 1.0 attribute value with special/whitespace chars escaped."""
    escaped = (
        _xml_escape(value, quote=True)
        .replace("\t", "&#9;")
        .replace("\n", "&#10;")
        .replace("\r", "&#13;")
    )
    return f'"{escaped}"'


def _format_ms(seconds: float) -> str:
    """Milliseconds since the start, whole when they are, as Xsens writes them."""
    ms = seconds * 1000.0
    return str(int(ms)) if ms.is_integer() else repr(ms)


def _collect_segment_labels(traj: MarkerTrajectory) -> tuple[str, ...]:
    """Validate frame completeness and return ordered unique segment labels."""
    frames = traj.frames
    if not frames:
        raise ValueError("Cannot write an empty MarkerTrajectory to MVNX")

    first_markers = frames[0].markers
    labels: list[str] = []
    seen: set[str] = set()
    for name in first_markers:
        if not name or not name.strip():
            raise ValueError(
                f"MVNX segment label {name!r} must be non-empty and non-whitespace"
            )
        if name != name.strip():
            raise ValueError(
                f"MVNX segment label {name!r} must not have leading or trailing whitespace"
            )
        _validate_xml_text(name, "MVNX segment label")
        if name in seen:
            raise ValueError(f"Duplicate MVNX segment label {name!r}")
        seen.add(name)
        labels.append(name)

    if not labels:
        raise ValueError("MarkerTrajectory contains no segments to write to MVNX")

    expected = tuple(labels)
    expected_set = set(expected)
    for frame_pos, frame in enumerate(frames):
        markers = frame.markers
        if set(markers) != expected_set:
            raise UnsupportedSinkFormatError(
                f"MVNX frame {frame_pos} segment mismatch: "
                f"expected {expected}, got {tuple(markers)}"
            )
        for name in expected:
            marker = markers[name]
            if marker.occluded:
                raise ValueError(
                    f"MVNX cannot encode occluded segment {name!r} at frame {frame_pos}"
                )
            for axis, val in (("x", marker.x), ("y", marker.y), ("z", marker.z)):
                if not math.isfinite(val):
                    raise ValueError(
                        f"MVNX segment {name!r} coordinate {axis} is non-finite "
                        f"at frame {frame_pos}"
                    )
    return expected


def _validate_timestamps(traj: MarkerTrajectory) -> None:
    """Ensure every frame timestamp is finite, non-negative, and monotonic."""
    prev_ts: float | None = None
    for pos, frame in enumerate(traj.frames):
        ts = float(frame.timestamp)
        if not math.isfinite(ts):
            raise ValueError(f"MVNX frame {pos} has non-finite timestamp {ts!r}")
        if ts < 0.0:
            raise ValueError(f"MVNX frame {pos} has negative timestamp {ts!r}")
        if prev_ts is not None and ts < prev_ts:
            raise ValueError(
                f"MVNX timestamps must be monotonic: frame {pos} has {ts!r} < {prev_ts!r}"
            )
        prev_ts = ts


def _format_mvnx_xml(
    traj: MarkerTrajectory,
    labels: tuple[str, ...],
    fps: float,
) -> str:
    """Serialize *traj* as MVNX v4 XML with exact binary64 meter coordinates."""
    subject_label = traj.subject_id or traj.id or "subject"
    if subject_label != subject_label.strip():
        raise ValueError(
            "MVNX subject label must not have leading or trailing whitespace"
        )
    _validate_xml_text(subject_label, "MVNX subject label")
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<mvnx version="4">',
        (
            f"  <subject label={_quote_attr(subject_label)} "
            f"frameRate={_quote_attr(repr(float(fps)))} "
            f'segmentCount="{len(labels)}">'
        ),
        "    <segments>",
    ]
    for seg_id, label in enumerate(labels, start=1):
        lines.append(f'      <segment id="{seg_id}" label={_quote_attr(label)}/>')
    lines.extend(["    </segments>", "    <frames>"])

    for pos, frame in enumerate(traj.frames):
        ts = float(frame.timestamp)
        markers = frame.markers
        coords: list[str] = []
        for name in labels:
            marker = markers[name]
            coords.extend(
                [repr(float(marker.x)), repr(float(marker.y)), repr(float(marker.z))]
            )
        frame_idx = frame.frame_index if frame.frame_index is not None else pos
        lines.append(
            f'      <frame index="{frame_idx}" type="normal" time="{_format_ms(ts)}">'
            f"<position>{' '.join(coords)}</position></frame>"
        )

    lines.extend(["    </frames>", "  </subject>", "</mvnx>"])
    return "\n".join(lines) + "\n"


class MVNXSinkAdapter(MocapSinkAdapter):
    """Write a ``MarkerTrajectory`` (or 6DOF projection) as Xsens ``.mvnx`` XML."""

    format_name: ClassVar[str] = "mvnx"
    file_extensions: ClassVar[tuple[str, ...]] = (".mvnx",)

    def plan(
        self, payload: Any, source_path: Path | None, allow_lossy: bool
    ) -> tuple[tuple[MarkerTrajectory, tuple[str, ...], float], ConversionPlan]:
        """Check every frame before reporting that this stream can be exported."""
        traj, plan = super().plan(payload, source_path, allow_lossy)
        labels = _collect_segment_labels(traj)
        _validate_timestamps(traj)
        return (traj, labels, _infer_fps(traj)), plan

    def _serialize(
        self,
        layout: tuple[MarkerTrajectory, tuple[str, ...], float],
        dst: Path,
        dropped: list[str],
    ) -> SinkWriteResult:
        traj, labels, fps = layout
        return self._write_text_result(
            dst,
            _format_mvnx_xml(traj, labels, fps),
            frame_count=len(traj.frames),
            dropped_fields=tuple(dropped),
        )
