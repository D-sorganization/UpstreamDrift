"""Xsens MVNX XML (``.mvnx``) motion-capture source adapter (#17412).

Parses Xsens MVNX exports (namespaced or unnamespaced) with ``defusedxml`` so
DTD/entity-expansion payloads are rejected, and enforces strict
Design-by-Contract checks on ``frameRate``, segment labels, position counts,
finite coordinates, monotonic timestamps, and unit quaternion norms.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import defusedxml.ElementTree as ET
from defusedxml.common import DefusedXmlException

from src.shared.python.motion_pipeline.contracts import (
    Calibration,
    Marker,
    MarkerFrame,
    MarkerTrajectory,
    RotationMatrix,
)
from src.shared.python.motion_pipeline.sources._unit_contracts import resolve_fps
from src.shared.python.motion_pipeline.sources.base import (
    AdapterContractError,
    MocapSourceAdapter,
    SourceMetadata,
)
from src.shared.python.motion_pipeline.sources.registry import register_adapter

PoseSamples = list[dict[str, RotationMatrix]]

logger = logging.getLogger(__name__)

_QUAT_NORM_TOL = 1e-4


@dataclass(frozen=True)
class _ParsedMVNX:
    """Validated structural summary and frames extracted from an MVNX document."""

    version: str | None
    fps: float
    segment_labels: tuple[str, ...]
    frames: tuple[MarkerFrame, ...]
    rotations: PoseSamples | None


def _local_name(tag: str) -> str:
    """Strip an optional XML namespace prefix from *tag*."""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _find_child(elem: Any, local: str) -> Any | None:
    """Return the first direct child of *elem* matching *local* tag name."""
    for child in elem:
        if _local_name(child.tag) == local:
            return child
    return None


def _parse_float_vector(text: str | None, label: str, path: Path) -> list[float]:
    """Parse whitespace-separated finite floats from XML element text."""
    if text is None or not text.strip():
        raise AdapterContractError(f"MVNX {label} element is empty in {path}.")
    values: list[float] = []
    for token in text.split():
        try:
            value = float(token)
        except ValueError as exc:
            raise AdapterContractError(
                f"Malformed MVNX {label} float {token!r} in {path}."
            ) from exc
        if not math.isfinite(value):
            raise AdapterContractError(
                f"Non-finite MVNX {label} value {token!r} in {path}."
            )
        values.append(value)
    return values


def _parse_ms_attr(raw: str, attr_name: str, frame_num: int, path: Path) -> float:
    """Parse a non-negative finite millisecond attribute into seconds."""
    try:
        value_ms = float(raw)
    except ValueError as exc:
        raise AdapterContractError(
            f"Malformed MVNX frame {attr_name}={raw!r} at frame {frame_num} in {path}."
        ) from exc
    if not math.isfinite(value_ms) or value_ms < 0.0:
        raise AdapterContractError(
            f"Invalid MVNX frame {attr_name}={raw!r} at frame {frame_num} in {path}."
        )
    return value_ms / 1000.0


def _parse_timestamp_s(
    frame_el: Any, frame_num: int, fps: float, path: Path
) -> tuple[str, float]:
    """Return the clock that timed the frame and its timestamp in seconds.

    ``time`` counts milliseconds from the start. ``ms`` is the Unix time in
    milliseconds, so it is only the fallback; both are validated. A frame with
    neither is timed by its frame count. The clocks have different origins, so
    the caller must hold one clock for the whole recording.
    """
    seconds = {
        attr_name: _parse_ms_attr(raw, attr_name, frame_num, path)
        for attr_name in ("time", "ms")
        if (raw := frame_el.attrib.get(attr_name)) is not None and raw.strip()
    }
    if not seconds:
        return "frame count", frame_num / fps
    return next(iter(seconds.items()))


def _parse_orientations(
    orient_el: Any, labels: tuple[str, ...], frame_num: int, path: Path
) -> dict[str, RotationMatrix]:
    """Verify orientation quaternion length and unit norm."""
    quats = _parse_float_vector(orient_el.text, "orientation", path)
    n_segments = len(labels)
    expected = n_segments * 4
    if len(quats) != expected:
        raise AdapterContractError(
            f"MVNX orientation count {len(quats)} != {expected} "
            f"at frame {frame_num} in {path}."
        )
    from scipy.spatial.transform import Rotation

    poses = {}
    for seg_i in range(n_segments):
        base = seg_i * 4
        qw, qx, qy, qz = quats[base : base + 4]
        norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if abs(norm - 1.0) > _QUAT_NORM_TOL:
            raise AdapterContractError(
                f"MVNX non-unit quaternion norm={norm:.6f} for segment {seg_i} "
                f"at frame {frame_num} in {path}."
            )
        poses[labels[seg_i]] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix().tolist()
    return poses


def _parse_segments(subject: Any, path: Path) -> tuple[str, ...]:
    """Parse and validate unique non-empty ``<segment label=...>`` names."""
    segments_el = _find_child(subject, "segments")
    if segments_el is None:
        raise AdapterContractError(f"MVNX {path} missing required <segments> element.")
    labels: list[str] = []
    for seg_el in segments_el:
        if _local_name(seg_el.tag) != "segment":
            continue
        label = str(seg_el.attrib.get("label", "")).strip()
        if not label:
            raise AdapterContractError(f"MVNX {path} has a <segment> with empty label.")
        labels.append(label)
    if not labels:
        raise AdapterContractError(f"MVNX {path} declares no <segment> elements.")
    if len(set(labels)) != len(labels):
        raise AdapterContractError(f"MVNX {path} contains duplicate segment labels.")
    return tuple(labels)


def _parse_normal_frames(
    frames_el: Any,
    labels: tuple[str, ...],
    fps: float,
    path: Path,
) -> tuple[tuple[MarkerFrame, ...], PoseSamples | None]:
    """Parse all ``type='normal'`` frames into validated :class:`MarkerFrame` items."""
    n_segments = len(labels)
    expected_pos = n_segments * 3
    parsed_frames: list[MarkerFrame] = []
    prev_ts: float | None = None
    recording_clock: str | None = None
    rotations: PoseSamples = []

    for frame_el in frames_el:
        if _local_name(frame_el.tag) != "frame":
            continue
        if str(frame_el.attrib.get("type", "normal")).strip().lower() != "normal":
            continue

        raw_idx = str(frame_el.attrib.get("index", len(parsed_frames)))
        try:
            frame_idx = int(raw_idx)
        except ValueError as exc:
            raise AdapterContractError(
                f"Malformed MVNX frame index={raw_idx!r} in {path}."
            ) from exc

        clock, timestamp = _parse_timestamp_s(frame_el, len(parsed_frames), fps, path)
        if recording_clock is None:
            recording_clock = clock
        elif clock != recording_clock:
            raise AdapterContractError(
                f"MVNX clock changed from {recording_clock!r} to {clock!r} "
                f"at frame {frame_idx} in {path}."
            )
        if prev_ts is not None and timestamp < prev_ts:
            raise AdapterContractError(
                f"Non-monotonic MVNX timestamp {timestamp} < {prev_ts} in {path}."
            )
        prev_ts = timestamp

        pos_el = _find_child(frame_el, "position")
        if pos_el is None:
            raise AdapterContractError(
                f"MVNX normal frame {frame_idx} missing <position> in {path}."
            )
        positions = _parse_float_vector(pos_el.text, "position", path)
        if len(positions) != expected_pos:
            raise AdapterContractError(
                f"MVNX position count {len(positions)} != {expected_pos} "
                f"at frame {frame_idx} in {path}."
            )

        orient_el = _find_child(frame_el, "orientation")
        rotations.append(
            {}
            if orient_el is None
            else _parse_orientations(orient_el, labels, frame_idx, path)
        )

        markers = {
            name: Marker(
                name=name,
                x=positions[i * 3],
                y=positions[i * 3 + 1],
                z=positions[i * 3 + 2],
                residual=None,
                occluded=False,
            )
            for i, name in enumerate(labels)
        }
        parsed_frames.append(
            MarkerFrame(timestamp=timestamp, markers=markers, frame_index=frame_idx)
        )

    if not parsed_frames:
        raise AdapterContractError(f"MVNX {path} contains no type='normal' frames.")
    return tuple(parsed_frames), rotations if any(rotations) else None


def _parse_mvnx_xml(path: Path) -> _ParsedMVNX:
    """Parse and strictly validate an Xsens ``.mvnx`` document."""
    try:
        raw = path.read_text(encoding="utf-8")
        root = ET.fromstring(raw)
    except (OSError, UnicodeDecodeError, DefusedXmlException, ET.ParseError) as exc:
        raise AdapterContractError(f"Failed to parse MVNX XML {path}: {exc}") from exc

    if _local_name(root.tag) != "mvnx":
        raise AdapterContractError(
            f"Expected <mvnx> root element in {path}; got <{_local_name(root.tag)}>."
        )
    subject = _find_child(root, "subject")
    if subject is None:
        raise AdapterContractError(f"MVNX {path} missing required <subject> element.")

    fps = resolve_fps(
        subject.attrib.get("frameRate", ""),
        format_name="MVNX",
        path=path,
        logger=logger,
        allow_default=False,
    )
    labels = _parse_segments(subject, path)
    frames_el = _find_child(subject, "frames")
    if frames_el is None:
        raise AdapterContractError(f"MVNX {path} missing required <frames> element.")
    frames, rotations = _parse_normal_frames(frames_el, labels, fps, path)
    return _ParsedMVNX(
        version=root.attrib.get("version"),
        fps=fps,
        segment_labels=labels,
        frames=frames,
        rotations=rotations,
    )


@register_adapter
class MVNXAdapter(MocapSourceAdapter):
    """Source adapter for Xsens MVNX XML (``.mvnx``) motion-capture exports."""

    format_name: ClassVar[str] = "mvnx"
    file_extensions: ClassVar[tuple[str, ...]] = (".mvnx",)

    @classmethod
    def supports(cls, path: Path) -> bool:
        """Return True iff *path* is an existing Xsens MVNX XML document."""
        candidate = Path(path)
        if (
            candidate.suffix.lower() not in cls.file_extensions
            or not candidate.is_file()
        ):
            return False
        try:
            root = ET.fromstring(candidate.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, DefusedXmlException, ET.ParseError):
            return False
        return _local_name(root.tag) == "mvnx"

    def metadata(self, path: Path) -> SourceMetadata:
        """Extract metadata from an Xsens ``.mvnx`` file."""
        parsed = _parse_mvnx_xml(Path(path))
        return SourceMetadata(
            format_name=self.format_name,
            fps=parsed.fps,
            frame_count=len(parsed.frames),
            unit_system="meters",
            notes=f"mvnx v{parsed.version}" if parsed.version else None,
        )

    def load(
        self,
        path: Path,
        calibration: Calibration | None = None,
    ) -> MarkerTrajectory:
        """Load an Xsens ``.mvnx`` file into a SI-meter :class:`MarkerTrajectory`."""
        p = Path(path)
        parsed = _parse_mvnx_xml(p)
        meta: dict[str, Any] = {
            "source_file": str(p),
            "source_format": self.format_name,
            "units": "m",
            "frequency_hz": parsed.fps,
            "mvnx_version": parsed.version,
            "has_orientations": parsed.rotations is not None,
        }
        return MarkerTrajectory(
            id=f"mvnx-{p.stem}",
            frames=list(parsed.frames),
            rotations=parsed.rotations,
            calibration=calibration,
            metadata=meta,
        )
