"""Sectioned AMM RW3 segment poses and calibration (#17842)."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from pathlib import Path
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, StrictFloat

from src.shared.python.motion_pipeline.contracts import (
    Calibration,
    Marker,
    MarkerFrame,
    MarkerTrajectory,
    Matrix,
    NeutralFrame,
    RotationMatrix,
    SensorFrame,
)
from src.shared.python.motion_pipeline.sources._unit_contracts import (
    normalize_spatial_units,
)
from src.shared.python.motion_pipeline.sources.base import (
    AdapterContractError,
    MocapSourceAdapter,
    SourceMetadata,
)
from src.shared.python.motion_pipeline.sources.registry import register_adapter

logger = logging.getLogger(__name__)
_CHANNELS = ("X", "Y", "Z", "Xx", "Xy", "Xz", "Yx", "Yy", "Yz")
_UNIT_ALIASES = {"cms": "cm"}
_RATE_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")


Array = NDArray[np.float64]


class UnverifiedRW3SchemaError(AdapterContractError):
    """Unknown or invalid RW3 input, including unsupported binary formats."""


class RW3Trajectory(MarkerTrajectory):
    """Segment origins in metres, with local axes as columns per sampled pose."""

    rate_hz: StrictFloat
    declared_samples: int
    rotations: list[dict[str, RotationMatrix]] = Field(...)
    neutral_frame: NeutralFrame | None
    sensor_frames: dict[str, SensorFrame | None] = Field(...)


def _proper(matrix: Array, tolerance: float) -> Array:
    """Reject invalid axes before removing bounded decimal quantisation by polar SVD."""
    if not np.isfinite(matrix).all() or np.max(abs(matrix)) > 1 + tolerance:
        raise ValueError("Invalid direction cosines")
    gram = matrix.swapaxes(-1, -2) @ matrix
    if not np.allclose(gram, np.eye(3), atol=tolerance, rtol=0) or not np.allclose(
        np.linalg.det(matrix), 1, atol=tolerance, rtol=0
    ):
        raise ValueError("Expected a proper rotation")
    u, _, vh = np.linalg.svd(matrix)
    return u @ vh


def _numbers(line: str, count: int) -> Array:
    cells = line.split("\t")
    if len(cells) != count or "_" in line:
        raise ValueError("Invalid RW3 row")
    values = np.asarray(cells, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite RW3 row")
    return values


def _mount(line: str, scale: float) -> SensorFrame | None:
    row = _numbers(line, 12)
    if not row.any():  # Explicit absent-calibration sentinel, never identity.
        return None
    rotation = _proper(row[:9].reshape(3, 3), 0.003)
    px, py, pz = (float(v) for v in row[9:] * scale)
    return SensorFrame(rotation=rotation.tolist(), position_m=(px, py, pz))


def _neutral(lines: list[str] | None, scale: float) -> Matrix | None:
    if lines is None:
        return None
    (line,) = lines
    matrix = _numbers(line, 16).reshape(4, 4)
    if not np.array_equal(matrix[3], [0, 0, 0, 1]):
        raise ValueError("Invalid homogeneous frame")
    matrix[:3, :3] = _proper(matrix[:3, :3], 0.003)
    matrix[:3, 3] *= scale
    return matrix.tolist()


def _sections(raw: bytes) -> dict[str, list[str]]:
    if not raw or b"\x00" in raw:
        raise ValueError("Binary or empty RW3 payload")
    result: dict[str, list[str]] = {}
    section = ""
    for line in raw.decode("utf-8-sig").split("\n"):
        line = line.removesuffix("\r")
        key = line.strip().lower()
        if key.startswith("[") and key.endswith("]") and "\t" not in line:
            if key in result:
                raise ValueError("Duplicate section")
            section = key
            result[key] = []
        elif section and line.strip(" "):
            result[section].append(line)
    return result


def _scalar(sections: dict[str, list[str]], key: str) -> str:
    (value,) = sections[key]
    return value.strip()


def _uint(value: str) -> int:
    if not (value.isascii() and value.isdigit() and len(value) <= 10):
        raise ValueError("Invalid RW3 count")
    return int(value)


def _parse_table(
    raw: bytes,
) -> tuple[SourceMetadata, int, float, dict[str, list[str]], str, list[str], Array]:
    sections = _sections(raw)
    samples, items, subitems = (
        _uint(_scalar(sections, k)) for k in ("[samples]", "[items]", "[subitems]")
    )
    events = (
        _uint(_scalar(sections, "[event channels]"))
        if "[event channels]" in sections
        else 0
    )
    rate = _scalar(sections, "[sample rate]")
    fps = float(rate) if _RATE_RE.fullmatch(rate) else 0.0
    unit_key = _scalar(sections, "[units]").lower()
    if not unit_key:
        raise ValueError("Missing RW3 units")
    unit = normalize_spatial_units(
        _UNIT_ALIASES.get(unit_key, unit_key),
        format_name="rw3",
        path=Path("capture.rw3"),
    )
    header, *rows = sections["[data]"]
    labels = header.removesuffix("\t").split("\t")
    names = [label.partition("|")[0] for label in labels[::9]]
    delta = len(rows) - samples
    if (
        not (samples and items and rows)
        or subitems != 9
        or events != 0
        or not (math.isfinite(fps) and fps > 0)
        or len(labels) != items * 9
        or not all(names)
        or len(set(names)) != len(names)
        or labels != [f"{n}|{c}" for n in names for c in _CHANNELS]
        or delta not in (0, 1)
    ):
        raise ValueError("Invalid RW3 dimensions or metadata")
    data = np.asarray([_numbers(row, len(labels)) for row in rows]).reshape(
        len(rows), len(names), 9
    )
    md = SourceMetadata(
        format_name="rw3",
        fps=fps,
        unit_system=unit.metadata_unit_system,
        frame_count=len(rows),
        notes=f"sample_count_delta={delta}",
    )
    return md, samples, unit.scale_to_meters, sections, header, names, data


def digitized_points(path: Path) -> tuple[dict[str, list[str]], float]:
    """Each sensor's ``[Digitize Points]`` fields and the metres per file unit.

    The map is empty when the file has no such section. ``ValueError`` if the
    file is not a readable RW3 table.
    """
    _, _, scale, sections, _, names, _ = _parse_table(path.read_bytes())
    rows = sections.get("[digitize points]", [])
    return {n: row.split() for n, row in zip(names, rows, strict=False)}, scale


def _decode(raw: bytes, calibration: Calibration | None) -> RW3Trajectory:
    md, samples, scale, sections, header, names, data = _parse_table(raw)
    sensors = sections.get("[sensor frames]")
    mounts = (
        {}
        if sensors is None
        else {
            name: _mount(line, scale) for name, line in zip(names, sensors, strict=True)
        }
    )
    x, y = data[..., 3:6], data[..., 6:9]
    with np.errstate(over="raise", invalid="raise"):
        rotations = _proper(np.stack([x, y, np.cross(x, y)], axis=-1), 0.0004)
    data[..., :3] *= scale
    frames = [
        MarkerFrame(
            timestamp=i / md.fps,
            frame_index=i,
            markers={
                name: Marker(name=name, x=a, y=b, z=c)
                for name, (a, b, c) in zip(names, positions, strict=True)
            },
        )
        for i, positions in enumerate(data[..., :3].tolist())
    ]
    identity = hashlib.sha256(header.encode().rstrip(b"\t"))
    identity.update(data[..., :3].tobytes())
    identity.update(np.round(rotations, 10).tobytes())
    return RW3Trajectory(
        id="rw3-" + identity.hexdigest()[:16],
        calibration=calibration,
        frames=frames,
        rate_hz=md.fps,
        declared_samples=samples,
        rotations=[dict(zip(names, row.tolist(), strict=True)) for row in rotations],
        sensor_frames=mounts,
        neutral_frame=_neutral(sections.get("[neutral frame]"), scale),
    )


def _line(values: Array) -> str:
    return "\t".join(map(str, values.ravel().tolist()))


def _same(a: Matrix | None, b: Matrix | None) -> bool:
    if a is None or b is None:
        return a is b
    return np.shape(a) == np.shape(b) and bool(np.allclose(a, b, atol=1e-12, rtol=0))


def _encode(stream: RW3Trajectory) -> bytes:
    names = stream.marker_names
    lines = [
        "[Units]",
        "m",
        "[Sample Rate]",
        str(stream.rate_hz),
        "[Samples]",
        str(stream.declared_samples),
        "[Items]",
        str(len(names)),
        "[Subitems]",
        "9",
    ]
    if stream.neutral_frame is not None:
        lines.extend(["[Neutral Frame]", _line(np.asarray(stream.neutral_frame))])
    if stream.sensor_frames:
        lines.append("[Sensor Frames]")
        for name in names:
            mount = stream.sensor_frames[name]
            row = (
                np.zeros(12, dtype=int)
                if mount is None
                else np.append(mount.rotation, mount.position_m)
            )
            lines.append(_line(row))
    lines.extend(["[Data]", "\t".join(f"{n}|{c}" for n in names for c in _CHANNELS)])
    for frame, rotations in zip(stream.frames, stream.rotations, strict=True):
        parts = []
        for name in names:
            m = frame.markers[name]
            axes = np.asarray(rotations[name]).T[:2]
            parts.append(_line(np.append([m.x, m.y, m.z], axes)))
        lines.append("\t".join(parts))
    return ("\n".join(lines) + "\n").encode()


def _digitize(raw: bytes) -> dict[str, Array]:
    md, _, scale, sections, _, names, _ = _parse_table(raw)
    result = {}
    for name, line in zip(names, sections["[digitize points]"], strict=True):
        cells = line.removesuffix("\t").split("\t")
        values = _numbers("\t".join(cells), len(cells))
        # (digitized position, sensor-local offset) per landmark.
        result[name] = values.reshape(-1, 2, 3)[:, 1] * scale
    return result


def load_digitize_points(path: Path) -> dict[str, Array]:
    """Sensor-local landmark offsets in metres, ``(points, 3)`` per segment.

    Each digitize row holds (digitized position, sensor-local offset) triplet
    pairs in the file's point order. Names and anatomical sides are not stored.
    Raises ``UnverifiedRW3SchemaError`` if the block is absent or malformed.
    """
    try:
        return _digitize(path.read_bytes())
    except (ValueError, KeyError, AdapterContractError):
        raise UnverifiedRW3SchemaError("RW3 digitize points are unverified") from None


@register_adapter
class RW3Adapter(MocapSourceAdapter):
    """Read validated nine-channel segments without inferring anatomical axes."""

    format_name: ClassVar[str] = "rw3"
    file_extensions: ClassVar[tuple[str, ...]] = (".rw3",)

    @classmethod
    def supports(cls, path: Path) -> bool:
        """Recognise RW3 capture paths case-insensitively."""
        return Path(path).suffix.lower() in cls.file_extensions

    def metadata(self, path: Path) -> SourceMetadata:
        """Return source units and observed counts after structural validation."""
        try:
            return _parse_table(path.read_bytes())[0]
        except (ValueError, KeyError, AdapterContractError):
            raise UnverifiedRW3SchemaError("RW3 schema is unverified") from None

    def load(self, path: Path, calibration: Calibration | None = None) -> RW3Trajectory:
        """Return all measured poses or reject the entire input without leaking labels."""
        try:
            result = _decode(path.read_bytes(), calibration)
        except (
            ValueError,
            KeyError,
            AdapterContractError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ):
            raise UnverifiedRW3SchemaError("RW3 schema is unverified") from None
        if result.num_frames != result.declared_samples:
            logger.warning("RW3 has one extra sample; retaining all observed rows")
        return result

    def export(self, stream: RW3Trajectory, path: Path) -> None:
        """Write SI pose data only after validating its in-memory round trip."""
        checked = RW3Trajectory.model_validate(stream.model_dump(), strict=True)
        try:
            raw = _encode(checked)
            other = _decode(raw, checked.calibration)
        except (KeyError, IndexError) as exc:
            raise ValueError("Missing RW3 segment or axis") from exc
        if (
            other.frames != checked.frames
            or other.sensor_frames.keys() != checked.sensor_frames.keys()
            or other.rate_hz != checked.rate_hz
            or not _same(checked.neutral_frame, other.neutral_frame)
        ):
            raise ValueError("RW3 frame round trip failed")
        for name, mount in checked.sensor_frames.items():
            copy = other.sensor_frames[name]
            if mount is None or copy is None:
                if mount is not copy:
                    raise ValueError("RW3 missing calibration changed")
            elif mount.position_m != copy.position_m or not _same(
                mount.rotation, copy.rotation
            ):
                raise ValueError("RW3 sensor round trip failed")
        for src, dst in zip(checked.rotations, other.rotations, strict=True):
            if src.keys() != dst.keys() or any(not _same(src[k], dst[k]) for k in src):
                raise ValueError("RW3 rotation round trip failed")
        path.write_bytes(raw)
