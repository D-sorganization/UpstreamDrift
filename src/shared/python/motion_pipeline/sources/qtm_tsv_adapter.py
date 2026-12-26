"""Qualisys QTM ASCII ``.tsv`` marker-trajectory source adapter (#17412).

Parses Qualisys Track Manager (QTM) tab-separated 3D exports with explicit
Design-by-Contract validation on header metadata, spatial units, marker names,
timestamps, and finite coordinates. Occluded marker triplets encoded as
``NaN``, ``NULL``, or blank cells are omitted from ``MarkerFrame.markers``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from src.shared.python.motion_pipeline.contracts import (
    Calibration,
    Marker,
    MarkerFrame,
    MarkerTrajectory,
)
from src.shared.python.motion_pipeline.sources._marker_coordinates import (
    has_nan_coordinate,
)
from src.shared.python.motion_pipeline.sources._unit_contracts import (
    SpatialUnitContract,
    normalize_spatial_units,
    resolve_fps,
)
from src.shared.python.motion_pipeline.sources.base import (
    AdapterContractError,
    MocapSourceAdapter,
    SourceMetadata,
)
from src.shared.python.motion_pipeline.sources.registry import register_adapter

logger = logging.getLogger(__name__)

_KNOWN_HEADER_KEYS = frozenset(
    {
        "NO_OF_FRAMES",
        "NO_OF_CAMERAS",
        "NO_OF_MARKERS",
        "FREQUENCY",
        "NO_OF_ANALOG",
        "ANALOG_FREQUENCY",
        "DESCRIPTION",
        "TIME_STAMP",
        "DATA_INCLUDED",
        "EVENT",
        "MARKER_NAMES",
        "UNITS",
        "TRAJECTORY_TYPES",
    }
)
_OCCLUDED_TOKENS = frozenset({"", "nan", "null"})


@dataclass(frozen=True)
class _QTMHeader:
    """Validated header extracted from a QTM ASCII ``.tsv`` file."""

    frame_count: int
    marker_count: int
    fps: float
    unit_contract: SpatialUnitContract
    marker_names: tuple[str, ...]
    has_frame_time_cols: bool
    data_start_index: int
    description: str | None


def _parse_positive_int(raw: str, key: str, path: Path) -> int:
    """Parse a strictly positive integer header value."""
    try:
        value = int(raw)
    except ValueError as exc:
        raise AdapterContractError(
            f"QTM TSV {key} must be an integer in {path}; got {raw!r}"
        ) from exc
    if value < 1:
        raise AdapterContractError(f"QTM TSV {key} must be >= 1 in {path}; got {value}")
    return value


def _is_column_header_row(cells: list[str]) -> bool:
    """Return True when *cells* look like the QTM column-label row."""
    if not cells:
        return False
    first = cells[0].strip().lower()
    second = cells[1].strip().lower() if len(cells) > 1 else ""
    return (first == "frame" and second == "time") or first in {"x", "marker_name"}


def _parse_header_lines(lines: list[str], path: Path) -> _QTMHeader:
    """Parse and validate QTM key-value header lines before trajectory rows."""
    kv: dict[str, list[str]] = {}
    idx = 0
    while idx < len(lines):
        raw_line = lines[idx]
        if not raw_line.strip():
            idx += 1
            continue
        cells = raw_line.split("\t")
        key = cells[0].strip().upper()
        if key in _KNOWN_HEADER_KEYS:
            kv[key] = [c.strip() for c in cells[1:]]
            idx += 1
            continue
        break

    has_frame_time = False
    if idx < len(lines):
        col_cells = lines[idx].split("\t")
        if _is_column_header_row(col_cells):
            has_frame_time = (
                len(col_cells) >= 2
                and col_cells[0].strip().lower() == "frame"
                and col_cells[1].strip().lower() == "time"
            )
            idx += 1

    if "NO_OF_FRAMES" not in kv or "FREQUENCY" not in kv or "MARKER_NAMES" not in kv:
        raise AdapterContractError(
            f"QTM TSV header in {path} missing required NO_OF_FRAMES, FREQUENCY, or MARKER_NAMES."
        )

    frame_count = _parse_positive_int(kv["NO_OF_FRAMES"][0], "NO_OF_FRAMES", path)
    fps = resolve_fps(
        kv["FREQUENCY"][0],
        format_name="QTM TSV",
        path=path,
        logger=logger,
        allow_default=False,
    )
    raw_units = kv["UNITS"][0] if kv.get("UNITS") and kv["UNITS"][0] else "mm"
    unit_contract = normalize_spatial_units(
        raw_units,
        format_name="QTM TSV",
        path=path,
        default="mm",
    )

    marker_names = tuple(name for name in kv["MARKER_NAMES"] if name)
    if not marker_names:
        raise AdapterContractError(
            f"QTM TSV {path} declares no non-empty MARKER_NAMES."
        )
    if len(set(marker_names)) != len(marker_names):
        raise AdapterContractError(f"QTM TSV {path} contains duplicate MARKER_NAMES.")

    if "NO_OF_MARKERS" in kv and kv["NO_OF_MARKERS"]:
        declared_markers = _parse_positive_int(
            kv["NO_OF_MARKERS"][0], "NO_OF_MARKERS", path
        )
        if declared_markers != len(marker_names):
            raise AdapterContractError(
                f"QTM TSV {path} NO_OF_MARKERS={declared_markers} does not match "
                f"{len(marker_names)} MARKER_NAMES."
            )

    description = " ".join(kv["DESCRIPTION"]).strip() if kv.get("DESCRIPTION") else None
    return _QTMHeader(
        frame_count=frame_count,
        marker_count=len(marker_names),
        fps=fps,
        unit_contract=unit_contract,
        marker_names=marker_names,
        has_frame_time_cols=has_frame_time,
        data_start_index=idx,
        description=description or None,
    )


def _parse_coord(token: str, path: Path, row_idx: int) -> float:
    """Parse one coordinate token, mapping occluded tokens to ``NaN``."""
    stripped = token.strip()
    if stripped.lower() in _OCCLUDED_TOKENS:
        return math.nan
    try:
        value = float(stripped)
    except ValueError as exc:
        raise AdapterContractError(
            f"Malformed QTM TSV coordinate {token!r} at row {row_idx} in {path}."
        ) from exc
    if math.isinf(value):
        raise AdapterContractError(
            f"Non-finite QTM TSV coordinate {token!r} at row {row_idx} in {path}."
        )
    return value


@register_adapter
class QTMTSVAdapter(MocapSourceAdapter):
    """Source adapter for Qualisys QTM ASCII ``.tsv`` marker exports."""

    format_name: ClassVar[str] = "qtm_tsv"
    file_extensions: ClassVar[tuple[str, ...]] = (".tsv",)

    @classmethod
    def supports(cls, path: Path) -> bool:
        """Return True iff *path* is an existing Qualisys QTM ASCII ``.tsv`` file."""
        p = Path(path)
        if p.suffix.lower() not in cls.file_extensions or not p.is_file():
            return False
        try:
            with p.open(encoding="utf-8") as handle:
                seen_keys: set[str] = set()
                for _ in range(25):
                    line = handle.readline()
                    if not line:
                        break
                    key = line.split("\t", 1)[0].strip().upper()
                    if key in _KNOWN_HEADER_KEYS:
                        seen_keys.add(key)
        except (OSError, UnicodeDecodeError):
            return False
        return "NO_OF_FRAMES" in seen_keys and (
            "MARKER_NAMES" in seen_keys or "FREQUENCY" in seen_keys
        )

    def metadata(self, path: Path) -> SourceMetadata:
        """Read header-only metadata from a QTM ASCII ``.tsv`` file."""
        p = Path(path)
        header_lines: list[str] = []
        with p.open(encoding="utf-8") as handle:
            for _ in range(40):
                line = handle.readline()
                if not line:
                    break
                header_lines.append(line.rstrip("\r\n"))
                first = line.split("\t", 1)[0].strip().upper()
                if first and first not in _KNOWN_HEADER_KEYS:
                    break
        header = _parse_header_lines(header_lines, p)
        return SourceMetadata(
            format_name=self.format_name,
            fps=header.fps,
            frame_count=header.frame_count,
            unit_system=header.unit_contract.metadata_unit_system,
            notes=header.description,
        )

    def load(
        self,
        path: Path,
        calibration: Calibration | None = None,
    ) -> MarkerTrajectory:
        """Load a QTM ASCII ``.tsv`` file into a SI-meter :class:`MarkerTrajectory`."""
        p = Path(path)
        lines = p.read_text(encoding="utf-8").splitlines()
        header = _parse_header_lines(lines, p)
        scale = header.unit_contract.scale_to_meters
        expected_cols = (
            2 if header.has_frame_time_cols else 0
        ) + header.marker_count * 3

        frames: list[MarkerFrame] = []
        prev_ts: float | None = None
        data_rows = [ln for ln in lines[header.data_start_index :] if ln.strip()]
        for fi, raw_row in enumerate(data_rows):
            cells = raw_row.split("\t")
            if len(cells) < expected_cols:
                cells.extend([""] * (expected_cols - len(cells)))
            if header.has_frame_time_cols:
                try:
                    frame_idx = int(float(cells[0]))
                    timestamp = float(cells[1])
                except ValueError as exc:
                    raise AdapterContractError(
                        f"Malformed QTM TSV frame/time at row {fi} in {p}."
                    ) from exc
                if not math.isfinite(timestamp) or timestamp < 0.0:
                    raise AdapterContractError(
                        f"Invalid QTM TSV timestamp {timestamp!r} at row {fi} in {p}."
                    )
                if prev_ts is not None and timestamp < prev_ts:
                    raise AdapterContractError(
                        f"Non-monotonic QTM TSV timestamp {timestamp} < {prev_ts} "
                        f"at row {fi} in {p}."
                    )
                prev_ts = timestamp
                offset = 2
            else:
                frame_idx = fi + 1
                timestamp = fi / header.fps
                offset = 0

            markers: dict[str, Marker] = {}
            for mi, name in enumerate(header.marker_names):
                base = offset + mi * 3
                x = _parse_coord(cells[base], p, fi)
                y = _parse_coord(cells[base + 1], p, fi)
                z = _parse_coord(cells[base + 2], p, fi)
                if has_nan_coordinate(x, y, z):
                    continue
                markers[name] = Marker(
                    name=name,
                    x=x * scale,
                    y=y * scale,
                    z=z * scale,
                    residual=None,
                    occluded=False,
                )
            frames.append(
                MarkerFrame(timestamp=timestamp, markers=markers, frame_index=frame_idx)
            )

        if not frames:
            raise AdapterContractError(f"QTM TSV file {p} has no data rows.")
        return MarkerTrajectory(
            id=f"qtm-tsv-{p.stem}",
            frames=frames,
            calibration=calibration,
            metadata={
                "source_file": str(p),
                "source_format": self.format_name,
                "units": header.unit_contract.token,
                "frequency_hz": header.fps,
            },
        )
