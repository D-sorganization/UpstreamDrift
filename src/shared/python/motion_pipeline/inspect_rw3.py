"""Read-only forensic inspector CLI and synthetic fixture emitter for ``.rw3`` (#17412).

Emits strictly zero-PII structural manifest JSON (file size, SHA-256 digest, framing,
endianness, record stride, rate/unit/handedness hints, and channel topology counts).
Raw subject names, dates, absolute paths, and trajectory sample arrays are never emitted.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import math
import re
import struct
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

SYNTHETIC_MAGIC: Final[bytes] = b"RW3SYNTH"
_SYNTHETIC_VERSION: Final[int] = 1
_SYNTHETIC_HEADER_FMT: Final[str] = "<8sIIdII"
_SYNTHETIC_HEADER_SIZE: Final[int] = struct.calcsize(_SYNTHETIC_HEADER_FMT)
_SYNTHETIC_CHANNELS: Final[int] = 7  # qw, qx, qy, qz, tx, ty, tz
_SYNTHETIC_RECORD_FMT: Final[str] = "<d7f"
_SYNTHETIC_RECORD_SIZE: Final[int] = struct.calcsize(_SYNTHETIC_RECORD_FMT)
_SNIFF_BYTES: Final[int] = 8192

_UNIT_MAP: Final[dict[str, Literal["meters", "centimeters", "millimeters"]]] = {
    "m": "meters",
    "meter": "meters",
    "meters": "meters",
    "cm": "centimeters",
    "centimeter": "centimeters",
    "centimeters": "centimeters",
    "mm": "millimeters",
    "millimeter": "millimeters",
    "millimeters": "millimeters",
}
_RATE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:rate(?:_hz)?|fps|sample_rate)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_UNITS_RE: Final[re.Pattern[str]] = re.compile(
    r"units?\s*[:=]\s*(mm|cm|m|millimeters?|centimeters?|meters?)\b",
    re.IGNORECASE,
)
_HANDED_RE: Final[re.Pattern[str]] = re.compile(
    r"(right_handed_z_up|right_handed_y_up|left_handed_y_up|left_handed_z_up)",
    re.IGNORECASE,
)


class RW3StructuralManifest(BaseModel):
    """Zero-PII structural metadata discovered by :func:`inspect_rw3`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    framing: Literal["binary", "ascii"]
    endianness: Literal["little", "big"] | None = None
    header_magic_hex: str | None = Field(default=None)
    header_size_bytes: int | None = Field(default=None, ge=0)
    file_size_bytes: int = Field(..., gt=0)
    sha256: str = Field(..., min_length=64, max_length=64)
    record_stride_bytes: int | None = Field(default=None, gt=0)
    frame_count_hint: int | None = Field(default=None, ge=0)
    rate_hz_hint: float | None = Field(default=None, gt=0)
    handedness_hint: str | None = None
    units_hint: Literal["meters", "centimeters", "millimeters"] | None = None
    channel_count_hint: int | None = Field(default=None, ge=0)
    synthetic_fixture: bool = False


def _is_likely_ascii(head: bytes) -> bool:
    if not head or b"\x00" in head:
        return False
    printable = sum(1 for b in head if 32 <= b <= 126 or b in (9, 10, 13))
    return (printable / len(head)) >= 0.90


def _inspect_synthetic_binary(raw: bytes, digest: str) -> RW3StructuralManifest:
    """Parse structural fields only from a synthetic CI ``.rw3`` fixture."""
    if len(raw) < _SYNTHETIC_HEADER_SIZE:
        raise ValueError("Synthetic RW3 header is truncated.")
    magic, version, channels, rate_hz, frame_count, flags = struct.unpack(
        _SYNTHETIC_HEADER_FMT, raw[:_SYNTHETIC_HEADER_SIZE]
    )
    if version != _SYNTHETIC_VERSION or not math.isfinite(rate_hz) or rate_hz <= 0.0:
        raise ValueError("Synthetic RW3 header contains invalid version or rate.")
    return RW3StructuralManifest(
        framing="binary",
        endianness="little",
        header_magic_hex=magic.hex(),
        header_size_bytes=_SYNTHETIC_HEADER_SIZE,
        file_size_bytes=len(raw),
        sha256=digest,
        record_stride_bytes=_SYNTHETIC_RECORD_SIZE,
        frame_count_hint=frame_count,
        rate_hz_hint=rate_hz,
        handedness_hint="right_handed_z_up" if (flags & 1) else "unknown",
        units_hint="meters" if (flags & 2) else None,
        channel_count_hint=channels,
        synthetic_fixture=True,
    )


_Problem = Literal[
    "invalid_metadata",
    "invalid_header",
    "missing_header",
    "empty_table",
    "frame_count",
    "item_count",
    "malformed_rows",
]


class RW3TableIntegrity(BaseModel):
    """Structural counts only. No raw column names, cells, or item labels."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    declared_frames: int | None
    observed_rows: int
    declared_items: int | None
    observed_items: int | None
    column_count: int | None
    min_columns: int | None
    max_columns: int | None
    malformed_rows: int
    discrepancies: tuple[_Problem, ...]


class SectionedRW3Manifest(RW3StructuralManifest):
    """Additional diagnostics only for bracketed text captures."""

    table: RW3TableIntegrity


_METADATA = {"header", "metadata", "general", "measurement", "fileinfo", "sampling"}
_FIELDS = {
    "rate": {
        "rate",
        "ratehz",
        "fps",
        "frequency",
        "samplerate",
        "samplingrate",
        "samplingfrequency",
        "sampleratehz",
        "samplingratehz",
    },
    "units": {"unit", "units", "lengthunit", "lengthunits", "distanceunits"},
    "frames": {
        "frames",
        "framecount",
        "samples",
        "samplecount",
        "numberofframes",
        "numberofsamples",
        "numframes",
        "numsamples",
    },
    "items": {"items", "itemcount", "numberofitems", "numitems"},
}
_KEYS = {key: field for field, keys in _FIELDS.items() for key in keys}
_INDICES = {"frame", "time", "time_s", "t", "t_s", "sample", "index"}


def _key(value: str) -> str:
    return re.sub(r"[ _-]", "", value.strip().lower())


def _count(value: str) -> int | None:
    return int(value) if re.fullmatch(r"[0-9]{1,18}", value) else None


def _rate(value: str) -> float | None:
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(?:hz)?", value)
    rate = float(match[1]) if match else 0.0
    return rate if math.isfinite(rate) and rate > 0 else None


def _numeric_row(cells: list[str]) -> bool:
    try:
        return all(math.isfinite(float(cell)) for cell in cells)
    except ValueError:
        return False


@dataclass
class _TableScan:
    """Accumulate physical row counts without retaining trajectory values."""

    delimiter: str | None = None
    width: int | None = None
    channels: int | None = None
    has_header: bool = False
    rows: int = 0
    malformed: int = 0
    minimum: int | None = None
    maximum: int | None = None

    def add(self, line: str) -> None:
        """Consume one physical line, preserving leading and trailing empty cells."""
        first = self.delimiter is None
        if first:
            self.delimiter = "\t" if "\t" in line else ";" if ";" in line else ","
        cells = [s.strip() for s in line.split(self.delimiter)]
        width = len(cells)
        if first:
            self.width = width
            if cells[0].lower() in _INDICES:
                self.has_header = True
                indices = sum(cell.lower() in _INDICES for cell in cells)
                if all(cells) and indices < width:
                    self.channels = width - indices
                return
        self.rows += 1
        self.minimum = min(self.minimum or width, width)
        self.maximum = max(self.maximum or width, width)
        if width != self.width or not _numeric_row(cells):
            self.malformed += 1


def _scan_sections(raw: bytes) -> tuple[dict[str, str], int | None, _TableScan]:
    """Collect only known declarations, the number of distinct items and row counts."""
    section = ""
    fields: dict[str, str] = {}
    items: set[str] = set()
    saw_items = False
    scan = _TableScan()
    for line in io.StringIO(raw.decode("utf-8-sig", errors="replace"), newline=None):
        line = line.rstrip("\n")
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = _key(stripped[1:-1])
            if re.fullmatch(r"item[0-9]+", section):
                items.add(section.removeprefix("item"))
            saw_items |= section == "items" or bool(items)
            continue
        if section == "data":
            scan.add(line)
            continue
        if section not in _METADATA and section != "items":
            continue
        pair = re.split(r"[:=\t]", stripped, maxsplit=1)
        if len(pair) != 2:
            continue
        key, value = _key(pair[0]), pair[1].strip().lower()
        if re.fullmatch(r"item[0-9]+", key) or (section == "items" and key.isdecimal()):
            saw_items = True
            if value:
                items.add(key.removeprefix("item"))
        elif key in _KEYS:
            field = _KEYS[key]
            fields[field] = value if field not in fields else ""

    return fields, len(items) if saw_items else None, scan


def _inspect_sectioned(raw: bytes, digest: str) -> SectionedRW3Manifest:
    """Compare declarations with observations without correcting either count."""
    fields, observed_items, scan = _scan_sections(raw)
    problems: list[_Problem] = []
    rate = _rate(fields.get("rate", ""))
    units = _UNIT_MAP.get(fields.get("units", ""))
    frames = _count(fields.get("frames", ""))
    declared = _count(fields.get("items", ""))
    if any(
        key in fields and value is None
        for key, value in (
            ("rate", rate),
            ("units", units),
            ("frames", frames),
            ("items", declared),
        )
    ):
        problems.append("invalid_metadata")
    if scan.channels is None:
        problems.append("invalid_header" if scan.has_header else "missing_header")
    if not scan.rows:
        problems.append("empty_table")
    if frames is not None and frames != scan.rows:
        problems.append("frame_count")
    if (
        observed_items is not None
        and declared is not None
        and declared != observed_items
    ):
        problems.append("item_count")
    if scan.malformed:
        problems.append("malformed_rows")
    return SectionedRW3Manifest(
        framing="ascii",
        file_size_bytes=len(raw),
        sha256=digest,
        frame_count_hint=frames,
        rate_hz_hint=rate,
        units_hint=units,
        channel_count_hint=scan.channels,
        table=RW3TableIntegrity(
            declared_frames=frames,
            observed_rows=scan.rows,
            declared_items=declared,
            observed_items=observed_items,
            column_count=scan.width,
            min_columns=scan.minimum,
            max_columns=scan.maximum,
            malformed_rows=scan.malformed,
            discrepancies=tuple(problems),
        ),
    )


def _inspect_ascii(raw: bytes, digest: str) -> RW3StructuralManifest:
    """Extract zero-PII structural hints from an ASCII ``.rw3`` payload."""
    text = raw[:_SNIFF_BYTES].decode("utf-8", errors="ignore")
    if any(
        _key(line.strip()[1:-1]) in _METADATA | {"items", "data"}
        for line in text.removeprefix("\ufeff").splitlines()
        if line.strip().startswith("[") and line.strip().endswith("]")
    ):
        return _inspect_sectioned(raw, digest)
    rate_match = _RATE_RE.search(text)
    units_match = _UNITS_RE.search(text)
    handed_match = _HANDED_RE.search(text)

    rate_hz = float(rate_match.group(1)) if rate_match else None
    if rate_hz is not None and (not math.isfinite(rate_hz) or rate_hz <= 0.0):
        rate_hz = None
    units_hint = _UNIT_MAP.get(units_match.group(1).lower()) if units_match else None
    handedness = handed_match.group(1).lower() if handed_match else None

    channel_count: int | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if "," in stripped and ":" not in stripped:
            cols = [c.strip() for c in stripped.split(",") if c.strip()]
            if len(cols) >= 2:
                # Exclude leading time/frame column when naming numeric channels.
                first = cols[0].lower()
                offset = 1 if first in ("t", "t_s", "time", "time_s", "frame") else 0
                channel_count = len(cols) - offset
                break

    return RW3StructuralManifest(
        framing="ascii",
        endianness=None,
        file_size_bytes=len(raw),
        sha256=digest,
        rate_hz_hint=rate_hz,
        handedness_hint=handedness,
        units_hint=units_hint,
        channel_count_hint=channel_count,
        synthetic_fixture=False,
    )


def _guess_binary_endianness(head: bytes) -> Literal["little", "big"]:
    """Heuristic endianness sniff using small-integer header words."""
    if len(head) < 8:
        return "little"
    le_val = struct.unpack_from("<I", head, 4)[0]
    be_val = struct.unpack_from(">I", head, 4)[0]
    if 0 < le_val < 10_000 and be_val >= 10_000:
        return "little"
    if 0 < be_val < 10_000 and le_val >= 10_000:
        return "big"
    return "little"


def inspect_rw3(path: str | Path) -> RW3StructuralManifest:
    """Inspect a ``.rw3`` file read-only and return a zero-PII structural manifest.

    Preconditions: ``path`` must refer to an existing, non-empty regular file.
    Postconditions: returned manifest contains no raw subject metadata, paths,
    or trajectory sample arrays.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"RW3 file does not exist: {target}")
    raw = target.read_bytes()
    if not raw:
        raise ValueError("RW3 file is empty; cannot inspect.")
    digest = hashlib.sha256(raw).hexdigest()

    if raw.startswith(SYNTHETIC_MAGIC):
        return _inspect_synthetic_binary(raw, digest)
    head = raw[:_SNIFF_BYTES]
    if _is_likely_ascii(head):
        return _inspect_ascii(raw, digest)
    return RW3StructuralManifest(
        framing="binary",
        endianness=_guess_binary_endianness(head),
        header_magic_hex=head[:8].hex(),
        file_size_bytes=len(raw),
        sha256=digest,
        synthetic_fixture=False,
    )


def emit_synthetic_rw3_fixture(
    out_path: str | Path,
    *,
    num_frames: int = 10,
    rate_hz: float = 240.0,
) -> Path:
    """Emit a deterministic, synthetic binary ``.rw3`` fixture for hosted CI.

    Preconditions: ``num_frames >= 1`` and finite ``rate_hz > 0``.
    """
    if isinstance(num_frames, bool) or num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames!r}")
    if isinstance(rate_hz, bool) or not math.isfinite(rate_hz) or rate_hz <= 0.0:
        raise ValueError(f"rate_hz must be finite and > 0, got {rate_hz!r}")

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # flags: bit 0 = right_handed_z_up, bit 1 = meters
    header = struct.pack(
        _SYNTHETIC_HEADER_FMT,
        SYNTHETIC_MAGIC,
        _SYNTHETIC_VERSION,
        _SYNTHETIC_CHANNELS,
        float(rate_hz),
        int(num_frames),
        0b11,
    )
    chunks = [header]
    for idx in range(num_frames):
        t_s = idx / float(rate_hz)
        angle = 0.2 * t_s
        qw, qz = math.cos(angle / 2.0), math.sin(angle / 2.0)
        chunks.append(
            struct.pack(
                _SYNTHETIC_RECORD_FMT, t_s, qw, 0.0, 0.0, qz, 0.1 * t_s, 0.0, 0.9
            )
        )
    dest.write_bytes(b"".join(chunks))
    return dest


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point emitting JSON manifest to stdout (zero PII)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", help="Path to a .rw3 capture to inspect.")
    parser.add_argument(
        "--emit-synthetic-fixture",
        type=Path,
        default=None,
        help="Write a deterministic synthetic .rw3 CI fixture to this path.",
    )
    parser.add_argument("--frames", type=int, default=10, help="Synthetic frame count.")
    parser.add_argument(
        "--rate-hz", type=float, default=240.0, help="Synthetic sampling rate (Hz)."
    )
    args = parser.parse_args(argv)

    if args.emit_synthetic_fixture is not None:
        emit_synthetic_rw3_fixture(
            args.emit_synthetic_fixture,
            num_frames=args.frames,
            rate_hz=args.rate_hz,
        )
        return 0
    if not args.path:
        parser.error("Either a .rw3 path or --emit-synthetic-fixture is required.")
    manifest = inspect_rw3(args.path)
    sys.stdout.write(f"{manifest.model_dump_json(indent=2)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
