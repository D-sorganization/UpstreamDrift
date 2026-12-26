"""Read-only forensic inspector CLI and synthetic fixture emitter for ``.rw3`` (#17412).

Emits strictly zero-PII structural manifest JSON (file size, SHA-256 digest, framing,
endianness, record stride, rate/unit/handedness hints, and channel topology counts).
Raw subject names, dates, absolute paths, and trajectory sample arrays are never emitted.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import struct
import sys
from collections.abc import Sequence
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


def _inspect_ascii(raw: bytes, digest: str) -> RW3StructuralManifest:
    """Extract zero-PII structural hints from an ASCII ``.rw3`` payload."""
    text = raw[:_SNIFF_BYTES].decode("utf-8", errors="ignore")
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
