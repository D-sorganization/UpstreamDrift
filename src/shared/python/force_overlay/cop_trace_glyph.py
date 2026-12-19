"""Renderer-neutral CoP pressure-trace glyph (#15776 WP-4, ADR-0052).

Turns a CoP stream (one ground-plane point per frame, the segment id that breaks
the trace, and the base-of-support flag) into coloured segments that every
viewer and report can draw the same way. Out-of-hull samples are flagged hollow
and dashed at their recorded coordinates; they are never clamped. The module is
headless: it imports no plotting library, and the colour ramp is data in
``CopTraceSettings``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

__all__ = [
    "CopColorMode",
    "CopLegend",
    "CopTraceGlyph",
    "CopTraceSample",
    "CopTraceSegment",
    "CopTraceSettings",
    "build_cop_trace_glyph",
]

Vec3 = tuple[float, float, float]
Rgba = tuple[float, float, float, float]
GLYPH_KIND = "cop_trace"


class CopColorMode(str, Enum):
    """What the trace colour encodes."""

    TIME = "time"
    FZ = "fz"


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return float(value)


def _vec3(value: object, name: str) -> Vec3:
    if not isinstance(value, Sequence) or len(value) != 3:
        raise ValueError(f"{name} must have length 3")
    return (
        _finite(value[0], name),
        _finite(value[1], name),
        _finite(value[2], name),
    )


@dataclass(frozen=True)
class CopTraceSettings:
    """Display settings; every number the glyph uses lives here."""

    color_mode: CopColorMode = CopColorMode.TIME
    colormap: str = "cividis"
    ramp_stops: tuple[Vec3, ...] = (
        (0.0, 0.135, 0.305),
        (0.263, 0.322, 0.427),
        (0.486, 0.489, 0.471),
        (0.727, 0.665, 0.380),
        (0.995, 0.909, 0.217),
    )
    line_width_m: float = 0.004
    alpha: float = 1.0
    hollow_alpha: float = 0.6
    fz_unit: str = "N"

    def __post_init__(self) -> None:
        if not isinstance(self.color_mode, CopColorMode):
            raise TypeError("color_mode must be a CopColorMode")
        if self.colormap != "cividis":
            raise ValueError("colormap must be 'cividis' (the ramp stops encode it)")
        if len(self.ramp_stops) < 2:
            raise ValueError("ramp stops need at least two entries")
        for stop in self.ramp_stops:
            if not isinstance(stop, Sequence) or len(stop) != 3:
                raise ValueError("each ramp stop must have exactly 3 channels")
            if any(not 0.0 <= _finite(c, "ramp stop") <= 1.0 for c in stop):
                raise ValueError("ramp stop channels must lie in [0, 1]")
        if _finite(self.line_width_m, "line_width_m") <= 0.0:
            raise ValueError("line width must be positive")
        for name in ("alpha", "hollow_alpha"):
            if not 0.0 <= _finite(getattr(self, name), name) <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not self.fz_unit:
            raise ValueError("fz_unit must be non-empty")


@dataclass(frozen=True)
class CopTraceSample:
    """One drawn CoP point; ``hollow`` and ``dashed`` mark an out-of-hull sample."""

    time_s: float
    position: Vec3
    rgba: Rgba
    hollow: bool
    dashed: bool


@dataclass(frozen=True)
class CopTraceSegment:
    """Consecutive samples of one contact; the trace breaks between segments."""

    segment_id: int
    samples: tuple[CopTraceSample, ...]


@dataclass(frozen=True)
class CopLegend:
    """Colour legend for Fz colouring, in newtons."""

    min_n: float
    max_n: float
    unit: str
    colormap: str


@dataclass(frozen=True)
class CopTraceGlyph:
    """The full trace: segments, line width and an optional Fz legend."""

    segments: tuple[CopTraceSegment, ...]
    line_width_m: float
    color_mode: CopColorMode
    legend: CopLegend | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form."""
        return {
            "kind": GLYPH_KIND,
            "line_width_m": self.line_width_m,
            "color_mode": self.color_mode.value,
            "legend": None
            if self.legend is None
            else {
                "min_n": self.legend.min_n,
                "max_n": self.legend.max_n,
                "unit": self.legend.unit,
                "colormap": self.legend.colormap,
            },
            "segments": [
                {
                    "segment_id": seg.segment_id,
                    "samples": [
                        {
                            "time_s": s.time_s,
                            "position": list(s.position),
                            "rgba": list(s.rgba),
                            "hollow": s.hollow,
                            "dashed": s.dashed,
                        }
                        for s in seg.samples
                    ],
                }
                for seg in self.segments
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CopTraceGlyph:
        """Rebuild a glyph from ``to_dict`` output, validating every field.

        Applies the same rules as the builder path: a positive line width,
        rgba channels in [0, 1], real ``bool``/``int`` fields (no coercion),
        ``min_n <= max_n`` and a legend only in Fz mode. Missing keys and bad
        values raise ``ValueError``; wrong types raise ``TypeError``.
        """
        if _key(data, "kind", "glyph") != GLYPH_KIND:
            raise ValueError(f"kind must be {GLYPH_KIND!r}")
        width = _finite(_key(data, "line_width_m", "glyph"), "line_width_m")
        if width <= 0.0:
            raise ValueError("line_width_m must be positive")
        mode_raw = _key(data, "color_mode", "glyph")
        if not isinstance(mode_raw, str):
            raise TypeError("color_mode must be a str")
        mode = CopColorMode(mode_raw)
        legend = _legend_from(_key(data, "legend", "glyph"), mode)
        segments_raw = _key(data, "segments", "glyph")
        if not isinstance(segments_raw, list):
            raise TypeError("segments must be a list")
        return cls(
            tuple(_segment_from(seg) for seg in segments_raw), width, mode, legend
        )


def _key(mapping: object, key: str, where: str) -> Any:
    """Return ``mapping[key]``; a missing key is a ValueError, never KeyError."""
    if not isinstance(mapping, dict):
        raise TypeError(f"{where} must be a dict, got {type(mapping).__name__}")
    if key not in mapping:
        raise ValueError(f"{where} is missing required key {key!r}")
    return mapping[key]


def _strict_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _strict_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _label(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty str")
    return value


def _legend_from(raw: object, mode: CopColorMode) -> CopLegend | None:
    if raw is None:
        return None
    if mode is not CopColorMode.FZ:
        raise ValueError("a legend is only valid in Fz colour mode")
    min_n = _finite(_key(raw, "min_n", "legend"), "min_n")
    max_n = _finite(_key(raw, "max_n", "legend"), "max_n")
    if min_n > max_n:
        raise ValueError(f"legend min_n {min_n} exceeds max_n {max_n}")
    unit = _label(_key(raw, "unit", "legend"), "unit")
    return CopLegend(
        min_n, max_n, unit, _label(_key(raw, "colormap", "legend"), "colormap")
    )


def _segment_from(raw: object) -> CopTraceSegment:
    seg_id = _strict_int(_key(raw, "segment_id", "segment"), "segment_id")
    samples_raw = _key(raw, "samples", "segment")
    if not isinstance(samples_raw, list):
        raise TypeError("samples must be a list")
    samples = tuple(
        CopTraceSample(
            _finite(_key(s, "time_s", "sample"), "time_s"),
            _vec3(_key(s, "position", "sample"), "position"),
            _rgba(_key(s, "rgba", "sample")),
            _strict_bool(_key(s, "hollow", "sample"), "hollow"),
            _strict_bool(_key(s, "dashed", "sample"), "dashed"),
        )
        for s in samples_raw
    )
    return CopTraceSegment(seg_id, samples)


def _rgba(value: object) -> Rgba:
    if not isinstance(value, Sequence) or len(value) != 4:
        raise ValueError("rgba must have length 4")
    r, g, b, a = (_finite(c, "rgba") for c in value)
    if any(not 0.0 <= c <= 1.0 for c in (r, g, b, a)):
        raise ValueError("rgba channels must lie in [0, 1]")
    return (r, g, b, a)


def _ramp(stops: tuple[Vec3, ...], t: float) -> Vec3:
    """Piecewise-linear colour at ``t`` in [0, 1]."""
    scaled = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    lo = min(int(scaled), len(stops) - 2)
    frac = scaled - lo
    a, b = stops[lo], stops[lo + 1]
    return (
        a[0] + (b[0] - a[0]) * frac,
        a[1] + (b[1] - a[1]) * frac,
        a[2] + (b[2] - a[2]) * frac,
    )


def _check_length(name: str, seq: Sequence[object] | None, n: int) -> None:
    if seq is not None and len(seq) != n:
        raise ValueError(f"{name} length {len(seq)} != times_s length {n}")


def build_cop_trace_glyph(
    times_s: Sequence[float],
    cop_m: Sequence[Sequence[float] | None],
    cop_segment_id: Sequence[int],
    bos_valid: Sequence[bool],
    *,
    fz_n: Sequence[float] | None = None,
    settings: CopTraceSettings | None = None,
) -> CopTraceGlyph:
    """Build the CoP trace glyph from per-frame arrays of equal length.

    ``cop_m[i]`` is ``None`` where there is no CoP (no contact); that frame is
    skipped. A change of ``cop_segment_id`` starts a new segment, so the drawn
    trace breaks there. Samples with ``bos_valid`` false are flagged, not moved.
    """
    cfg = settings or CopTraceSettings()
    n = len(times_s)
    _check_length("cop_m", cop_m, n)
    _check_length("cop_segment_id", cop_segment_id, n)
    _check_length("bos_valid", bos_valid, n)
    _check_length("fz_n", fz_n, n)
    if cfg.color_mode is CopColorMode.FZ and fz_n is None:
        raise ValueError("fz_n is required for Fz colouring")
    if any(not isinstance(v, bool) for v in bos_valid):
        raise TypeError("bos_valid entries must be bool")
    times = [_finite(t, "times_s") for t in times_s]
    fz = None if fz_n is None else [_finite(f, "fz_n") for f in fz_n]
    drawn = [i for i in range(n) if cop_m[i] is not None]
    positions = {i: _vec3(cop_m[i], "cop_m") for i in drawn}
    if cfg.color_mode is CopColorMode.FZ and fz is not None:
        values = [fz[i] for i in drawn]
    else:
        values = [times[i] for i in drawn]
    lo, hi = (min(values), max(values)) if values else (0.0, 0.0)
    span = hi - lo

    segments: list[CopTraceSegment] = []
    current: list[CopTraceSample] = []
    current_id: int | None = None
    for i in drawn:
        seg_id = cop_segment_id[i]
        if isinstance(seg_id, bool) or not isinstance(seg_id, int):
            raise TypeError("cop_segment_id entries must be int")
        if current_id is not None and seg_id != current_id:
            segments.append(CopTraceSegment(current_id, tuple(current)))
            current = []
        current_id = seg_id
        value = fz[i] if cfg.color_mode is CopColorMode.FZ and fz else times[i]
        t = (value - lo) / span if span > 0.0 else 0.0
        flagged = not bos_valid[i]
        r, g, b = _ramp(cfg.ramp_stops, t)
        alpha = cfg.hollow_alpha if flagged else cfg.alpha
        current.append(
            CopTraceSample(times[i], positions[i], (r, g, b, alpha), flagged, flagged)
        )
    if current_id is not None:
        segments.append(CopTraceSegment(current_id, tuple(current)))
    legend = (
        CopLegend(lo, hi, cfg.fz_unit, cfg.colormap)
        if cfg.color_mode is CopColorMode.FZ and values
        else None
    )
    return CopTraceGlyph(tuple(segments), cfg.line_width_m, cfg.color_mode, legend)
