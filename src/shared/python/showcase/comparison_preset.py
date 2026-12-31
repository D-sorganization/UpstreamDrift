"""Comparison preset: two matched swings, alignment and normalisation (#18130).

Parsed by ``preset_07_registry.resolve_preset_spec`` and held in the same
``PresetRegistry`` as the single-swing presets. Event sync and channel rules
belong to ``swing_comparison``; layout and regeneration to ``fleet_render``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, Final

from src.shared.python.showcase import preset_07_registry as reg
from src.shared.python.swing_comparison.phase_sync import (
    CHANNEL_KINDS,
    PhaseClock,
    PhaseEvents,
    comparison_rule,
)

_CANVAS: Final = ("preset_id", "output_relpath", "plate_id", "width", "height", "fps")
PROVENANCE: Final[tuple[str, ...]] = ("measured", "fitted", "simulated", "assumed")
ALIGNMENTS: Final[tuple[str, ...]] = ("phase_events",)
_MIN_LENGTH_M, _MAX_LENGTH_M = 0.3, 3.0
_SCALES: Final[tuple[str, ...]] = ("height", "club_length")
_VIEWS: Final[tuple[tuple[str, ...], ...]] = (("FO", "DTL"), ("FO",), ("DTL",))
_SHA_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class ChannelSource:
    """One compared channel and where its values come from."""

    name: str
    kind: str
    provenance: str


@dataclass(frozen=True, slots=True)
class MatchedSwingRef:
    """Reference to one matched swing; the bundle is named by digest, not path."""

    swing_id: str
    bundle_sha256: str
    caption: str
    club: str
    height_m: float | None
    club_length_m: float | None
    camera_id: str
    loads_plausible: bool
    events: PhaseEvents
    channels: tuple[ChannelSource, ...]


@dataclass(frozen=True, slots=True)
class ComparisonPresetSpec:
    """Validated comparison of ``other`` against ``reference``."""

    schema_version: str
    preset_id: str
    output_relpath: str
    plate_id: str
    width: int
    height: int
    fps: float
    alignment: str
    length_normalization: str
    views: tuple[str, ...]
    reference: MatchedSwingRef
    other: MatchedSwingRef
    manifest_id: str

    def clock(self) -> PhaseClock:
        """Return the event-based map from reference time to other time."""
        return PhaseClock(self.reference.events, self.other.events)

    def channel_rules(self) -> dict[str, str]:
        """Return the comparison rule for each channel."""
        same = self.reference.club == self.other.club
        loads = self.reference.loads_plausible and self.other.loads_plausible
        return {
            c.name: comparison_rule(c.kind, same_club=same, loads_plausible=loads)
            for c in self.reference.channels
        }

    def length_scale(self) -> float:
        """Return the factor for the other swing's lengths; never for angles."""
        if self.length_normalization == "none":
            return 1.0
        name = f"{self.length_normalization}_m"
        return float(getattr(self.reference, name) / getattr(self.other, name))

    def normalize_other_value(self, name: str, value: float) -> float:
        """Scale a declared length sample, preserving angles and other units."""
        channel = next((c for c in self.other.channels if c.name == name), None)
        if channel is None:
            reg._fail(f"undeclared channel {name!r}", "INVALID_CHANNEL")
        sample = reg._flt(value, name, "INVALID_SAMPLE")
        if channel.kind != "length":
            return sample
        return reg._flt(sample * self.length_scale(), name, "INVALID_SAMPLE")

    def mismatch_label(self) -> str | None:
        """Return the on-screen club mismatch label, or None for equal clubs."""
        a, b = self.reference.club, self.other.club
        return None if a == b else f"{a} vs {b}, club mismatch"


def _keys(raw: Any, cls: type, *, drop: str = "") -> Mapping[str, Any]:
    reg._ok(isinstance(raw, Mapping), f"{cls.__name__} type", "INVALID_TYPE")
    names = {f.name for f in fields(cls)} - {drop}
    reg._ok(set(raw) == names, f"{cls.__name__} keys", "INVALID_SCHEMA")
    return raw


def _label(raw: Any, name: str) -> str:
    text = reg._str(raw, name)
    reg._ok(bool(text) and text == text.strip(), name, "INVALID_LABEL")
    return text


def _length(raw: Any, name: str) -> float | None:
    if raw is None:
        return None
    value = reg._flt(raw, name, "INVALID_LENGTH")
    reg._ok(_MIN_LENGTH_M <= value <= _MAX_LENGTH_M, name, "INVALID_LENGTH")
    return value


def _channel(raw: Any) -> ChannelSource:
    item = {k: _label(v, k) for k, v in _keys(raw, ChannelSource).items()}
    known = item["kind"] in CHANNEL_KINDS and item["provenance"] in PROVENANCE
    reg._ok(known, f"channel {item['name']!r}", "INVALID_CHANNEL")
    return ChannelSource(**item)


def _swing(raw: Any) -> MatchedSwingRef:
    item = dict(_keys(raw, MatchedSwingRef))
    for name in ("swing_id", "caption", "club", "camera_id"):
        item[name] = _label(item[name], name)
    sha = reg._str(item["bundle_sha256"], "bundle_sha256")
    reg._ok(_SHA_RE.fullmatch(sha) is not None, "bundle_sha256", "INVALID_BUNDLE")
    for name in ("height_m", "club_length_m"):
        item[name] = _length(item[name], name)
    reg._ok(type(item["loads_plausible"]) is bool, "loads_plausible", "INVALID_TYPE")
    raw_events = _keys(item["events"], PhaseEvents)
    times = {k: reg._flt(v, k, "INVALID_EVENTS") for k, v in raw_events.items()}
    try:
        item["events"] = PhaseEvents(**times)
    except ValueError as exc:
        reg._fail(str(exc), "INVALID_EVENTS")
    reg._ok(isinstance(item["channels"], (list, tuple)), "channels", "INVALID_TYPE")
    item["channels"] = tuple(_channel(c) for c in item["channels"])
    names = [c.name for c in item["channels"]]
    reg._ok(0 < len(names) == len(set(names)), "channel names", "INVALID_CHANNEL")
    return MatchedSwingRef(**item)


def _check_pair(a: MatchedSwingRef, b: MatchedSwingRef, normalization: str) -> None:
    reg._ok(a.swing_id != b.swing_id, "swing_id", "DUPLICATE_SWING")
    reg._ok(a.camera_id == b.camera_id, "camera_id", "CAMERA_MISMATCH")
    kinds = [{(c.name, c.kind) for c in s.channels} for s in (a, b)]
    reg._ok(kinds[0] == kinds[1], "channels differ", "CHANNEL_MISMATCH")
    if normalization != "none":
        reg._ok(normalization in _SCALES, normalization, "INVALID_NORMALIZATION")
        known = [getattr(s, f"{normalization}_m") for s in (a, b)]
        reg._ok(None not in known, normalization, "MISSING_SCALE_METADATA")


def parse_comparison_spec(payload: Mapping[str, Any]) -> ComparisonPresetSpec:
    """Validate a comparison payload and bind its deterministic manifest ID."""
    reg._check_graph(payload)
    item = dict(_keys(payload, ComparisonPresetSpec, drop="manifest_id"))
    version = item["schema_version"]
    reg._ok(
        version == reg.COMPARISON_SCHEMA_VERSION, "schema_version", "INVALID_SCHEMA"
    )
    item |= zip(_CANVAS, reg.validate_canvas(item), strict=True)
    reg._ok(item["alignment"] in ALIGNMENTS, "alignment", "INVALID_ALIGNMENT")
    reg._ok(isinstance(item["views"], (list, tuple)), "views", "INVALID_TYPE")
    item["views"] = tuple(item["views"])
    reg._ok(item["views"] in _VIEWS, "views", "INVALID_VIEWS")
    item["reference"], item["other"] = _swing(item["reference"]), _swing(item["other"])
    normalization = reg._str(item["length_normalization"], "length_normalization")
    _check_pair(item["reference"], item["other"], normalization)
    draft = asdict(ComparisonPresetSpec(**item, manifest_id=""))
    draft.pop("manifest_id")
    return ComparisonPresetSpec(**item, manifest_id=reg.compute_manifest_id(draft))
