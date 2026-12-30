"""Read-only clubfitting snapshots for the Swing Report."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from html import escape
from types import MappingProxyType
from typing import Any, Final, Literal

SCHEMA_VERSION: Final[int] = 2
MAX_PAYLOAD_DEPTH: Final[int] = 16
Delivery = Literal["replay", "adaptive"]
Reason = Literal["uncertainty_overlap", "n12_rank_flip", "identical_score"]
ALLOWED_DELIVERY_MODELS: Final = frozenset({"replay", "adaptive"})
ALLOWED_TIE_REASONS: Final = frozenset(
    {"uncertainty_overlap", "n12_rank_flip", "identical_score"}
)
TIE_BADGE_OVERLAP: Final = "Tied (uncertainty overlap)"
NON_CLINICAL_DISCLAIMER: Final = (
    "Non-clinical biomechanical simulation output for equipment comparison only. "
    "This is not medical or clinical advice."
)
_EMPTY = "EMPTY_OR_MISSING_FIELD"


class ClubfittingViewError(ValueError):
    """Structured validation error raised while building a Swing Report view."""

    def __init__(self, message: str, *, code: str):
        super().__init__(message)
        self.code = code


def validate_payload_graph(payload: Any, *, max_depth: int = MAX_PAYLOAD_DEPTH) -> None:
    """Track only ancestors so shared subtrees remain legal."""
    active: set[int] = set()
    stack = [(payload, 0, False)]
    while stack:
        item, depth, leaving = stack.pop()
        if leaving:
            active.remove(id(item))
            continue
        if depth > max_depth or id(item) in active:
            raise ClubfittingViewError("Invalid nesting", code="PAYLOAD_DEPTH_OR_CYCLE")
        if isinstance(item, (Mapping, list, tuple, set)):
            active.add(id(item))
            stack.append((item, depth, True))
            children = item.values() if isinstance(item, Mapping) else item
            stack.extend((v, depth + 1, False) for v in children)


def _no_bool(value: object) -> None:
    if isinstance(value, bool):
        raise ClubfittingViewError("Unexpected boolean", code="INVALID_TYPE_BOOL")


def _text(value: object) -> str:
    _no_bool(value)
    if not isinstance(value, str) or not value.strip():
        raise ClubfittingViewError("Expected text", code=_EMPTY)
    if "javascript:" in "".join(value.lower().split()):
        raise ClubfittingViewError("Unsafe text", code="UNSAFE_URI_SCHEME")
    return value.strip()


def _escape(value: str) -> str:
    return escape(value).replace("=", "&#61;")


def _number(value: float) -> float:
    _no_bool(value)
    try:
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value) or 0.0
    except OverflowError as exc:
        raise ClubfittingViewError("Overflow", code="NON_FINITE_METRIC") from exc
    raise ClubfittingViewError("Expected finite number", code="NON_FINITE_METRIC")


@dataclass(frozen=True, slots=True)
class MetricBand:
    """Finite symmetric metric interval represented by center and half-width."""

    center: float
    half_width: float

    def __post_init__(self) -> None:
        for key in ("center", "half_width"):
            object.__setattr__(self, key, _number(getattr(self, key)))
        if self.half_width < 0:
            raise ClubfittingViewError("Negative width", code="NEGATIVE_HALF_WIDTH")

    @property
    def low(self) -> float:
        """Return the inclusive lower bound of the uncertainty band."""
        return self.center - self.half_width

    @property
    def high(self) -> float:
        """Return the inclusive upper bound of the uncertainty band."""
        return self.center + self.half_width

    def overlaps(self, other: MetricBand) -> bool:
        """Return whether this uncertainty band intersects ``other``."""
        return self.low <= other.high and other.low <= self.high


def _parse(cls: type[Any], raw: Any) -> Any:
    if isinstance(raw, cls):
        return raw
    if not isinstance(raw, Mapping) or set(raw) != {f.name for f in fields(cls)}:
        raise ClubfittingViewError(f"Invalid {cls.__name__} fields", code=_EMPTY)
    return cls(**raw)


@dataclass(frozen=True, slots=True)
class ClubResponse:
    """Validated immutable schema v2 clubfitting evaluation record."""

    schema_version: Literal[2]
    record_id: str
    club_label: str
    delivery_model: Delivery
    torque_rom_feasible: bool
    metrics: Mapping[str, MetricBand]
    rank: int
    is_tied: bool
    tie_reason: Reason | None

    def __post_init__(self) -> None:
        for v in (self.schema_version, self.rank, self.delivery_model, self.tie_reason):
            _no_bool(v)
        if (
            type(self.schema_version) is not int
            or self.schema_version != SCHEMA_VERSION
            or type(self.rank) is not int
            or self.rank < 1
        ):
            raise ClubfittingViewError(
                "Invalid version or rank", code="INVALID_SCHEMA_OR_RANK"
            )
        if not all(
            isinstance(b, bool) for b in (self.is_tied, self.torque_rom_feasible)
        ):
            raise ClubfittingViewError("Expected boolean", code="INVALID_BOOL_FIELD")
        for value, options in (
            (self.delivery_model, ALLOWED_DELIVERY_MODELS),
            (self.tie_reason, ALLOWED_TIE_REASONS),
        ):
            if value is None and options is ALLOWED_TIE_REASONS:
                continue
            if not isinstance(value, str) or value not in options:
                raise ClubfittingViewError("Unknown choice", code="UNKNOWN_ENUM_VALUE")
        if not self.is_tied and self.tie_reason is not None:
            raise ClubfittingViewError("Tie mismatch", code="INCONSISTENT_TIE_STATE")
        if not isinstance(self.metrics, Mapping) or not self.metrics:
            raise ClubfittingViewError("Missing metrics", code=_EMPTY)
        bands = {_text(k): _parse(MetricBand, v) for k, v in self.metrics.items()}
        if len(bands) != len(self.metrics):
            raise ClubfittingViewError("Duplicate metric", code=_EMPTY)
        object.__setattr__(self, "metrics", MappingProxyType(bands))
        object.__setattr__(self, "record_id", _text(self.record_id))
        object.__setattr__(self, "club_label", _text(self.club_label))


@dataclass(frozen=True, slots=True)
class ReadOnlyFittingRow:
    """Immutable presentation row for a single clubfitting candidate."""

    record_id: str
    club_label: str
    delivery_model: Delivery
    delivery_badge: str
    torque_rom_feasible: bool
    primary_metric: str
    primary_band: MetricBand
    rank: int
    is_tied: bool
    tie_badge: str | None
    metrics: Mapping[str, MetricBand]

    def render(self) -> str:
        """Render this row as an escaped offline HTML list item."""
        band = self.primary_band
        status = "Feasible" if self.torque_rom_feasible else "Infeasible"
        label = _escape(self.club_label)
        return (
            f"<li>{self.rank}. {label} — {escape(self.delivery_badge)} — "
            f"Torque/ROM: {status} — {_escape(self.primary_metric)} "
            f"{band.center} ± {band.half_width} — {escape(self.tie_badge or 'Untied')}</li>"
        )


@dataclass(frozen=True, slots=True)
class ClubfittingReportView:
    """Read-only Swing Report view bundling rows, tie status, and HTML output."""

    rows: tuple[ReadOnlyFittingRow, ...]
    has_overlapping_tie: bool
    disclaimer: str
    html_fragment: str

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON-serializable snapshot dictionary of this view."""
        result = _snapshot(self)
        rows = []
        for row in self.rows:
            data = _snapshot(row)
            data["metrics"] = {k: asdict(v) for k, v in row.metrics.items()}
            data["primary_band"] = asdict(row.primary_band)
            rows.append(data)
        result["rows"] = rows
        return result


def _snapshot(obj: Any) -> dict[str, Any]:
    return {f.name: getattr(obj, f.name) for f in fields(obj)}


def build_clubfitting_report_view(
    responses: Sequence[ClubResponse | Mapping[str, Any]], *, primary_metric: str
) -> ClubfittingReportView:
    """Build an immutable Swing Report view from validated schema v2 records."""
    key = _text(primary_metric)
    if (
        not isinstance(responses, Sequence)
        or isinstance(responses, (str, bytes))
        or not responses
    ):
        raise ClubfittingViewError("Expected responses", code=_EMPTY)
    responses = tuple(responses)
    validate_payload_graph(responses)
    records: list[ClubResponse] = [_parse(ClubResponse, r) for r in responses]
    if any(key not in r.metrics for r in records):
        raise ClubfittingViewError("Missing primary metric", code=_EMPTY)
    records.sort(key=lambda r: (r.rank, r.record_id))
    tied = {i for i, r in enumerate(records) if r.tie_reason == "uncertainty_overlap"}
    for i, top in enumerate(records):
        if top.rank != records[0].rank:
            break
        for j, other in enumerate(records):
            if i != j and top.metrics[key].overlaps(other.metrics[key]):
                tied.update((i, j))
    rows = tuple(
        ReadOnlyFittingRow(
            r.record_id,
            r.club_label,
            r.delivery_model,
            f"Delivery: {r.delivery_model.title()}",
            r.torque_rom_feasible,
            key,
            r.metrics[key],
            r.rank,
            r.is_tied or i in tied,
            TIE_BADGE_OVERLAP if i in tied else "Tied" if r.is_tied else None,
            r.metrics,
        )
        for i, r in enumerate(records)
    )
    items = "".join(row.render() for row in rows)
    html = f"<p>{NON_CLINICAL_DISCLAIMER}</p><ul>{items}</ul>"
    overlap = any(records[i].rank == records[0].rank for i in tied)
    return ClubfittingReportView(rows, overlap, NON_CLINICAL_DISCLAIMER, html)
