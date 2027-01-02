"""Read-only WP7 snapshots for a common setup and delivery model."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from typing import Any

from src.shared.python.club_fitting.record_comparison import FlexComparison
from src.shared.python.club_fitting.replay_sweep import ShaftFitRecord
from src.shared.python.clubfitting.readonly_report_view import (
    NON_CLINICAL_DISCLAIMER,
    ClubResponse,
    ReadOnlyFittingRow,
    build_clubfitting_report_view,
)


@dataclass(frozen=True, slots=True)
class FlexRow:
    """Measured values in input order, with optional existing WP7 ranking."""

    label: str
    cpm: float | None
    delivered_loft_deg: float | None
    head_speed_mph: float | None
    carry_yd: float | None
    status: str


@dataclass(frozen=True, slots=True)
class FlexView:
    """Immutable setup and outputs. Unknown measurements stay absent."""

    static_loft_deg: float
    adjustment: str
    setting: str
    address: str
    delivery: str
    rows: tuple[FlexRow, ...]
    disclaimer: str = NON_CLINICAL_DISCLAIMER


def _metric(row: Mapping[str, Any], *keys: str) -> float | None:
    values = [row[k] for k in keys if row.get(k) is not None]
    if not values:
        return None
    if any(type(v) not in (float, int) or v != values[0] for v in values):
        raise ValueError(f"Invalid or conflicting {keys[0]}")
    return values[0]


def _status(
    row: Mapping[str, Any],
    response: ReadOnlyFittingRow | None,
    record: ShaftFitRecord,
) -> str:
    if response is None:
        return ""
    flags = (record.torque_feasible, record.rom_feasible)
    if (False in flags and response.torque_rom_feasible) or (
        all(flags) and not response.torque_rom_feasible
    ):
        raise ValueError("WP7 feasibility contradicts the measured limits")
    if response.delivery_model != row["delivery_model"] or any(
        row.get(k) != band.center for k, band in response.metrics.items()
    ):
        raise ValueError("WP7 response disagrees with fitting evidence")
    status = [f"Rank {response.rank}"]
    if response.tie_badge:
        status.append(response.tie_badge)
    if False in flags:
        status.append("Infeasible")
    else:
        status.append("Feasible" if all(flags) else "Feasibility unknown")
    return " · ".join(status)


def _ranked_by_id(
    responses: Sequence[ClubResponse], primary_metric: str | None
) -> dict[str, ReadOnlyFittingRow]:
    """Index the Swing Report rows, so both surfaces derive the same ties."""
    if primary_metric is None:
        raise ValueError("WP7 responses require the ranked primary_metric")
    if not all(isinstance(r, ClubResponse) for r in responses) or len(
        {r.record_id for r in responses}
    ) != len(responses):
        raise ValueError("Expected unique WP7 responses")
    report = build_clubfitting_report_view(responses, primary_metric=primary_metric)
    return {row.record_id: row for row in report.rows}


def build_flex_view(
    records: Sequence[ShaftFitRecord],
    *,
    responses: Sequence[ClubResponse] | None = None,
    primary_metric: str | None = None,
) -> FlexView:
    """Return one snapshot. Optional responses must match every record by label.

    Responses require ``primary_metric``, the metric whose uncertainty bands
    decide ties. A row reads feasible only when both record limits were met.
    """
    comparison = FlexComparison.from_records(records)
    setup = comparison.setup
    adj = setup.adjustment
    if adj.mode == "sleeve":
        tag = "SleeveSetting"
        setting = f"Index {adj.index} · {adj.positions_deg[adj.index]}°"
    else:
        tag = "SyntheticOverride"
        setting = f"Loft {adj.loft_deg}° · Face {adj.face_angle_deg}°"
    by_id = {} if responses is None else _ranked_by_id(responses, primary_metric)
    rows = []
    for row, record in zip(comparison.rows, records, strict=True):
        label = row.get("label") or row["flex"]
        if responses is not None and label not in by_id:
            raise ValueError("Missing WP7 response")
        loft = _metric(
            row, "delivered_loft_deg", "shot_dynamic_loft_deg", "dynamic_loft_deg"
        )
        if loft is not None and not -90 <= loft <= 90:
            raise ValueError("Delivered loft outside elevation range")
        rows.append(
            FlexRow(
                label,
                _metric(row, "flex_cpm"),
                loft,
                _metric(row, "impact_head_speed_mph"),
                _metric(row, "shot_carry_yd"),
                _status(row, by_id.pop(label, None), record),
            )
        )
    if by_id:
        raise ValueError("Unexpected WP7 responses")
    return FlexView(
        setup.neutral_loft_deg,
        tag,
        setting,
        setup.address_convention,
        comparison.delivery_model,
        tuple(rows),
    )


def load_flex_view(data: str) -> FlexView:
    """Load a v2 record array or the records from an overlay configuration."""
    rows = json.loads(data)
    if isinstance(rows, dict):
        rows = rows.get("records")
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and row.get("schema_version") == 2 for row in rows
    ):
        raise ValueError("Expected a ShaftFitRecord v2 array")
    return build_flex_view([ShaftFitRecord.from_dict(row) for row in rows])
