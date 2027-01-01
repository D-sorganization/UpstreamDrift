"""Headless Swing Library filters, phase overlays and peak load table (#17889)."""

from __future__ import annotations

import hashlib
import json
from typing import Literal, Self

import numpy as np
from pydantic import Field, model_validator

from .swing_family import SwingFamilySpec, SwingLibraryRecord, ValidityBadge
from .variation import (
    Identifier,
    SwingVariationBundle,
    SwingVariationSet,
    _Record,
    _canonical,
)
from .variation_view import (
    FAILED_PLACEHOLDER,
    FIXTURE_WATERMARK,
    NEAR_ZERO,
    OverlaySeries,
    build_comparison_view,
)

Facet = Literal[
    "baseline",
    "speed",
    "lateral_shift_scale",
    "arc_length_scale",
    "plane_tilt_deg",
    "lag_delta_deg",
    "face_rotation_scale",
]
_SPEED = {"target_chs_mph", "tempo_scale"}


def _spec_hash_bound(spec: SwingFamilySpec, trace_hash: str) -> bool:
    """Bind by WP-11 family hash, or WP-1 hash when family-only axes are default.

    WP-1 bundles on main hash a SwingVariationSpec carrying only the speed
    and arc axes; that class is absent on this branch, so its canonical
    payload is rebuilt here from the same four fields it declares.
    """
    if spec.content_sha256() == trace_hash:
        return True
    if (
        spec.lateral_shift_scale != 1.0
        or spec.plane_tilt_deg != 0.0
        or spec.lag_delta_deg != 0.0
        or spec.face_rotation_scale != 1.0
    ):
        return False
    payload = {
        "arc_length_scale": spec.arc_length_scale,
        "shaft_model": spec.shaft_model,
        "target_chs_mph": spec.target_chs_mph,
        "tempo_scale": spec.tempo_scale,
    }
    canonical = json.dumps(
        _canonical(payload), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest() == trace_hash


class Selection(_Record):
    """Pin one record, then show up to three filtered overlays in caller order."""

    baseline_id: Identifier
    club: Literal["driver", "7iron"] | None = None
    axis: Facet | None = None
    badge: ValidityBadge | None = None
    overlay_ids: tuple[Identifier, ...] | None = Field(default=None, max_length=3)
    phase: float = Field(default=0, ge=0, le=1)


class FamilyEntry(_Record):
    """Join one WP-11 library record with its optional WP-1 trace."""

    record: SwingLibraryRecord
    bundle: SwingVariationBundle | None = None

    @model_validator(mode="after")
    def bind(self) -> Self:
        """Reject a trace that is not bound to this completed library record."""
        row, trace = self.record, self.bundle
        if trace is None:
            return self
        spec = row.requested_params
        if (
            row.achieved_params is None
            or row.record_id != trace.bundle_id
            or not _spec_hash_bound(spec, trace.spec_hash)
            or row.shaft_model_id != trace.shaft_model_id
            or spec.arc_length_scale != trace.arc_length_scale
            or row.achieved_params.achieved_chs_mph != trace.achieved_chs_mph
            or not trace.samples
        ):
            raise ValueError("Trace is not bound to this completed library record")
        return self

    @property
    def axes(self) -> tuple[str, ...]:
        """All requested non-default axes, including composed variations."""
        spec = self.record.requested_params
        changes = spec.model_dump(exclude_defaults=True, exclude={"club"})
        return tuple("speed" if k in _SPEED else k for k in changes) or ("baseline",)

    def matches(self, query: Selection) -> bool:
        """Return whether this entry satisfies the club, axis and badge filters."""
        return (
            (query.club is None or self.record.requested_club == query.club)
            and (query.axis is None or query.axis in self.axes)
            and (query.badge is None or self.record.validity_badge == query.badge)
        )


class Channel(_Record):
    series: OverlaySeries
    cursor: float

    @property
    def quantity(self) -> str:
        """Quantity name of this channel's overlay series."""
        return self.series.quantity


class PeakLoad(_Record):
    quantity: str
    absolute_peak_nm: float
    residual: float | None


class Column(_Record):
    record_id: str
    club: str
    axes: tuple[str, ...]
    badge: ValidityBadge
    placeholder: str | None
    channels: tuple[Channel, ...]
    loads: tuple[PeakLoad, ...]


class FamilyView(_Record):
    schema_version: Literal["1.0"] = "1.0"
    matches: tuple[str, ...]
    phase: float
    columns: tuple[Column, ...]
    watermark: str | None


def _reference(base: FamilyEntry, item: FamilyEntry) -> float | None:
    a, b = base.record, item.record
    if (
        a.achieved_retiming_alpha != 1
        or b.alpha_squared is None
        or a.unretimed_ref_id != b.unretimed_ref_id
        or a.operator_pipeline_version != b.operator_pipeline_version
        or a.shaft_model_id != b.shaft_model_id
        or a.requested_params.model_dump(exclude=_SPEED)
        != b.requested_params.model_dump(exclude=_SPEED)
        or a.validity_badge == "diagnostic_failed"
        or b.validity_badge == "diagnostic_failed"
        or not base.bundle
        or not item.bundle
        or base.bundle.baseline_id != item.bundle.baseline_id
        or base.bundle.source != item.bundle.source
    ):
        return None
    return b.alpha_squared


def _channels(item: FamilyEntry, phase: float) -> tuple[Channel, ...]:
    trace = item.bundle
    if trace is None:
        return ()
    group = SwingVariationSet(
        schema_version="1.0", baseline_id=trace.baseline_id, bundles=(trace,)
    )
    view = build_comparison_view(group, baseline_bundle_id=trace.bundle_id)
    top, impact = trace.top_index, trace.impact_index
    if top is None or impact is None:
        raise ValueError("A solved trace requires events")
    x = tuple(sample.phase for sample in trace.samples)
    body = tuple(
        OverlaySeries(
            trace.bundle_id,
            f"body_q[{index}]",
            x,
            tuple(sample.body_q[index] for sample in trace.samples),
            x[top],
            x[impact],
        )
        for index in range(len(trace.samples[0].body_q))
    )
    return tuple(
        Channel(series=s, cursor=float(np.interp(phase, s.x, s.y)))
        for s in view.overlay("phase") + body
    )


def _peaks(channels: tuple[Channel, ...]) -> dict[str, float]:
    return {
        c.quantity: max(map(abs, c.series.y))
        for c in channels
        if c.quantity.startswith("joint_torque_nm[")
    }


def _placeholder(row: SwingLibraryRecord, item: FamilyEntry) -> str | None:
    if row.execution_status == "solver_failed":
        return f"{FAILED_PLACEHOLDER}: {row.limiting_constraint}"
    if row.execution_status == "not_run":
        return "Not Run"
    return "Trace Unavailable" if item.bundle is None else row.limiting_constraint


def compare_family(
    entries: tuple[FamilyEntry, ...], selection: Selection
) -> FamilyView:
    """Return a serializable, pinned phase view and all matching candidate IDs.

    Missing traces stay empty. A null residual must render as a blank cell.
    Baseline and overlays are identified by library record ID.
    """
    query = Selection.model_validate(selection.model_dump())
    catalog: dict[str, FamilyEntry] = {}
    for item in entries:
        checked = FamilyEntry.model_validate(item.model_dump())
        key = checked.record.record_id
        if key in catalog:
            raise ValueError("Duplicate library record ID")
        catalog[key] = checked
    if query.baseline_id not in catalog:
        raise ValueError("Missing pinned baseline")
    base = catalog[query.baseline_id]
    matches = tuple(k for k, v in catalog.items() if v is not base and v.matches(query))
    ids = matches[:3] if query.overlay_ids is None else query.overlay_ids
    if len(set(ids)) != len(ids) or not set(ids).issubset(matches):
        raise ValueError("Expected distinct filtered overlays excluding baseline")

    columns = []
    reference: dict[str, float] = {}
    fixture = False
    for key in (query.baseline_id, *ids):
        item = catalog[key]
        row = item.record
        fixture |= item.bundle is not None and item.bundle.source == "fixture"
        channels = _channels(item, query.phase)
        peaks = _peaks(channels)
        if item is base:
            reference = peaks
        alpha2 = _reference(base, item)
        loads = []
        for name, peak in peaks.items():
            denominator = reference.get(name, 0.0)
            residual = None
            if (
                alpha2 is not None
                and peaks.keys() == reference.keys()
                and denominator > NEAR_ZERO
            ):
                residual = peak / denominator - alpha2
            loads.append(
                PeakLoad(quantity=name, absolute_peak_nm=peak, residual=residual)
            )
        columns.append(
            Column(
                record_id=key,
                club=row.requested_club,
                axes=item.axes,
                badge=row.validity_badge,
                placeholder=_placeholder(row, item),
                channels=channels,
                loads=tuple(loads),
            )
        )
    return FamilyView(
        matches=matches,
        phase=query.phase,
        columns=tuple(columns),
        watermark=FIXTURE_WATERMARK if fixture else None,
    )
