"""Phase-aligned family comparison on synthetic WP-1 and WP-11 inputs."""

from typing import Any

import pytest

from src.shared.python.swing_comparison.family_view import (
    FamilyEntry,
    Selection,
    compare_family,
)
from src.shared.python.swing_comparison.swing_family import (
    AchievedParams,
    SwingFamilySpec,
    SwingLibraryRecord,
)

from .test_variation_view import bundle

pytestmark = pytest.mark.unit


def entry(
    key: str,
    *,
    alpha: float | None = 1.0,
    scale: float = 1.0,
    reference: str = "base",
    fixture: bool = False,
    **params: Any,
) -> FamilyEntry:
    spec = SwingFamilySpec.model_validate({"club": "driver"} | params)
    trace = bundle(
        key,
        scale,
        spec_hash=spec.content_sha256(),
        arc_length_scale=spec.arc_length_scale,
        source="fixture" if fixture else "solver",
    )
    record = SwingLibraryRecord(
        schema_version="1.0",
        record_id=key,
        requested_params=spec,
        achieved_params=AchievedParams(achieved_chs_mph=trace.achieved_chs_mph),
        shaft_model_id=trace.shaft_model_id,
        operator_pipeline_version="synthetic",
        unretimed_ref_id=reference,
        achieved_retiming_alpha=alpha,
        limiting_constraint=None,
        provenance_hash="a" * 64,
        execution_status="completed",
        validity_badge="unverified",
        retiming_mode="uniform" if alpha else "nonuniform",
    )
    return FamilyEntry(record=record, bundle=trace)


def test_filters_composed_axes_while_keeping_the_pinned_baseline() -> None:
    entries = (
        entry("iron", club="7iron", lag_delta_deg=10.0, plane_tilt_deg=-5.0),
        entry("driver", lag_delta_deg=12.0),
        entry("base"),
    )
    view = compare_family(
        entries,
        Selection(
            baseline_id="base", club="7iron", axis="lag_delta_deg", badge="unverified"
        ),
    )
    assert view.matches == ("iron",)
    assert [c.record_id for c in view.columns] == ["base", "iron"]
    assert view.columns[1].axes == ("plane_tilt_deg", "lag_delta_deg")
    assert view.columns[1].loads[0].residual is None
    empty = compare_family(entries, Selection(baseline_id="base", badge="verified"))
    assert empty.matches == () and len(empty.columns) == 1


def test_overlay_limit_explicit_order_and_common_scrub_phase() -> None:
    rows = tuple(entry(str(i), scale=1 + i / 20, fixture=i == 4) for i in range(6))
    auto = compare_family(rows, Selection(baseline_id="0"))
    assert len(auto.matches) == 5 and len(auto.columns) == 4
    chosen = Selection(baseline_id="0", overlay_ids=("4", "1"), phase=0.25)
    view = compare_family(rows, chosen)
    assert [c.record_id for c in view.columns] == ["0", "4", "1"]
    assert view.watermark == "FIXTURE DATA"
    assert view.columns[1].channels[0].cursor == pytest.approx(-9.5 * 1.2**2)
    assert view.columns[1].channels[0].series.impact_x == 0.8
    assert view.columns[0].channels[0].series.top_x == 0.5
    assert view.columns[1].channels[0].series.x == (0.0, 0.5, 0.8, 1.0)
    assert view.phase == 0.25


def test_absolute_peaks_and_measured_alpha_not_speed_ratio() -> None:
    rows = (
        entry("base"),
        entry("fast", alpha=1.1, scale=1.2, target_chs_mph=120.0),
        entry("warp", alpha=None, scale=1.25),
        entry("arc", arc_length_scale=1.12),
    )
    view = compare_family(rows, Selection(baseline_id="base"))
    fast, warp, arc = (c.loads for c in view.columns[1:])
    assert fast[0].absolute_peak_nm == pytest.approx(28.8)
    assert fast[0].residual == pytest.approx(1.2**2 - 1.1**2)
    assert fast[1].absolute_peak_nm == 0 and fast[1].residual is None
    assert warp[0].absolute_peak_nm == 31.25 and warp[0].residual is None
    assert arc[0].absolute_peak_nm == 20 and arc[0].residual is None


def test_reference_scope_and_failed_placeholder() -> None:
    base = entry("base")
    failed = base.record.model_copy(
        update={
            "record_id": "miss",
            "execution_status": "solver_failed",
            "achieved_params": None,
            "achieved_retiming_alpha": None,
            "validity_badge": "diagnostic_failed",
            "limiting_constraint": "missed_impact",
        }
    )
    view = compare_family(
        (base, entry("other", reference="different"), FamilyEntry(record=failed)),
        Selection(baseline_id="base"),
    )
    assert view.columns[1].loads[0].residual is None
    broken = view.columns[2]
    assert broken.badge == "diagnostic_failed" and "missed_impact" in str(
        broken.placeholder
    )
    assert not broken.channels and not broken.loads


@pytest.mark.parametrize(
    "change",
    [
        {"phase": float("nan")},
        {"phase": 1.1},
        {"overlay_ids": ("x", "x")},
        {"overlay_ids": ("x", "a", "c", "d")},
        {"overlay_ids": ("base",)},
        {"overlay_ids": ("unknown",)},
        {"axis": "invalid"},
        {"baseline_id": "missing"},
        {"overlay_ids": ("x",), "badge": "verified"},
    ],
)
def test_reject_invalid_selection(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        compare_family(
            (entry("base"), entry("x")),
            Selection.model_validate({"baseline_id": "base"} | change),
        )


def test_reject_duplicate_or_misbound_data() -> None:
    row = entry("base")
    with pytest.raises(ValueError):
        compare_family((row, row), Selection(baseline_id="base"))
    with pytest.raises(ValueError):
        FamilyEntry(record=row.record, bundle=bundle("base"))


def test_scrub_also_returns_body_coordinates_and_serializes() -> None:
    view = compare_family((entry("base"),), Selection(baseline_id="base", phase=1.0))
    body = [
        c for c in view.columns[0].channels if c.series.quantity.startswith("body_q")
    ]
    assert [c.series.quantity for c in body] == ["body_q[0]", "body_q[1]"]
    assert [c.cursor for c in body] == [0.0, 0.0]
    assert type(view).model_validate_json(view.to_canonical_json()) == view


def _wp1_spec_hash(**changes: Any) -> str:
    """Canonical WP-1 SwingVariationSpec hash (class lands on main, not this branch)."""
    import hashlib
    import json

    import importlib

    variation = importlib.import_module("src.shared.python.swing_comparison.variation")
    spec_type = getattr(variation, "SwingVariationSpec", None)
    if spec_type is None:
        payload = {
            "arc_length_scale": 1.0,
            "shaft_model": "flexible",
            "target_chs_mph": None,
            "tempo_scale": None,
        } | changes
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return spec_type.model_validate(changes).content_sha256()


def test_wp1_spec_hash_binds_when_family_only_axes_are_default() -> None:
    row = entry("wp1", target_chs_mph=120.0)
    trace = bundle(
        "wp1",
        spec_hash=_wp1_spec_hash(target_chs_mph=120.0, arc_length_scale=1.0),
        arc_length_scale=1.0,
    )
    assert FamilyEntry(record=row.record, bundle=trace).bundle == trace
    with pytest.raises(ValueError, match="not bound"):
        FamilyEntry(
            record=row.record,
            bundle=bundle(
                "wp1",
                spec_hash=_wp1_spec_hash(target_chs_mph=121.0, arc_length_scale=1.0),
                arc_length_scale=1.0,
            ),
        )
    lagged = entry("lag", target_chs_mph=120.0, lag_delta_deg=5.0)
    with pytest.raises(ValueError, match="not bound"):
        FamilyEntry(
            record=lagged.record,
            bundle=bundle(
                "lag",
                spec_hash=_wp1_spec_hash(target_chs_mph=120.0, arc_length_scale=1.0),
                arc_length_scale=1.0,
            ),
        )


def test_library_record_exposes_requested_club_and_channel_quantity() -> None:
    item = entry("iron", club="7iron")
    assert item.record.requested_club == "7iron"
    assert item.matches(Selection(baseline_id="base", club="7iron"))
    assert not item.matches(Selection(baseline_id="base", club="driver"))
    view = compare_family((entry("base"), item), Selection(baseline_id="base"))
    channel = view.columns[0].channels[0]
    assert channel.quantity == channel.series.quantity
    assert view.columns[1].club == "7iron"
