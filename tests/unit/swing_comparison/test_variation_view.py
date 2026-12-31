"""Headless comparison view model for swing variations (#17879)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.shared.python.swing_comparison.variation import (
    SwingVariationBundle,
    SwingVariationSet,
)
from src.shared.python.swing_comparison.variation_view import (
    FAILED_PLACEHOLDER,
    FIXTURE_WATERMARK,
    build_comparison_view,
)

pytestmark = pytest.mark.unit


def bundle(
    bundle_id: str,
    scale: float = 1.0,
    *,
    sample_fields: dict[str, Any] | None = None,
    **changes: Any,
) -> SwingVariationBundle:
    """Synthetic solved bundle; torques and shaft states grow with ``scale``."""
    samples = [
        {
            "time_s": time / scale,
            "phase": phase,
            "body_q": [0.0, 0.0],
            "shaft_q": [bend * scale],
            "loads": {"joint_torques_nm": [torque * scale**2, 0.0]},
            **(sample_fields or {}),
        }
        for time, phase, bend, torque in (
            (0.0, 0.0, 0.0, 1.0),
            (0.8, 0.5, -0.1, -20.0),
            (1.0, 0.8, 0.05, 10.0),
            (1.2, 1.0, 0.0, 2.0),
        )
    ]
    data: dict[str, Any] = {
        "schema_version": "1.0",
        "bundle_id": bundle_id,
        "baseline_id": "base",
        "shaft_model": "flexible",
        "shaft_model_id": "shaft-x",
        "spec_hash": "a" * 64,
        "source": "solver",
        "validity": "model_dependent",
        "arc_length_scale": 1.0,
        "achieved_chs_mph": 100.0 * scale,
        "failure_reason": None,
        "samples": samples,
        "top_index": 1,
        "impact_index": 2,
    }
    data.update(changes)
    return SwingVariationBundle.model_validate_json(json.dumps(data))


def failed(bundle_id: str) -> SwingVariationBundle:
    return bundle(
        bundle_id,
        validity="solver_failed",
        failure_reason="unbracketed target",
        achieved_chs_mph=None,
        samples=[],
        top_index=None,
        impact_index=None,
    )


def view_of(*bundles: SwingVariationBundle, **kwargs: Any):
    group = SwingVariationSet(schema_version="1.0", baseline_id="base", bundles=bundles)
    return build_comparison_view(group, baseline_bundle_id="base-run", **kwargs)


def cell(view, quantity: str, bundle_id: str):
    row = next(row for row in view.ratio_rows if row.quantity == quantity)
    return next(item for item in row.cells if item.bundle_id == bundle_id)


def test_ratios_against_baseline_with_near_zero_denominator() -> None:
    view = view_of(bundle("base-run"), bundle("fast", 1.25))

    assert cell(view, "clubhead_speed_mph", "fast").ratio == pytest.approx(1.25)
    assert cell(view, "peak_joint_torque_nm[0]", "fast").value == pytest.approx(31.25)
    assert cell(view, "peak_joint_torque_nm[0]", "fast").ratio == pytest.approx(1.5625)
    assert cell(view, "peak_shaft_q[0]", "fast").ratio == pytest.approx(1.25)
    assert cell(view, "peak_joint_torque_nm[1]", "fast").ratio_text == "n/a"


def test_prediction_and_deviation_only_for_same_path_variants() -> None:
    key = ("fast", "peak_joint_torque_nm[0]")
    view = view_of(bundle("base-run"), bundle("fast", 1.25), predictions={key: 1.5})

    item = cell(view, key[1], "fast")
    assert item.predicted_ratio == 1.5
    assert item.deviation == pytest.approx(0.0625)

    longer = bundle("fast", 1.25, arc_length_scale=1.12)
    with pytest.raises(ValueError, match="arc"):
        view_of(bundle("base-run"), longer, predictions={key: 1.5})
    with pytest.raises(ValueError, match="Unknown prediction"):
        view_of(bundle("base-run"), predictions={key: 1.5})


@pytest.mark.parametrize(
    "value", [True, "1.5", None, float("nan"), float("inf"), 10**400, 0.0, -1.5]
)
def test_rejects_predictions_that_are_not_finite_positive_numbers(value: Any) -> None:
    key = ("fast", "peak_joint_torque_nm[0]")
    with pytest.raises(ValueError, match="finite positive"):
        view_of(bundle("base-run"), bundle("fast", 1.25), predictions={key: value})


def test_failed_solve_shows_placeholder_and_no_data() -> None:
    view = view_of(bundle("base-run"), failed("broken"))

    column = view.columns[1]
    assert column.badge == "solver_failed"
    assert column.placeholder == f"{FAILED_PLACEHOLDER}: unbracketed target"
    assert cell(view, "clubhead_speed_mph", "broken").value is None
    assert cell(view, "clubhead_speed_mph", "broken").ratio_text == "n/a"
    assert all(item.bundle_id != "broken" for item in view.overlay("phase"))


def test_overlays_toggle_phase_and_time_with_event_markers() -> None:
    view = view_of(bundle("base-run"), bundle("fast", 1.25))

    by_phase = [s for s in view.overlay("phase") if s.bundle_id == "fast"]
    assert [s.quantity for s in by_phase] == [
        "joint_torque_nm[0]",
        "joint_torque_nm[1]",
        "shaft_q[0]",
    ]
    assert by_phase[0].x == (0.0, 0.5, 0.8, 1.0)
    assert (by_phase[0].top_x, by_phase[0].impact_x) == (0.5, 0.8)
    by_time = [s for s in view.overlay("time") if s.bundle_id == "fast"]
    assert by_time[0].impact_x == pytest.approx(0.8)
    assert view.y_limits("joint_torque_nm[0]") == pytest.approx((-31.25, 15.625))
    with pytest.raises(ValueError, match="axis"):
        view.overlay("frame")


def test_fixture_watermark_and_basis_labels() -> None:
    assert view_of(bundle("base-run")).watermark is None
    view = view_of(bundle("base-run"), bundle("demo", source="fixture"))

    assert view.watermark == FIXTURE_WATERMARK
    assert "grip-center" in view.arc_basis
    assert "impact" in view.speed_basis


def test_rejects_missing_baseline_and_incomparable_shaft() -> None:
    with pytest.raises(ValueError, match="baseline_bundle_id"):
        view_of(bundle("other"))
    with pytest.raises(ValueError, match="shaft"):
        view_of(bundle("base-run"), bundle("stiff", shaft_model_id="shaft-s"))


@pytest.mark.parametrize(
    "fields",
    [
        {"body_q": [0.0]},
        {"shaft_q": [0.0, 0.1]},
        {"loads": {"joint_torques_nm": [4.0]}},
    ],
)
def test_failed_baseline_cannot_hide_incompatible_solved_channels(
    fields: dict[str, Any],
) -> None:
    baseline = failed("base-run")
    solved = bundle("solved")
    other = bundle("other", sample_fields=fields)
    for members in ((baseline, solved, other), (other, baseline, solved)):
        with pytest.raises(ValueError, match="channel sizes"):
            view_of(*members)


def test_absent_loads_do_not_hide_incompatible_torque_widths() -> None:
    baseline = bundle("base-run", sample_fields={"loads": None})
    other = bundle("other", sample_fields={"loads": {"joint_torques_nm": [4.0]}})
    with pytest.raises(ValueError, match="channel sizes"):
        view_of(baseline, bundle("solved"), other)


def test_preview_allows_compatible_solved_overlays_without_inventing_ratios() -> None:
    preview = bundle(
        "base-run",
        validity="kinematic_preview_only",
        achieved_chs_mph=None,
        sample_fields={"loads": None, "shaft_q": None},
    )
    view = view_of(preview, bundle("a"), failed("broken"), bundle("b", 1.25))
    assert [
        s.bundle_id for s in view.overlay("time") if s.quantity == "shaft_q[0]"
    ] == [
        "a",
        "b",
    ]
    assert cell(view, "peak_shaft_q[0]", "b").ratio_text == "n/a"
    assert cell(view, "peak_joint_torque_nm[0]", "a").ratio_text == "n/a"
    assert view.y_limits("joint_torque_nm[0]") == pytest.approx((-31.25, 15.625))
