"""Offline WP7 projection contracts using synthetic v2 rows."""

import ast
import inspect
import json
from pathlib import Path

import pytest

from src.shared.python.club_fitting.replay_sweep import ShaftFitRecord
from src.shared.python.clubfitting import flex_panel, readonly_flex_view
from src.shared.python.clubfitting.readonly_report_view import (
    ClubResponse,
    MetricBand,
    build_clubfitting_report_view,
)

pytestmark = pytest.mark.unit


def records(count: int = 4) -> list[ShaftFitRecord]:
    return [
        ShaftFitRecord.from_dict(
            {
                "schema_version": 2,
                "delivery_model": "replay",
                "setup": {
                    "neutral_loft_deg": 10.375,
                    "address_convention": "soled",
                    "adjustment": {
                        "mode": "sleeve",
                        "index": 1,
                        "positions_deg": [0, 60, 180],
                    },
                },
                "metrics": {
                    "flex": f"Shaft {i}",
                    "delivered_loft_deg": 12.12575 + i,
                    "impact_head_speed_mph": 101 + i,
                    "shot_carry_yd": 245 + i,
                },
                "parameters": {"flex_cpm": 275.0 - i},
                "strike": None,
                "torque_feasible": None,
                "rom_feasible": None,
            }
        )
        for i in range(count)
    ]


@pytest.mark.parametrize("count", [4, 7])
def test_exact_v2_values_and_sleeve_stamp(count: int) -> None:
    source = records(count)
    restored = [ShaftFitRecord.from_dict(json.loads(r.v2_json())) for r in source]
    view = readonly_flex_view.build_flex_view(restored)
    page = flex_panel.render_flex_panel(view)
    restored[0].metrics.clear()
    assert len(view.rows) == count
    for row, record in zip(view.rows, source, strict=True):
        assert row.delivered_loft_deg == record.metrics["delivered_loft_deg"]
        assert f"{row.delivered_loft_deg}°" in page
        assert row.label == record.metrics["flex"]
        assert row.cpm == record.parameters["flex_cpm"]
    for text in (
        "10.375°",
        "SleeveSetting",
        "Index 1",
        "60.0°",
        "soled",
        "replay",
        "Non-clinical",
    ):
        assert text in page


def test_synthetic_is_distinct_and_unrecorded_loft_stays_missing() -> None:
    payload = records()[0].model_dump()
    payload["setup"]["adjustment"] = {
        "mode": "synthetic_override",
        "loft_deg": 6.5,
        "face_angle_deg": -2.0,
    }
    payload["setup"]["address_convention"] = "square_face"
    payload["delivery_model"] = "adaptive"
    payload["metrics"] = {"flex": "<script>demo</script>", "loft_delta_deg": 2}
    view = readonly_flex_view.build_flex_view([ShaftFitRecord.from_dict(payload)])
    assert view.rows[0].delivered_loft_deg is None
    html = flex_panel.render_flex_panel(view)
    assert "<script" not in html and "&lt;script&gt;" in html
    for text in (
        "adaptive",
        "square_face",
        "SyntheticOverride",
        "10.375°",
        "6.5°",
        "-2.0°",
        "—",
    ):
        assert text in html


def test_shot_loft_alias_and_conflicting_or_nonnumeric_evidence() -> None:
    source = records()
    metrics = source[0].metrics
    metrics["shot_dynamic_loft_deg"] = metrics.pop("delivered_loft_deg")
    assert (
        readonly_flex_view.build_flex_view(source).rows[0].delivered_loft_deg
        == 12.12575
    )
    for value in (15, "12", 93):
        metrics["delivered_loft_deg"] = value
        with pytest.raises(ValueError, match="loft"):
            readonly_flex_view.build_flex_view(source)
    with pytest.raises(ValueError):
        readonly_flex_view.build_flex_view([])


def test_optional_wp7_evidence_preserves_ties_by_record_id() -> None:
    source = records(2)
    responses = [
        ClubResponse(
            2,
            f"Shaft {i}",
            "Example",
            "replay",
            True,
            {"shot_carry_yd": MetricBand(245 + i, 2)},
            1,
            True,
            "uncertainty_overlap",
        )
        for i in (1, 0)
    ]
    ranked = {"primary_metric": "shot_carry_yd"}
    view = readonly_flex_view.build_flex_view(source, responses=responses, **ranked)
    assert flex_panel.render_flex_panel(view).count("Tied (uncertainty overlap)") == 2
    for bad in (responses[:1], responses * 2):
        with pytest.raises(ValueError):
            readonly_flex_view.build_flex_view(source, responses=bad, **ranked)
    failed = source[0].model_dump()
    failed.update(peak_torque_nm=10.0, torque_limit_nm=9.0, torque_feasible=False)
    comparable = source[1].model_dump()
    comparable["torque_limit_nm"] = 9.0
    with pytest.raises(ValueError, match="feasibility"):
        readonly_flex_view.build_flex_view(
            [ShaftFitRecord.from_dict(failed), ShaftFitRecord.from_dict(comparable)],
            responses=responses,
            **ranked,
        )
    source[1].metrics["shot_carry_yd"] = 0
    with pytest.raises(ValueError, match="disagrees"):
        readonly_flex_view.build_flex_view(source, responses=responses, **ranked)


def _untied_responses(half_width: float, feasible: bool = True) -> list[ClubResponse]:
    return [
        ClubResponse(
            2,
            f"Shaft {i}",
            "Example",
            "replay",
            feasible,
            {"shot_carry_yd": MetricBand(245 + i, half_width)},
            2 - i,
            False,
            None,
        )
        for i in range(2)
    ]


@pytest.mark.parametrize(("half_width", "tied"), [(5, True), (0.1, False)])
def test_overlapping_bands_tie_like_the_swing_report(
    half_width: float, tied: bool
) -> None:
    responses = _untied_responses(half_width)
    report = build_clubfitting_report_view(responses, primary_metric="shot_carry_yd")
    view = readonly_flex_view.build_flex_view(
        records(2), responses=responses, primary_metric="shot_carry_yd"
    )
    assert {r.record_id: r.is_tied for r in report.rows} == {
        row.label: "Tied (uncertainty overlap)" in row.status for row in view.rows
    }
    assert all(("Tied" in row.status) is tied for row in view.rows)


def test_ranking_requires_the_primary_metric() -> None:
    with pytest.raises(ValueError, match="primary_metric"):
        readonly_flex_view.build_flex_view(records(2), responses=_untied_responses(1))


@pytest.mark.parametrize(
    ("torque", "rom", "response", "expected"),
    [
        (None, None, True, "Feasibility unknown"),
        (None, None, False, "Feasibility unknown"),
        (True, None, True, "Feasibility unknown"),
        (True, True, True, "Feasible"),
        (False, None, False, "Infeasible"),
    ],
)
def test_feasibility_is_shown_only_when_the_record_supports_it(
    torque: bool | None, rom: bool | None, response: bool, expected: str
) -> None:
    payload = records(1)[0].model_dump()
    if torque is not None:
        payload.update(
            peak_torque_nm=8.0 if torque else 10.0,
            torque_limit_nm=9.0,
            torque_feasible=torque,
        )
    if rom is not None:
        payload.update(rom_deg=80.0, rom_limit_deg=90.0, rom_feasible=rom)
    view = readonly_flex_view.build_flex_view(
        [ShaftFitRecord.from_dict(payload)],
        responses=_untied_responses(1, response)[:1],
        primary_metric="shot_carry_yd",
    )
    assert view.rows[0].status.split(" · ")[-1] == expected


def test_panel_only_imports_records_and_view_only_consumes_evidence() -> None:
    for module, allowed in (
        (flex_panel, {"readonly_flex_view"}),
        (
            readonly_flex_view,
            {"readonly_report_view", "replay_sweep", "record_comparison"},
        ),
    ):
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            if isinstance(node, ast.ImportFrom):
                path = node.module or ""
                assert not node.level
                if path.startswith("src."):
                    assert path.split(".")[-1] in allowed
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith("src.") for a in node.names)


def test_offline_export_preserves_the_source_and_requires_v2(tmp_path: Path) -> None:
    source = tmp_path / "records.json"
    output = tmp_path / "panel.html"
    source.write_text(json.dumps([row.model_dump() for row in records()]))
    flex_panel.main([str(source), str(output)])
    assert "12.12575°" in output.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        flex_panel.main([str(source), str(source)])
    source.write_text('[{"flex":"S", "impact_head_speed_mph":103}]')
    with pytest.raises(ValueError, match="v2"):
        flex_panel.main([str(source), str(output)])
