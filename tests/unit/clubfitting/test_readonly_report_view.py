"""Offline contract for the WP7 Swing Report."""

import ast
import json
from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from src.shared.python.clubfitting import readonly_report_view as report

pytestmark = pytest.mark.unit
KEY = "ball_speed_mps"


def record(name: str = "A", **changes: Any) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "record_id": name,
        "club_label": name,
        "delivery_model": "replay",
        "torque_rom_feasible": True,
        "metrics": {KEY: {"center": 72, "half_width": 1}},
        "rank": 1,
        "is_tied": False,
        "tie_reason": None,
    } | changes


def build(*records: Any) -> report.ClubfittingReportView:
    return report.build_clubfitting_report_view(records, primary_metric=KEY)


def test_snapshot() -> None:
    raw = record()
    snapshot = deepcopy(raw)
    view = build(raw)
    assert raw == snapshot
    assert isinstance(view.rows, tuple)
    row = view.rows[0]
    assert isinstance(row.metrics, MappingProxyType)
    with pytest.raises(FrozenInstanceError):
        view.has_overlapping_tie = True  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        row.club_label = "B"  # type: ignore[misc]
    with pytest.raises(TypeError):
        row.metrics[KEY] = row.primary_band  # type: ignore[index]
    data = view.to_dict()
    data["rows"][0]["metrics"].clear()
    raw["metrics"].clear()
    assert (
        json.loads(json.dumps(view.to_dict()))["rows"][0]["metrics"][KEY]["center"]
        == 72
    )


@pytest.mark.parametrize("speed", [70, 70.8, 65])
def test_report(speed: float) -> None:
    b = record(
        "B",
        rank=2,
        delivery_model="adaptive",
        torque_rom_feasible=False,
        metrics={KEY: report.MetricBand(speed, 1)},
    )
    view = build(report.ClubResponse(**b), record())
    assert [r.record_id for r in view.rows] == ["A", "B"]
    assert view.has_overlapping_tie is (speed >= 70)
    for row in view.rows:
        assert row.is_tied is view.has_overlapping_tie
        assert (row.tie_badge == report.TIE_BADGE_OVERLAP) is row.is_tied
        assert row.delivery_model in row.delivery_badge.lower()
        assert row.delivery_badge in view.html_fragment
    assert (report.TIE_BADGE_OVERLAP in view.html_fragment) is view.has_overlapping_tie
    assert "winner" not in view.html_fragment.lower()
    assert view.disclaimer == report.NON_CLINICAL_DISCLAIMER
    assert "Non-clinical" in view.disclaimer and view.disclaimer in view.html_fragment


def test_escaping() -> None:
    html = build(record('<script>x</script> " onerror=alert(2)')).html_fragment
    assert "&lt;script&gt;" in html and "&quot;" in html
    assert not any(s in html for s in ("<script>", "http://", "https://", "onerror="))


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("center", True, "INVALID_TYPE_BOOL"),
        ("half_width", True, "INVALID_TYPE_BOOL"),
        ("rank", True, "INVALID_TYPE_BOOL"),
        ("schema_version", True, "INVALID_TYPE_BOOL"),
        ("center", float("nan"), "NON_FINITE_METRIC"),
        ("center", float("inf"), "NON_FINITE_METRIC"),
        ("center", float("-inf"), "NON_FINITE_METRIC"),
        ("center", "72", "NON_FINITE_METRIC"),
        ("center", 10**400, "NON_FINITE_METRIC"),
        ("half_width", -1, "NEGATIVE_HALF_WIDTH"),
        ("delivery_model", "bad", "UNKNOWN_ENUM_VALUE"),
        ("tie_reason", "bad", "UNKNOWN_ENUM_VALUE"),
        ("record_id", " ", "EMPTY_OR_MISSING_FIELD"),
        ("club_label", "javascript:x", "UNSAFE_URI_SCHEME"),
        ("schema_version", 1, "INVALID_SCHEMA_OR_RANK"),
        ("rank", 0, "INVALID_SCHEMA_OR_RANK"),
        ("is_tied", 1, "INVALID_BOOL_FIELD"),
        ("tie_reason", "identical_score", "INCONSISTENT_TIE_STATE"),
    ],
)
def test_invalid(field: str, value: Any, code: str) -> None:
    raw = record()
    target = raw["metrics"][KEY] if field in {"center", "half_width"} else raw
    target[field] = value
    with pytest.raises(report.ClubfittingViewError) as exc:
        build(raw)
    assert exc.value.code == code


def test_graph() -> None:
    with pytest.raises(report.ClubfittingViewError):
        build()
    cycle: list[Any] = []
    report.validate_payload_graph([cycle, cycle])
    cycle.append(cycle)
    deep: Any = {}
    for _ in range(25):
        deep = [deep]
    for payload in (cycle, deep):
        with pytest.raises(report.ClubfittingViewError) as exc:
            report.validate_payload_graph(payload)
        assert exc.value.code == "PAYLOAD_DEPTH_OR_CYCLE"


def test_imports() -> None:
    allowed = [
        "__future__",
        "collections",
        "dataclasses",
        "html",
        "logging",
        "math",
        "types",
        "typing",
    ]
    for node in ast.walk(ast.parse(Path(report.__file__).read_text("utf-8"))):
        assert not isinstance(node, ast.Assert)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print"
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] in allowed for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert not node.level and (node.module or "").split(".")[0] in allowed


def test_public_docstrings() -> None:
    tree = ast.parse(Path(report.__file__).read_text("utf-8"))
    missing = [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and not node.name.startswith("_")
        and not ast.get_docstring(node)
    ]
    assert missing == []


def candidate(
    name: str, rank: int, speed: float, width: float = 1, **kw: Any
) -> dict[str, Any]:
    return record(name, rank=rank, metrics={KEY: report.MetricBand(speed, width)}, **kw)


def test_overlap_below_first_place_and_inclusive_endpoints() -> None:
    view = build(
        candidate("C", 3, 60.5),
        candidate("A", 1, 80),
        candidate("D", 4, 58),
        candidate("B", 2, 60),
    )
    assert view.has_overlapping_tie
    assert [r.is_tied for r in view.rows] == [False, True, True, True]
    assert view.html_fragment.count(report.TIE_BADGE_OVERLAP) == 3
    assert [r["tie_reason"] for r in view.to_dict()["rows"]] == [
        None,
        "uncertainty_overlap",
        "uncertainty_overlap",
        "uncertainty_overlap",
    ]


def test_long_interval_reaches_past_nested_neighbors() -> None:
    view = build(
        candidate("A", 1, 90),
        candidate("B", 2, 40, 20),
        candidate("C", 3, 30),
        candidate("D", 4, 55),
        candidate("E", 5, 62),
    )
    assert [row.is_tied for row in view.rows] == [False, True, True, True, False]


@pytest.mark.parametrize(
    ("reason", "badge"),
    [("n12_rank_flip", "N=12 Rank Flip"), ("identical_score", "Identical Score")],
)
def test_supplied_reason_survives_overlap_and_json(reason: str, badge: str) -> None:
    view = build(
        *(record(name, is_tied=True, tie_reason=reason) for name in ("A", "B"))
    )
    assert all(row["tie_reason"] == reason for row in view.to_dict()["rows"])
    assert view.html_fragment.count(badge) == 2
    assert all(badge in (row.tie_badge or "") for row in view.rows)


def test_shared_rank_without_overlapping_bands() -> None:
    view = build(candidate("A", 1, 90), candidate("B", 1, 60))
    assert not view.has_overlapping_tie
    assert all(r.is_tied for r in view.rows)
    assert "Untied" not in view.html_fragment
    assert view.html_fragment.count("Shared Rank") == 2


def test_display_rounds_only_html_and_never_invents_units() -> None:
    raw = candidate("A", 1, 72.123456789012, 0.1 + 0.2)
    view = build(raw)
    assert "72.1235 ± 0.3 m/s" in view.html_fragment
    assert view.to_dict()["rows"][0]["primary_band"]["center"] == 72.123456789012
    unknown = record(metrics={"speed": report.MetricBand(3, 1)})
    snapshot = report.build_clubfitting_report_view([unknown], primary_metric="speed")
    assert "Unit Unspecified" in snapshot.html_fragment


def test_overflowing_interval_is_refused() -> None:
    with pytest.raises(report.ClubfittingViewError) as exc:
        build(candidate("A", 1, 1e308, 1e308))
    assert exc.value.code == "NON_FINITE_METRIC"


def test_clubfitting_handler_delegates_only_to_snapshot_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock
    from src.api.routes import swing_report as routes

    builder = Mock()
    builder.return_value.to_dict.return_value = {"rows": []}
    monkeypatch.setattr(routes, "build_clubfitting_report_view", builder)
    request = routes.ClubfittingViewRequest(responses=[record()], primary_metric=KEY)
    assert routes.read_clubfitting_view(request) == {"rows": []}
    builder.assert_called_once_with(request.responses, primary_metric=KEY)
    builder.side_effect = report.ClubfittingViewError(
        "Invalid nesting", code="PAYLOAD_DEPTH_OR_CYCLE"
    )
    with pytest.raises(routes.HTTPException) as exc:
        routes.read_clubfitting_view(request)
    assert exc.value.status_code == 422
    detail: Any = exc.value.detail
    assert detail == {"code": "PAYLOAD_DEPTH_OR_CYCLE", "message": "Invalid nesting"}


@pytest.mark.parametrize(
    "changes",
    [
        {"primary_metric": True},
        {"responses": []},
        {"responses": [False]},
        {"path": "local"},
    ],
)
def test_request_requires_inline_records(changes: dict[str, Any]) -> None:
    from pydantic import ValidationError

    from src.api.models.swing_report import ClubfittingViewRequest

    payload = {"primary_metric": KEY, "responses": [record()]} | changes
    with pytest.raises(ValidationError):
        ClubfittingViewRequest.model_validate(payload)
