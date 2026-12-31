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
