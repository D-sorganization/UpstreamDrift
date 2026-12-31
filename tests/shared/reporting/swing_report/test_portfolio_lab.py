"""The What-If lab tiles and dispersion data (#17826), synthetic only."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
from typing import Any

import pytest

from src.shared.python.reporting.swing_report.capture_report import capture_report
from src.shared.python.reporting.swing_report.portfolio import (
    build_portfolio,
    render_portfolio,
)
from tests.shared.reporting.swing_report import _synthetic_swing as syn

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

SHOTS = [
    {"carry_m": 200.0, "lateral_m": -6.0},
    {"carry_m": 210.0, "lateral_m": 0.0},
    {"carry_m": 215.0, "lateral_m": 6.0},
    {"carry_m": 205.0, "lateral_m": 0.0},
]


def _labs() -> list[dict[str, Any]]:
    return [
        {
            "id": "ball-flight",
            "kind": "ball_flight_dispersion",
            "title": "Ball-Flight Dispersion",
            "based_on": "swing-1",
            "shots": deepcopy(SHOTS),
        },
        {
            "id": "grip-stance",
            "kind": "grip_stance_sensitivity",
            "title": "Grip/Stance Sensitivity",
            "based_on": "swing-1",
            "scenarios": [
                {
                    "id": "stronger-grip",
                    "label": "Stronger grip",
                    "grip_change_deg": 4.0,
                    "stance_width_m": 0.55,
                    "outcomes": [
                        {
                            "name": "carry_m",
                            "value": -2.0,
                            "units": "m",
                            "estimate": True,
                        }
                    ],
                }
            ],
        },
    ]


@pytest.fixture(scope="module")
def swing() -> dict[str, Any]:
    return capture_report(syn.make_capture(shaft=syn.SHAFT), label="Before")


@pytest.fixture
def doc(swing: dict[str, Any]) -> dict[str, Any]:
    portfolio = syn.portfolio(swing, syn.averaged_reference())
    portfolio["labs"] = _labs()
    return deepcopy(portfolio)


def test_labs_are_simulated_and_summarise_the_supplied_shots(
    doc: dict[str, Any],
) -> None:
    page = build_portfolio(doc)
    json.dumps(page, allow_nan=False)
    ball_flight, grip = page["labs"]
    assert ball_flight["provenance"] == "simulated"
    assert ball_flight["based_on"] == {"id": "swing-1", "label": "Before"}
    assert ball_flight["shots"] == SHOTS
    summary = ball_flight["summary"]
    assert summary["count"] == 4
    assert summary["mean_carry_m"] == pytest.approx(
        statistics.mean(s["carry_m"] for s in SHOTS)
    )
    assert summary["mean_lateral_m"] == pytest.approx(
        statistics.mean(s["lateral_m"] for s in SHOTS)
    )
    assert summary["sd_carry_m"] == pytest.approx(
        statistics.stdev([s["carry_m"] for s in SHOTS]), rel=1e-9
    )
    assert summary["sd_lateral_m"] == pytest.approx(
        statistics.stdev([s["lateral_m"] for s in SHOTS]), rel=1e-9
    )
    assert summary["coverage"] == 0.95
    assert summary["ellipse"]["semi_major_m"] >= summary["ellipse"]["semi_minor_m"] > 0
    assert grip["provenance"] == "simulated"
    assert grip["scenarios"][0]["outcomes"][0]["estimate"] is True


def test_a_portfolio_without_labs_has_none(doc: dict[str, Any]) -> None:
    del doc["labs"]
    assert build_portfolio(doc)["labs"] == []


def _set(labs: list[dict[str, Any]], path: tuple[Any, ...], value: Any) -> None:
    target: Any = labs
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("labs",), {}),
        ((0, "kind"), "weather"),
        ((0, "id"), "Ball Flight"),
        ((0, "based_on"), "swing-9"),
        ((0, "based_on"), "swing-2"),  # an averaged reference, not a swing
        ((0, "extra"), 1),
        ((0, "shots"), SHOTS[:2]),
        ((0, "shots", 0, "carry_m"), True),
        ((0, "shots", 0, "carry_m"), float("nan")),
        ((0, "shots", 0, "carry_m"), float("inf")),
        ((0, "shots", 0, "carry_m"), -1.0),
        ((0, "shots", 0, "lateral_m"), "left"),
        ((0, "shots", 0, "extra"), 1),
        ((1, "scenarios"), []),
        ((1, "scenarios", 0, "stance_width_m"), 0.0),
        ((1, "scenarios", 0, "grip_change_deg"), float("nan")),
        ((1, "scenarios", 0, "outcomes"), []),
        ((1, "scenarios", 0, "outcomes", 0, "estimate"), False),
        ((1, "scenarios", 0, "outcomes", 0, "value"), True),
        ((1, "scenarios", 0, "outcomes", 0, "extra"), 1),
    ],
)
def test_malformed_labs_are_refused(
    doc: dict[str, Any], path: tuple[Any, ...], value: Any
) -> None:
    _set(doc, ("labs",) + path if path[0] != "labs" else path, value)
    with pytest.raises(ValueError, match="lab"):
        build_portfolio(doc)


def test_lab_ids_and_kinds_are_unique(doc: dict[str, Any]) -> None:
    doc["labs"].append({**doc["labs"][0], "based_on": "swing-1"})
    with pytest.raises(ValueError, match="lab"):
        build_portfolio(doc)
    doc["labs"][2] = {**doc["labs"][0], "id": "another-ball-flight"}
    with pytest.raises(ValueError, match="lab"):
        build_portfolio(doc)


def test_rendered_page_carries_the_lab_views(doc: dict[str, Any]) -> None:
    html = render_portfolio(build_portfolio(doc))
    assert "Ball-Flight Dispersion" in html
    assert "Grip/Stance Sensitivity" in html
    assert "@@" not in html


def test_joined_script_is_valid_javascript_with_labs(
    tmp_path: Path, doc: dict[str, Any]
) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node")
    html = render_portfolio(build_portfolio(doc))
    script = re.search(r'<script type="module">(.*?)</script>', html, re.DOTALL)
    assert script is not None
    path = tmp_path / "page.mjs"
    path.write_text(script[1], encoding="utf-8")
    subprocess.run([node, "--check", str(path)], check=True, timeout=30)


def test_lab_script_is_self_contained(doc: dict[str, Any]) -> None:
    html = render_portfolio(build_portfolio(doc))
    script = re.search(r'<script type="module">(.*?)</script>', html, re.DOTALL)
    assert script is not None
    assert not re.search(r"^import .*from '\./portfolio_", script[1], re.MULTILINE)
