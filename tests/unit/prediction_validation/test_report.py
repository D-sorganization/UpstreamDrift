"""Rendered scorecards state every gate, or only the reasons (epic #17175)."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from src.shared.python.prediction_validation.report import (
    render_scorecard_json,
    render_scorecard_markdown,
)
from src.shared.python.prediction_validation.scorecard import Scorecard

from tests.unit.prediction_validation.paired_study_fixtures import paired_card
from tests.unit.prediction_validation.scoring_fixtures import (
    card,
    registration,
    synthetic,
    units,
)

pytestmark = pytest.mark.unit

GATE_NAMES = (
    "Min Units",
    "Min Clusters",
    "Accuracy",
    "Beats No Change",
    "Beats Kinematic Regression",
    "Beats Doubled Prediction",
    "Interval Coverage",
    "Interval Sharpness",
)


@pytest.mark.usefixtures("forged_plant_ledger")
def test_passed_report() -> None:
    text = render_scorecard_markdown(card())
    assert "Overall verdict: **passed**." in text
    assert "## Club Speed" in text
    for name in GATE_NAMES:
        assert re.search(rf"^\| {name} \| .* \| pass \|", text, re.MULTILINE)
    # 1.5 times 0.5 * sqrt(2/10) = 0.3354.
    assert "| Accuracy | at most 0.3354 m/s |" in text
    assert "| at least 20 units | 40 units |" in text
    assert "| Interval Sharpness | at most 3 times |" in text
    assert ", 95% interval " in text
    assert "| Datasets | fixture_study |" in text
    assert "stays **experimental**" in text
    promoting = render_scorecard_markdown(paired_card())
    assert "eligible for the tier **validated**" in promoting
    assert "Synthetic data" not in text
    assert "FAIL" not in text


def test_failed_report_keeps_numbers() -> None:
    scorecard = card(units=units(offset=1.0))
    text = render_scorecard_markdown(scorecard)
    metrics = scorecard.quantities[0].metrics
    assert metrics is not None
    assert "Overall verdict: **failed**." in text
    assert re.search(r"^\| Accuracy \| .* \| FAIL \|", text, re.MULTILINE)
    assert f"{metrics.rmse:.4g} m/s" in text
    assert "stays **experimental** because" in text
    assert "the overall verdict is failed, not passed" in text


def test_blocked_report_has_only_reasons() -> None:
    scorecard = card(further_blockers=("finding GF | open",))
    text = render_scorecard_markdown(scorecard)
    assert "No number is reported." in text
    assert "finding GF \\| open" in text
    for absent in ("Club Speed", "Accuracy", "m/s", "Measured"):
        assert absent not in text


def test_synthetic_report_is_labelled_before_any_result() -> None:
    draft = registration(signed=False)
    changes: dict[str, Any]
    for changes in ({}, {"units": ()}):
        run = synthetic(preregistration=draft, **changes)
        text = render_scorecard_markdown(card(**run))
        assert "supports no claim" in text
        assert text.index("**Synthetic data.**") < text.index("Overall verdict")
        assert "stays **experimental**" in text


def test_insufficient_report_states_counts() -> None:
    text = render_scorecard_markdown(card(units=units(n_units=5)))
    assert "**insufficient_data** (5 units in 5 clusters)" in text
    assert "too little data" in text
    assert "Root-Mean-Square" not in text


@pytest.mark.parametrize("changes", [{}, {"units": ()}])
def test_json_report_is_canonical(changes: dict[str, Any]) -> None:
    scorecard = card(**changes)
    text = render_scorecard_json(scorecard)
    document = json.loads(text)
    assert text == json.dumps(document, sort_keys=True, indent=2) + "\n"
    assert Scorecard.from_dict(document) == scorecard


def test_headings_are_title_case() -> None:
    text = render_scorecard_markdown(card())
    headings = re.findall(r"^#+ (.+)$", text, re.MULTILINE)
    assert headings
    assert all(word[0].isupper() for line in headings for word in line.split())
