"""Wire contract regressions for #17860 Gate 0."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.shared.python.swing_comparison.variation import (
    SwingVariationBundle,
    ValidityStatus,
)


pytestmark = pytest.mark.unit


@pytest.fixture
def payload() -> dict[str, Any]:
    fixture = Path(__file__).with_name("fixtures") / "variation_v1.json"
    return json.loads(fixture.read_text(encoding="utf-8"))


def parse(data: dict[str, Any]) -> SwingVariationBundle:
    return SwingVariationBundle.model_validate_json(json.dumps(data))


def test_golden_preview(payload: dict[str, Any]) -> None:
    bundle = parse(payload)
    assert bundle.validity is ValidityStatus.KINEMATIC_PREVIEW_ONLY
    assert json.loads(bundle.model_dump_json()) == payload
    assert bundle.impact_index is not None
    assert bundle.samples[bundle.impact_index].phase == 0.8
    with pytest.raises(ValidationError):
        bundle.samples[0].phase = 1


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("schema_version", "2.0"),
        ("shaft_model", "rigid"),
        ("shaft_model_id", " "),
        ("spec_hash", "x" * 64),
        ("validity", "verified"),
        ("source", "unknown"),
        ("arc_length_scale", 0),
        ("target_chs_mph", 125),
        ("achieved_chs_mph", 125),
        ("top_index", 0),
        ("impact_index", 1),
        ("impact_index", 4),
        ("failure_reason", "unstable"),
    ],
)
def test_reject_bad_metadata(payload: dict[str, Any], key: str, value: object) -> None:
    payload[key] = value
    with pytest.raises(ValidationError):
        parse(payload)


@pytest.mark.parametrize(
    ("index", "key", "value"),
    [
        (0, "phase", 0.1),
        (3, "phase", 0.99),
        (2, "time_s", 0.7),
        (2, "phase", 0.4),
        (2, "body_q", [1]),
        (2, "body_q", [1, float("inf")]),
        (2, "shaft_q", [0]),
    ],
)
def test_reject_invalid_samples(
    payload: dict[str, Any], index: int, key: str, value: object
) -> None:
    payload["samples"][index][key] = value
    with pytest.raises(ValidationError):
        parse(payload)


def test_failure_requires_reason_and_no_solution(payload: dict[str, Any]) -> None:
    payload.update(
        validity="solver_failed", samples=[], top_index=None, impact_index=None
    )
    with pytest.raises(ValidationError):
        parse(payload)
    payload["failure_reason"] = "missed impact"
    assert parse(payload).samples == ()
    payload["achieved_chs_mph"] = 125
    with pytest.raises(ValidationError):
        parse(payload)


@pytest.mark.parametrize("status", ["dynamically_consistent", "model_dependent"])
def test_solved_requires_complete_shaft_history(
    payload: dict[str, Any], status: str
) -> None:
    payload.update(source="solver", validity=status, achieved_chs_mph=124.98)
    for sample in payload["samples"]:
        sample["shaft_q"] = [0.02]
    assert parse(payload).achieved_chs_mph == 124.98
    payload["samples"][1]["shaft_q"] = None
    with pytest.raises(ValidationError):
        parse(payload)


def test_failed_solve_cannot_retain_trajectory(payload: dict[str, Any]) -> None:
    payload.update(validity="solver_failed", failure_reason="unstable")
    with pytest.raises(ValidationError):
        parse(payload)


def test_loads_are_optional_but_must_align(payload: dict[str, Any]) -> None:
    payload.update(
        source="solver", validity="dynamically_consistent", achieved_chs_mph=125
    )
    for sample in payload["samples"]:
        sample.update(shaft_q=[0.1], loads={"joint_torques_nm": [5, 6]})
    assert parse(payload).samples[0].loads is not None
    payload["samples"][1]["loads"] = None
    with pytest.raises(ValidationError):
        parse(payload)
