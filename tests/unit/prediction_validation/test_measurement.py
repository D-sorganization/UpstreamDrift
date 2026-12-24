"""Outcome measurements and measured changes (epic #17175)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.measurement import (
    MeasuredChange,
    OutcomeMeasurement,
    measured_change,
    measurement_set_digest,
)

pytestmark = pytest.mark.unit


def shot(measurement_id: str = "m1", **changes: Any) -> OutcomeMeasurement:
    """Return a calibration club-speed shot with ``changes`` applied."""
    fields: dict[str, Any] = {
        "measurement_id": measurement_id,
        "subject_id": "S01",
        "condition_id": "stock",
        "quantity": "club_speed",
        "value": 45.0,
        "unit": "m/s",
        "split_role": "calibration",
        "source_sha256": "cd" * 32,
        "dataset_id": "synthetic",
        "rights_status": "synthetic",
    }
    return OutcomeMeasurement(**(fields | changes))


def side(prefix: str, values: list[float], **changes: Any) -> list[OutcomeMeasurement]:
    """Return one shot per value."""
    return [shot(f"{prefix}{i}", value=v, **changes) for i, v in enumerate(values)]


BASELINE = side("a", [44.0, 46.0])
STIFF = side("b", [45.0, 46.0, 50.0], condition_id="stiff")


def test_round_trips() -> None:
    record = shot()
    assert OutcomeMeasurement.from_dict(json.loads(json.dumps(record.to_dict()))) == (
        record
    )
    result = measured_change(BASELINE, STIFF)
    assert MeasuredChange.from_dict(json.loads(json.dumps(result.to_dict()))) == result


@pytest.mark.parametrize(
    "changes",
    [
        {"value": math.nan},
        {"value": "45"},
        {"unit": "mph"},
        {"quantity": "wrist_torque"},
        {"split_role": "test"},
        {"source_sha256": "0" * 64},
        {"subject_id": ""},
        {"rights_status": ""},
    ],
)
def test_invalid_measurements_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        shot(**changes)


def test_measured_change_matches_hand_calculation() -> None:
    result = measured_change(BASELINE, STIFF)
    # Means 45 and 47; sample variances 2 and 7.
    assert result.change == pytest.approx(2.0)
    assert result.standard_error == pytest.approx(math.sqrt(2 / 2 + 7 / 3))
    assert (result.n_baseline, result.n_intervention) == (2, 3)
    assert result.unit_id == "S01:stock->stiff"
    assert result.split_role == "calibration"


def test_unit_id_is_shared_by_quantities_and_unambiguous() -> None:
    speed = measured_change(BASELINE, STIFF)
    ball = measured_change(
        side("a", [60.0, 61.0], quantity="ball_speed"),
        side("b", [62.0, 63.0], quantity="ball_speed", condition_id="stiff"),
    )
    assert ball.unit_id == speed.unit_id
    first = measured_change(
        side("a", [1.0, 2.0], subject_id="A:B", condition_id="C"),
        side("b", [1.0, 2.0], subject_id="A:B", condition_id="D"),
    )
    second = measured_change(
        side("a", [1.0, 2.0], subject_id="A", condition_id="B:C"),
        side("b", [1.0, 2.0], subject_id="A", condition_id="D"),
    )
    assert first.unit_id != second.unit_id


@pytest.mark.parametrize(
    ("baseline", "intervention"),
    [
        (BASELINE[:1], STIFF),
        (BASELINE, STIFF[:1]),
        ([], STIFF),
        (BASELINE, side("b", [1.0, 2.0], condition_id="stiff", subject_id="S02")),
        (BASELINE, side("b", [1.0, 2.0], condition_id="stiff", quantity="ball_speed")),
        (BASELINE, side("b", [1.0, 2.0], condition_id="stiff", split_role="held_out")),
        (BASELINE, side("b", [1.0, 2.0])),
        ([*BASELINE, shot("a9", condition_id="other")], STIFF),
        ([BASELINE[0], BASELINE[0]], STIFF),
    ],
)
def test_measured_change_refuses(
    baseline: list[OutcomeMeasurement], intervention: list[OutcomeMeasurement]
) -> None:
    with pytest.raises(ContractError):
        measured_change(baseline, intervention)


@pytest.mark.parametrize("name", ["dataset_id", "rights_status"])
def test_two_sources_are_never_differenced(name: str) -> None:
    # Review finding 13: a generated baseline against a measured change.
    other = side("b", [45.0, 46.0], condition_id="stiff", **{name: "elsewhere"})
    with pytest.raises(ContractError, match=name):
        measured_change(BASELINE, other)


def test_measured_change_carries_its_source() -> None:
    result = measured_change(BASELINE, STIFF)
    assert (result.dataset_id, result.rights_status) == ("synthetic", "synthetic")


def test_set_digest_ignores_order_but_not_content() -> None:
    digest = measurement_set_digest(STIFF)
    assert measurement_set_digest(reversed(STIFF)) == digest
    assert measurement_set_digest(STIFF[:2]) != digest
    moved = side("b", [45.0, 46.0, 50.1], condition_id="stiff")
    assert measurement_set_digest(moved) != digest


def test_set_digest_refuses_empty_and_repeated_measurements() -> None:
    with pytest.raises(ContractError):
        measurement_set_digest([])
    with pytest.raises(ContractError):
        measurement_set_digest([shot(), shot(value=46.0)])


DESIGN = {"block_id": "b1", "epoch_id": "e1", "instrument_id": "monitor"}


def test_design_fields_are_optional_and_leave_old_digests_alone() -> None:
    old = shot()
    assert set(old.to_dict()).isdisjoint(DESIGN)
    assert OutcomeMeasurement.from_dict(old.to_dict()) == old
    new = shot(**DESIGN)
    assert DESIGN.items() <= new.to_dict().items()
    assert OutcomeMeasurement.from_dict(new.to_dict()) == new
    assert new.digest() != old.digest()
    with pytest.raises(ContractError):
        shot(block_id=" ")


def test_a_change_is_formed_inside_one_block_epoch_and_instrument() -> None:
    before = side("a", [44.0, 46.0], **DESIGN)
    after = side("b", [45.0, 47.0], condition_id="stiff", **DESIGN)
    change = measured_change(before, after)
    assert change.block_id == "b1"
    assert change.unit_id.endswith("@b1")
    assert measured_change(BASELINE, STIFF).block_id is None
    for name in DESIGN:
        moved = side("b", [45.0, 47.0], condition_id="stiff", **(DESIGN | {name: "x"}))
        with pytest.raises(ContractError, match=f"mix {name}"):
            measured_change(before, moved)
        with pytest.raises(ContractError, match="mix"):
            measured_change(before, STIFF)
