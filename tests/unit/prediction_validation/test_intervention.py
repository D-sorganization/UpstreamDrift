"""Intervention spec rules (epic #17175)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.intervention import InterventionSpec

pytestmark = pytest.mark.unit


def spec(**changes: Any) -> InterventionSpec:
    """Return a shaft-swap spec with ``changes`` applied."""
    fields: dict[str, Any] = {
        "intervention_id": "shaft-swap-1",
        "kind": "shaft_swap",
        "description": "Stiffer shaft of the same mass",
        "baseline_condition": {"stiffness_scale": 1.0, "mass_kg": 0.06},
        "intervention_condition": {"mass_kg": 0.06, "stiffness_scale": 1.2},
        "adaptation_assumption": "fixed_hand_motion",
    }
    return InterventionSpec(**(fields | changes))


def test_round_trip_and_changed_parameters() -> None:
    original = spec()
    document = json.loads(json.dumps(original.to_dict()))
    assert document["schema"] == "ud-intervention-spec/v1"
    restored = InterventionSpec.from_dict(document)
    assert restored == original
    assert hash(restored) == hash(original)
    assert restored.digest() == original.digest()
    assert original.changed_parameters() == {"stiffness_scale": (1.0, 1.2)}
    assert not original.is_no_op


def test_no_op() -> None:
    same = spec(intervention_condition={"stiffness_scale": 1.0, "mass_kg": 0.06})
    assert same.is_no_op
    assert same.changed_parameters() == {}


def test_conditions_are_copied_and_read_only() -> None:
    source = {"stiffness_scale": 1.0, "mass_kg": 0.06}
    original = spec(baseline_condition=source)
    source["mass_kg"] = 9.0
    assert original.baseline_condition["mass_kg"] == 0.06
    assert not hasattr(original.baseline_condition, "__setitem__")


def test_non_admitted_assumption_is_still_a_valid_document() -> None:
    original = spec(adaptation_assumption="reoptimized")
    assert InterventionSpec.from_dict(original.to_dict()) == original


@pytest.mark.parametrize(
    "changes",
    [
        {"intervention_condition": {"stiffness_scale": 1.2}},
        {"baseline_condition": {}, "intervention_condition": {}},
        {"baseline_condition": {"stiffness_scale": math.nan, "mass_kg": 0.06}},
        {"baseline_condition": {"stiffness_scale": True, "mass_kg": 0.06}},
        {"baseline_condition": [1.0]},
        {"adaptation_assumption": "unknown"},
        {"intervention_id": ""},
        {"kind": " "},
    ],
)
def test_invalid_specs_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        spec(**changes)
