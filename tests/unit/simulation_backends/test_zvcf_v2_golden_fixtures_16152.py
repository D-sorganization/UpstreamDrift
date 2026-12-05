"""P4 golden fixtures for ADR-0062 counterfactuals (#16152).

``tests/fixtures/zvcf_v2/goldens/affine_counterfactuals_v1.json`` is the
cross-repository contract: every expected array carries its versioned ADR-0062
identifier. The expected values come from the independent tangent-space
derivation in ``zvcf_v2_golden``. These tests check three things:

1. the checked-in golden equals a fresh regeneration,
2. the production primitive ``affine_counterfactuals`` reproduces it, and
3. its own affine identities hold.

Tolerances stay at machine precision and are never widened (ADR-0062).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from src.shared.python.simulation_backends.zvcf_v2 import (
    DRIFT_COMPONENTS,
    AffinePlantState,
    CounterfactualId,
    affine_counterfactuals,
    read_counterfactual_id,
)
from tests.unit.simulation_backends import zvcf_v2_golden as golden

pytestmark = [pytest.mark.unit, pytest.mark.scientific]

RTOL = 1e-11
ATOL = 1e-12

FIXTURE: dict[str, Any] = json.loads(golden.GOLDEN_PATH.read_text(encoding="utf-8"))
CASES = {case["name"]: case for case in FIXTURE["cases"]}


def _close(actual: Any, expected: Any) -> None:
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        rtol=RTOL,
        atol=ATOL,
    )


def test_fixture_header_pins_adr_and_identifiers() -> None:
    assert FIXTURE["schema"] == golden.SCHEMA
    assert FIXTURE["adr"] == "ADR-0062"
    assert set(FIXTURE["identifiers"].values()) == {
        "ztcf/1",
        "zvcf/2",
        "zvbl/1",
        "zvcp/1",
    }
    for tag in FIXTURE["identifiers"].values():
        assert read_counterfactual_id(tag).writable
    assert set(CASES) == set(golden.CASE_BUILDERS)


def test_checked_in_golden_matches_regeneration() -> None:
    regenerated = golden.build_payload()
    assert regenerated["identifiers"] == FIXTURE["identifiers"]
    for case in regenerated["cases"]:
        stored = CASES[case["name"]]
        assert stored["inputs"]["plant"].keys() == case["inputs"]["plant"].keys()
        for key, array in case["inputs"]["plant"].items():
            _close(stored["inputs"]["plant"][key], array)
        _close(stored["inputs"]["tau"], case["inputs"]["tau"])
        for key, value in case["expected"].items():
            if isinstance(value, dict):
                for part, array in value.items():
                    _close(stored["expected"][key][part], array)
            else:
                _close(stored["expected"][key], value)


@pytest.mark.parametrize("name", sorted(CASES))
def test_production_primitive_reproduces_golden(name: str) -> None:
    case = CASES[name]
    plant = AffinePlantState(**case["inputs"]["plant"])
    out = affine_counterfactuals(plant, np.asarray(case["inputs"]["tau"]))
    expected = case["expected"]
    for field, tag in FIXTURE["identifiers"].items():
        assert out.tags[field] is CounterfactualId(tag)
        _close(getattr(out, field), expected[field])
    _close(out.full, expected["full"])
    _close(out.per_actuator, expected["per_actuator"])
    assert set(expected["drift"]) == set(DRIFT_COMPONENTS)
    for part in DRIFT_COMPONENTS:
        _close(out.drift[part], expected["drift"][part])


@pytest.mark.parametrize("name", sorted(CASES))
def test_golden_affine_identities(name: str) -> None:
    expected = CASES[name]["expected"]
    ztcf, zvcf = np.asarray(expected["ztcf"]), np.asarray(expected["zvcf"])
    _close(ztcf + zvcf, expected["full"])
    _close(np.asarray(expected["zvbl"]) + zvcf, expected["zvcp"])
    _close(np.sum(list(expected["drift"].values()), axis=0), ztcf)
    _close(np.sum(expected["per_actuator"], axis=1), zvcf)


def test_cases_exercise_every_drift_term_and_a_rank_deficient_closure() -> None:
    nonzero = {
        part
        for case in CASES.values()
        for part, array in case["expected"]["drift"].items()
        if np.any(np.asarray(array) != 0.0)
    }
    assert nonzero == set(DRIFT_COMPONENTS)
    jacobians = [
        np.asarray(case["inputs"]["plant"]["constraint_jacobian"], dtype=float)
        for case in CASES.values()
        if case["inputs"]["plant"].get("constraint_jacobian") is not None
    ]
    assert any(np.linalg.matrix_rank(j) < j.shape[0] for j in jacobians)
