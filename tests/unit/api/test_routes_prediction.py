"""``POST /api/prediction/receipts`` (MPL-14, #17189)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from src.api.routes import prediction
from src.shared.python.prediction_validation import preregistration as prereg_module
from src.shared.python.prediction_validation import (
    prerequisites as prerequisites_module,
)
from src.shared.python.prediction_validation.manufactured_plant import (
    REFERENCE_CONDITION,
    SUBJECT_PARAMETERS,
    AdaptingGolferPlant,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.plant import (
    ParameterEstimate,
    plant_identity,
)
from src.shared.python.prediction_validation.prerequisites import (
    REQUIRED_FINDINGS,
    Prerequisite,
)
from src.shared.python.prediction_validation.schema_validation import (
    validate_document,
)
from src.sim_run.predict_inputs import MAX_DOCUMENT_BYTES

pytestmark = pytest.mark.unit

_ROUTE = "/prediction/receipts"


@pytest.fixture(scope="module")
def client() -> TestClient:
    """A client of the prediction router alone."""
    app = FastAPI()
    app.include_router(prediction.router)
    return TestClient(app)


def _body(**changes: Any) -> dict[str, Any]:
    intervention = {
        "schema": "ud-intervention-spec/v1",
        "intervention_id": "longer",
        "kind": "club_swap",
        "description": "synthetic what-if",
        "baseline_condition": dict(REFERENCE_CONDITION),
        "intervention_condition": {**REFERENCE_CONDITION, "club_length_m": 1.2},
        "adaptation_assumption": "fixed_hand_motion",
    }
    estimate = ParameterEstimate(
        names=SUBJECT_PARAMETERS,
        mean=(9.5, 4.2, 0.02),
        covariance=np.diag(np.square((0.2, 0.15, 0.01))),
        source="least_squares_fit",
        calibration_digest="ab" * 32,
        n_calibration_units=10,
        plant_identity=plant_identity(ManufacturedPlant()),
    )
    body = {
        "plant": "manufactured",
        "intervention": intervention,
        "estimate": estimate.to_dict(),
        "samples": 40,
        "seed": 3,
        "population": "test plant",
    }
    return body | changes


def _shaft_body() -> dict[str, Any]:
    condition = {"shaft_stiffness_scale": 1.0, "shaft_mass_kg": 0.065}
    body = _body(plant="grip_driven_shaft", estimate=None, samples=20)
    body["intervention"] |= {
        "baseline_condition": condition,
        "intervention_condition": condition | {"shaft_stiffness_scale": 0.8},
    }
    return body


def test_predicted_receipt(client: TestClient) -> None:
    reply = client.post(_ROUTE, json=_body())
    assert reply.status_code == 200
    validate_document("prediction-receipt-v1", reply.json())
    assert reply.json()["status"] == "predicted"
    assert reply.json()["seed"] == 3


def test_blocked_receipt_is_a_successful_answer_without_numbers(
    client: TestClient,
) -> None:
    reply = client.post(_ROUTE, json=_shaft_body())
    assert reply.status_code == 200
    receipt = reply.json()
    assert receipt["status"] == "blocked"
    assert receipt["changes"] == [] and receipt["claims"] == []


@pytest.mark.parametrize(
    "changes",
    [
        {"plant": "other"},
        {"plant": ["manufactured"]},
        {"estimate": None},
        {"estimate": "x"},
        {"intervention": []},
        {"intervention": {"schema": "ud-intervention-spec/v1"}},
        {"samples": 2},
        {"samples": "40"},
        {"samples": 10**9},
        {"noise_model": {}},
        {"noise_model": "x"},
        {"seed": -1},
        {"population": ""},
        {"club": "putter"},
        {"flight_model": "none"},
        {"extra": 1},
    ],
)
def test_invalid_input_is_422(client: TestClient, changes: dict[str, Any]) -> None:
    reply = client.post(_ROUTE, json=_body(**changes))
    assert reply.status_code == 422, reply.text


def test_missing_keys_are_422(client: TestClient) -> None:
    assert client.post(_ROUTE, json={}).status_code == 422


def test_noise_model_gives_predictive_intervals(client: TestClient) -> None:
    noise = {
        "shots_baseline": 3,
        "shots_intervention": 5,
        "repeatability_sd": {"club_speed": 0.5},
    }
    reply = client.post(_ROUTE, json=_body(noise_model=noise))
    assert reply.status_code == 200, reply.text
    receipt = reply.json()
    validate_document("prediction-receipt-v1", receipt)
    assert receipt["noise_model"] == noise
    club = next(c for c in receipt["changes"] if c["quantity"] == "club_speed")
    assert club["predictive_interval"] is not None


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[]",
        "",
        '{"kind": ' + "[" * 3000 + "]" * 3000 + "}",
        "[" * 100_000,
        '{"seed": ' + "9" * 5000 + "}",
        '{"seed": ' + "9" * 400 + "}",
        '{"a": "\\ud800"}',
    ],
    ids=[
        "text", "array", "empty", "nest", "unclosed", "bigint", "overflow",
        "surrogate",
    ],
)  # fmt: skip
def test_hostile_body_is_422(client: TestClient, content: str) -> None:
    headers = {"content-type": "application/json"}
    reply = client.post(_ROUTE, content=content, headers=headers)
    assert reply.status_code == 422, reply.text


def test_an_oversized_body_is_413_and_names_the_limit(client: TestClient) -> None:
    content = '{"a": "' + "x" * 2_000_000 + '"}'
    headers = {"content-type": "application/json"}
    reply = client.post(_ROUTE, content=content, headers=headers)
    assert reply.status_code == 413, reply.text
    assert str(MAX_DOCUMENT_BYTES) in reply.json()["detail"]


def test_body_must_be_declared_json(client: TestClient) -> None:
    headers = {"content-type": "text/plain"}
    assert client.post(_ROUTE, content="{}", headers=headers).status_code == 422


def test_slow_plant_is_refused_once_unblocked(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.shared.python.prediction_validation.outcome_chain import (
        GripDrivenShaftPlant,
    )

    def refuse(*_: object) -> None:
        raise AssertionError("no simulation may start inside a request")

    resolved = tuple(
        Prerequisite(
            finding=finding,
            title="resolved in this test only",
            status="resolved",
            fix_reference="#1",
            merge_sha="a" * 40,
            tests=("tests/test_fixture.py",),
            note="test fixture",
        )
        for finding in REQUIRED_FINDINGS
    )
    monkeypatch.setattr(GripDrivenShaftPlant, "simulate", refuse)
    monkeypatch.setattr(prerequisites_module, "load_prerequisites", lambda: resolved)
    reply = client.post(_ROUTE, json=_shaft_body())
    assert reply.status_code == 422, reply.text
    assert "ud-sim predict run" in reply.json()["detail"]


@pytest.mark.parametrize(
    ("module", "attribute", "shaft"),
    [
        (prerequisites_module, "DEFAULT_LEDGER_PATH", True),
        (prereg_module, "DEFAULT_PREREGISTRATION_PATH", False),
    ],
)
def test_broken_server_file_is_a_generic_500(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    attribute: str,
    shaft: bool,
) -> None:
    monkeypatch.setattr(module, attribute, tmp_path / "secret" / "missing.json")
    reply = client.post(_ROUTE, json=_shaft_body() if shaft else _body())
    assert reply.status_code == 500, reply.text
    assert "secret" not in reply.text and str(tmp_path) not in reply.text


def _other_plant_estimate() -> dict[str, Any]:
    """A fit that belongs to another configuration of the manufactured plant."""
    other = AdaptingGolferPlant(length_sensitivity=1.0, head_mass_sensitivity=0.0)
    estimate = _body()["estimate"] | {"plant_identity": plant_identity(other)}
    return estimate


def test_estimate_of_another_plant_is_blocked(client: TestClient) -> None:
    reply = client.post(_ROUTE, json=_body(estimate=_other_plant_estimate()))
    assert reply.status_code == 200, reply.text
    receipt = reply.json()
    assert receipt["status"] == "blocked" and receipt["changes"] == []
    assert "fitted on plant" in receipt["blockers"][0]
