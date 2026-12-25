"""WP-2 club-shaft tempo route contract (#16390)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes.motion_capture import router

pytestmark = pytest.mark.unit

URL = "/tools/motion-capture/club-tempo"
FPS = 240.0
ADDRESS, BACKSWING, PAUSE, DOWNSWING, FOLLOW = 24, 192, 6, 60, 24
TOP = ADDRESS + BACKSWING + PAUSE - 1
IMPACT = TOP + DOWNSWING
# The backswing starts where shaft speed crosses 20 % of its 1200 deg/s peak.
START = ADDRESS + (BACKSWING - 1) * np.arcsin(240.0 / 360.0) / np.pi


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _body() -> dict[str, Any]:
    """Address, backswing, top pause, downswing peaking at impact, follow-through."""
    omega_deg_s = np.concatenate(
        (
            np.zeros(ADDRESS),
            -360.0 * np.sin(np.pi * np.linspace(0.0, 1.0, BACKSWING)),
            np.zeros(PAUSE),
            1200.0 * np.sin(np.pi / 2 * np.linspace(0.0, 1.0, DOWNSWING)),
            360.0 * np.sin(np.pi * np.linspace(0.0, 1.0, FOLLOW)),
        )
    )
    angle = np.deg2rad(np.cumsum(omega_deg_s) / FPS)
    grip = np.full((angle.size, 2), 500.0)
    head = grip + 100.0 * np.column_stack((np.cos(angle), np.sin(angle)))
    return {
        "grip_px": grip.tolist(),
        "head_px": head.tolist(),
        "confidence": [0.9] * angle.size,
        "fps": FPS,
        "source_model_id": "club_keypoints_apache2",
    }


def _error_code(client: TestClient, body: dict[str, Any]) -> str:
    response = client.post(URL, json=body)
    assert response.status_code == 422, response.text
    return str(response.json()["detail"]["code"])


def test_club_tempo_returns_non_authoritative_phases(client: TestClient) -> None:
    response = client.post(URL, json=_body())
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["pipeline"] == "wp2_coaching_seed"
    assert data["scope"] == "tempo"
    assert data["provenance_tag"] == "model_scenario"
    assert data["authoritative"] is False
    assert data["start_frame"] == pytest.approx(START, abs=2)
    assert data["transition_frame"] == pytest.approx(TOP, abs=10)
    assert data["impact_frame"] == pytest.approx(IMPACT, abs=3)
    assert data["tempo_ratio"] == pytest.approx(
        data["backswing_s"] / data["downswing_s"]
    )
    assert data["frames_observed"] == data["frames"] == len(_body()["confidence"])


def test_unobserved_frames_are_counted_not_bridged(client: TestClient) -> None:
    body = _body()
    body["head_px"][2] = [None, None]
    response = client.post(URL, json=body)
    assert response.status_code == 200, response.text
    assert response.json()["frames_observed"] == response.json()["frames"] - 1
    for frame in range(TOP - PAUSE, TOP + 12):
        body["head_px"][frame] = [None, None]
    assert _error_code(client, body) == "PreconditionError"


def test_contract_violations_are_typed_422(client: TestClient) -> None:
    for source in ("wham_smpl_v1", " "):
        body = _body() | {"source_model_id": source}
        assert _error_code(client, body) == "RestrictedProvenanceError"
    short = _body()
    short["confidence"].pop()
    assert _error_code(client, short) == "PreconditionError"
    ragged = _body()
    ragged["grip_px"][3] = [0.0]
    assert _error_code(client, ragged) == "TopologyShapeContractError"


@pytest.mark.parametrize(
    "patch",
    [
        {"confidence": [True] * 306},
        {"confidence": [1.5] * 306},
        {"fps": "240"},
        {"fps": 0.0},
        {"authoritative": True},
        {"confidence": [0.9] * 2401},
    ],
)
def test_malformed_requests_are_refused(
    client: TestClient, patch: dict[str, Any]
) -> None:
    assert client.post(URL, json=_body()).status_code == 200
    assert client.post(URL, json=_body() | patch).status_code == 422
