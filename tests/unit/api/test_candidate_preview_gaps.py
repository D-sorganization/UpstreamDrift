"""Candidate preview frames stay valid JSON when a recorded marker dropped out."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes.matched_swings import get_matched_swings_service, router
from src.api.services.matched_swings_service import MatchedSwingsService
from src.shared.python.motion_matching.ledger_schema import (
    ArtefactPaths,
    LedgerRow,
    SharedMetrics,
)

pytestmark = pytest.mark.unit
RUN = "a" * 64


@pytest.fixture
def client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest
) -> TestClient:
    """Serve one frame whose second target is NaN although it is marked valid."""
    model = np.array([[[0.003, 0.004, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.012]]])
    target = np.zeros_like(model)
    target[0, 1] = [np.nan, 0.5, np.inf]
    package = tmp_path / "candidate.npz"
    np.savez(
        package,
        manifest_json=getattr(
            request, "param", json.dumps({"marker_names": ["Lead", "Lost", "Trail"]})
        ),
        model_markers_m=model,
        target_markers_m=target,
        marker_validity=np.ones((1, 3), dtype=bool),
    )
    row = LedgerRow(
        receipt_path="run.json",
        sha256=RUN,
        engine="drake",
        lane="matched",
        capture="driver",
        candidate_sha="abc12345",
        metrics=SharedMetrics(whole_marker_rmse_m=0.01),
        artefacts=ArtefactPaths(npz="candidate.npz"),
        acceptance={"status": "PASSED"},
        reason="drive_mode:torque_driven",
    )
    service = MatchedSwingsService.from_ledger_file(tmp_path / "ledger.json", tmp_path)
    monkeypatch.setattr(service, "_load_rows", lambda: [row])
    monkeypatch.setattr(service, "resolve_artifact_path", lambda *_: package)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_matched_swings_service] = lambda: service
    return TestClient(app, client=("127.0.0.1", 50000))


def test_lost_target_is_null_and_leaves_the_frame_readable(client: TestClient) -> None:
    """A non-finite coordinate is reported as missing, never as a fit error."""
    response = client.get(f"/matched-swings/{RUN}/candidate?preview_frame=0")

    assert response.status_code == 200
    frame = response.json()
    lead, lost, trail = frame["target_markers"]
    assert lost == {"name": "Lost", "position": [None, 0.5, None], "valid": False}
    assert lead["valid"] is True
    assert trail["valid"] is True
    residual = frame["residual_vectors"][1]
    assert residual["vector"] == [None, 0.5, None]
    assert residual["magnitude_m"] is None
    assert residual["valid"] is False
    assert [joint["position"] for joint in frame["joints"]][1] == [1.0, 1.0, 1.0]
    # Lead misses by 5 mm and Trail by 12 mm, so RMS = sqrt((25 + 144) / 2) mm.
    assert frame["rms_error_m"] == pytest.approx(0.0091924, abs=1e-7)


@pytest.mark.parametrize(
    "client",
    ["{", "null", '{"marker_names":"Bad"}', '{"marker_names":[1,null,{}]}'],
    indirect=True,
)
def test_unusable_manifest_keeps_indexed_marker_names(client: TestClient) -> None:
    """A broken label list must not turn into plausible but incorrect marker names."""
    response = client.get(f"/matched-swings/{RUN}/candidate?preview_frame=0")
    assert response.status_code == 200
    frame = response.json()
    for key in ("joints", "target_markers", "residual_vectors"):
        assert [item["name"] for item in frame[key]] == [
            "marker_0",
            "marker_1",
            "marker_2",
        ]


@pytest.mark.parametrize(
    ("case", "expected"),
    [("model-only", None), ("masked", None), ("lost", None), ("coincident", 0.0)],
)
def test_frame_rms_requires_observed_pairs(
    client: TestClient, tmp_path: Path, case: str, expected: float | None
) -> None:
    """Missing evidence and a measured zero must be distinguishable over HTTP."""
    model = np.zeros((1, 2, 3))
    arrays = {"model_markers_m": model}
    if case != "model-only":
        arrays["target_markers_m"] = (
            np.full_like(model, np.nan) if case == "lost" else model
        )
        arrays["marker_validity"] = np.full((1, 2), case != "masked")
    np.savez(tmp_path / "candidate.npz", **arrays)

    response = client.get(f"/matched-swings/{RUN}/candidate?preview_frame=0")

    assert response.status_code == 200
    frame = response.json()
    assert len(frame["joints"]) == 2
    assert frame["rms_error_m"] == expected
