"""Exercise the opt-in C3D cluster comparison without a solve or a second upload."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes import motion_capture as mc
from src.shared.python.motion_matching.loaders._marker_clusters import (
    CLUBHEAD_CLUSTER,
    GRIP_CLUSTER,
)
from tests.helpers.ezc3d_support import require_ezc3d

pytestmark = pytest.mark.unit

URL = "/tools/motion-capture/grip-relative"


def recording():
    points = [[0.01, 0, 0], [0, 0.02, 0], [0, 0, 0.03]]
    labels = (*GRIP_CLUSTER, *CLUBHEAD_CLUSTER)
    frames = []
    for index, time in enumerate([0, 0.001, 0.004]):
        joints = []
        for j, name in enumerate(labels):
            x, y, z = points[j % 3]
            joints.append(
                {
                    "name": name,
                    "confidence": 0 if index == 1 and j == 4 else 1,
                    "position": [x + (1 if j >= 3 else 0), y, z],
                }
            )
        frames.append({"frame_index": index, "timestamp": time, "joints": joints[::-1]})
    return {
        "frames": frames,
        "source_type": "c3d",
        "joint_names": labels,
        "declared_units": True,
    }


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    app.include_router(mc.router)
    monkeypatch.setattr(mc, "_recordings", {"swing": recording()})
    monkeypatch.setattr(mc, "_session_state", dict(mc._session_state))
    return TestClient(app)


def test_complete_pairs_only_and_safe_reply(client):
    response = client.post(URL, json={"recording_name": "swing", "reference": 2})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    assert data["schema_version"] == "grip-relative/1"
    assert data["reference"] == 2
    assert data["span_m"] == pytest.approx(1)
    rows = data["samples"]
    assert [row["time_s"] for row in rows] == [0, 0.001, 0.004]
    assert rows[0]["offset_m"] == pytest.approx(0)
    assert rows[1]["offset_m"] is rows[1]["head_rms_m"] is None
    assert rows[1]["grip_rms_m"] is not None
    assert "position" not in response.text
    assert "swing" not in response.text


@pytest.mark.parametrize("bad", [-1, True, 1, 3, 1.0, "0"])
def test_rejects_invalid_or_unobserved_reference(client, bad):
    assert (
        client.post(URL, json={"recording_name": "swing", "reference": bad}).status_code
        == 422
    )


@pytest.mark.parametrize(
    "problem", ["source", "unit", "duplicate", "missing", "geometry", "size", "no_data"]
)
def test_rejects_unusable_recordings_without_details(client, problem):
    rec = mc._recordings["swing"]
    match problem:
        case "source":
            rec["source_type"] = "openpose"
        case "unit":
            rec["declared_units"] = False
        case "duplicate":
            rec["frames"][0]["joints"].append(rec["frames"][0]["joints"][0])
        case "missing":
            rec["frames"][0]["joints"].pop()
        case "geometry":
            rec["frames"][0]["joints"][0]["position"] = [1, 2]
        case "size":
            rec["frames"] *= 10000
        case "no_data":
            rec["frames"] = []
    response = client.post(URL, json={"recording_name": "swing"})
    assert response.status_code == 422
    assert "swing" not in response.text


def test_expired_recording(client):
    assert client.post(URL, json={"recording_name": "gone"}).status_code == 404


@pytest.mark.parametrize(
    ("kind", "count", "valid"), [("Driver", 654, 605), ("Iron", 657, 640)]
)
def test_uploaded_triads(client, kind, count, valid, monkeypatch):
    require_ezc3d()
    from src.shared.python.motion_pipeline.sources import c3d_adapter

    monkeypatch.setattr(c3d_adapter, "_HAS_RUST", False)
    path = Path(__file__).parents[3] / "data" / f"C3D_TA_{kind}.c3d"
    result = client.post(
        "/tools/motion-capture/upload-c3d",
        files={"file": ("trial.c3d", path.read_bytes())},
    )
    assert result.status_code == 200
    response = client.post(
        URL, json={"recording_name": result.json()["recording_name"]}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["reference"] == 0
    samples = data["samples"]
    assert len(samples) == count
    assert sum(row["angle_rad"] is not None for row in samples) == valid
