"""The replay cache only serves real observations in bounded requests."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes import motion_capture as api

pytestmark = pytest.mark.unit
ROOT = "/tools/motion-capture/frames/"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Install one short recording, a long clip, and an empty capture."""
    frames = [
        {
            "frame_index": i,
            "timestamp": i / 360,
            "joints": [
                {
                    "name": "Grip",
                    "position": [i / 1000, 2, 3],
                    "confidence": float(i != 2),
                }
            ],
        }
        for i in range(245)
    ]
    monkeypatch.setattr(
        api,
        "_recordings",
        {
            "Driver": {"frames": frames, "frame_rate": 360.0},
            "short clip": {"frames": frames[:3], "frame_rate": 360.0},
            "empty": {"frames": [], "frame_rate": 30.0},
        },
    )
    app = FastAPI()
    app.include_router(api.router)
    return TestClient(app)


def test_window_preserves_gaps_and_agrees_with_single_frame(client: TestClient) -> None:
    response = client.get(ROOT + "short%20clip?start=1&count=50")
    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == 2
    assert rows[1]["frame_index"] == 2
    assert rows[1]["timestamp"] == pytest.approx(2 / 360)
    assert rows[1]["joints"][0]["confidence"] == 0.0
    for index, row in enumerate(rows, start=1):
        assert (
            row
            == client.get(f"/tools/motion-capture/frame/short%20clip/{index}").json()
        )


def test_windows_cover_a_recording_without_duplicate_boundaries(
    client: TestClient,
) -> None:
    rows = []
    for start in (0, 120, 240):
        page = client.get(ROOT + f"Driver?start={start}&count=120")
        assert page.status_code == 200
        assert len(page.json()) <= 120
        rows.extend(page.json())
    assert [row["frame_index"] for row in rows] == list(range(245))


@pytest.mark.parametrize("query", ["count=0", "count=121", "start=-1", "count=2.5"])
def test_rejects_invalid_bounds(client: TestClient, query: str) -> None:
    assert client.get(ROOT + "Driver?" + query).status_code == 422


def test_does_not_invent_a_rest_pose(client: TestClient) -> None:
    assert client.get(ROOT + "Driver?start=245").json() == []
    assert client.get(ROOT + "empty").json() == []
    assert client.get(ROOT + "unknown").status_code == 404
