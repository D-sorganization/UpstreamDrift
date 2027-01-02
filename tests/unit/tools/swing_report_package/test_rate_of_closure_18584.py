"""Rate-of-closure measures in the report data, viewer and API (#18584)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.api.routes.swing_report import router
from src.shared.python.biomechanics.conventions import (
    FunctionalSwingPlane,
    SegmentRotation,
)
from src.shared.python.biomechanics.rate_of_closure import (
    RateOfClosure,
    rate_of_closure,
)
from src.tools.swing_report_package import report_data as rd
from src.tools.swing_report_package.model_viewer.build import render_viewer
from src.tools.swing_report_package.model_viewer.scene import validate_scene
from src.tools.swing_report_package.model_viewer.synthetic import synthetic_scene
from src.tools.swing_report_package.rate_of_closure_data import (
    closure_channels,
    closure_metrics,
    closure_scene_fields,
    twist_release_event,
)
from src.tools.swing_report_package.report_data_fixture import synthetic_report_data

pytestmark = pytest.mark.unit

RATE = np.array([0.0, 0.0, 10.0])  # rad/s about the vertical; shaft vertical


def _result(samples: int = 21) -> tuple[np.ndarray, RateOfClosure]:
    times = np.linspace(-0.1, 0.1, samples)
    rotations = Rotation.from_rotvec(times[:, None] * RATE).as_matrix()
    club = SegmentRotation(rotations, np.array([0.0, 0.0, -1.0]))
    plane = FunctionalSwingPlane(np.array([0.0, 1.0, 0.0]), (-0.1, 0.1), 0.0)
    return times, rate_of_closure(
        times, club, plane, handedness="right", impact_time_s=0.0
    )


def test_report_data_folder_holds_the_measures(tmp_path: Path) -> None:
    times, result = _result()
    made_up = synthetic_report_data(len(times))
    data = replace(
        made_up,
        time_s=times,
        channels={**made_up.channels, **closure_channels(result, "estimated")},
        events=twist_release_event(result, "estimated"),
        metrics=closure_metrics(result, "estimated"),
    )
    rd.write_report_data(data, tmp_path / "out")
    values = {metric.id: metric.value for metric in data.metrics}
    assert values["closure_deg_s_at_impact"] == pytest.approx(np.degrees(10.0))
    assert values["clubhead_closing_deg_s_at_impact"] == pytest.approx(np.degrees(10.0))
    assert values["twist_to_closing_at_impact"] == pytest.approx(1.0)
    assert list(data.events) == []  # the twist never turns from opening


def test_viewer_scene_takes_and_shows_the_closure_layer() -> None:
    scene = synthetic_scene()
    samples = len(scene["t"])
    _, result = _result(samples)
    given = {**scene, **closure_scene_fields(result)}
    given["closure_deg_s"][3] = np.nan
    page = render_viewer(validate_scene(given))
    assert "Clubhead closing velocity" in page
    given["closure_deg_s"][3] = np.inf
    with pytest.raises(ValueError, match="closure_deg_s"):
        validate_scene(given)


def test_api_returns_the_measures() -> None:
    app = FastAPI()
    app.include_router(router)
    times = np.linspace(-0.1, 0.1, 21)
    angle = np.linspace(-0.6, 0.6, 21)
    body = {
        "times_s": times.tolist(),
        "club_rotations": Rotation.from_rotvec(times[:, None] * RATE)
        .as_matrix()
        .tolist(),
        "grip_to_head_local": [0.0, 0.0, -1.0],
        "clubhead_positions_m": np.stack(
            [np.sin(angle), 0 * angle, -np.cos(angle)], axis=1
        ).tolist(),
        "plane_window_s": [-0.1, 0.1],
        "impact_time_s": 0.0,
        "handedness": "right",
    }
    client = TestClient(app)
    reply = client.post("/swing-report/rate-of-closure", json=body)
    assert reply.status_code == 200, reply.text
    page = reply.json()
    assert page["at_impact"]["closing_deg_s"] == pytest.approx(np.degrees(10.0))
    assert len(page["handle_twist_deg_s"]) == 21
    assert page["definitions"].startswith("Cheetham (2014)")
    rotations = np.asarray(body.pop("club_rotations"))
    quats = Rotation.from_matrix(rotations).as_quat()[:, [3, 0, 1, 2]]
    model = client.post(
        "/swing-report/rate-of-closure",
        json={**body, "club_quat_wxyz": quats.tolist()},
    )
    assert model.status_code == 200, model.text
    assert model.json()["at_impact"] == pytest.approx(page["at_impact"])
    assert client.post("/swing-report/rate-of-closure", json=body).status_code == 422
    body["club_rotations"] = rotations.tolist()
    bad = client.post(
        "/swing-report/rate-of-closure", json={**body, "impact_time_s": 5.0}
    )
    assert bad.status_code == 422
