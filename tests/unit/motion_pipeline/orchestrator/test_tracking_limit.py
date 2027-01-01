"""Exercise the upload boundary on a synthetic Plug-in-Gait swing (#17989)."""

from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_pipeline.matching.torque_mujoco import (
    MuJoCoTorqueMatchingSolver,
)
from src.shared.python.motion_pipeline.sinks.trc_sink import TRCSinkAdapter
from tests.unit.motion_pipeline.scaling.test_body_models_17483 import (
    _PLUG_IN_GAIT_POSE,
    _swing,
)

pytestmark = pytest.mark.unit
pytest.importorskip("fastapi.testclient")
pytest.importorskip("mujoco")

from fastapi.testclient import TestClient  # noqa: E402
from src.shared.python.motion_pipeline.api import create_app  # noqa: E402


def _capture(tmp_path: Path, noise_m: float, frames: int = 5) -> bytes:
    swing = _swing(_PLUG_IN_GAIT_POSE, frames=frames)
    rng = np.random.default_rng(17989)
    for frame in swing.frames:
        for marker in frame.markers.values():
            dx, dy, dz = rng.normal(scale=noise_m, size=3)
            marker.x += dx
            marker.y += dy
            marker.z += dz
    path = tmp_path / "swing.trc"
    TRCSinkAdapter().write(swing, path)
    return path.read_bytes()


def test_clean_swing_tracks(tmp_path: Path) -> None:
    response = TestClient(create_app()).post(
        "/api/v1/motion-pipeline/run",
        data={"source_format": "trc"},
        files={"file": ("swing.trc", _capture(tmp_path, 0.0))},
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["metadata"]["skeleton_inferred"]
    assert result["error_metrics"]["rmse"] <= 0.1


@pytest.mark.parametrize(
    ("route", "data"),
    [
        ("run", {"source_format": "trc"}),
        ("run-config", {"config": '{"source_format":"trc"}'}),
    ],
)
def test_noisy_swing_explains_tracking_limit(
    tmp_path: Path, route: str, data: dict[str, str]
) -> None:
    response = TestClient(create_app()).post(
        f"/api/v1/motion-pipeline/{route}",
        data=data,
        files={"file": ("swing.trc", _capture(tmp_path, 0.010))},
    )
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert "tracking RMSE" in detail and "0.1 rad" in detail
    assert "marker" in detail.lower() and "retry" in detail.lower()


@pytest.mark.parametrize("method", ["match", "_simulate_trajectory"])
def test_internal_solver_fault_stays_internal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("solver failure mentioning tracking RMSE")

    monkeypatch.setattr(MuJoCoTorqueMatchingSolver, method, fail)
    response = TestClient(create_app()).post(
        "/api/v1/motion-pipeline/run",
        data={"source_format": "trc"},
        files={"file": ("swing.trc", _capture(tmp_path, 0.0, frames=3))},
    )
    assert response.status_code == 500, response.text
    assert "solver failure" in response.json()["detail"]


def test_nonfinite_metric_is_not_a_tracking_limit_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MuJoCoTorqueMatchingSolver, "_compute_rmse", lambda *_: np.inf)
    response = TestClient(create_app()).post(
        "/api/v1/motion-pipeline/run",
        data={"source_format": "trc"},
        files={"file": ("swing.trc", _capture(tmp_path, 0.0, frames=3))},
    )
    assert response.status_code == 500, response.text
    assert "non-finite" in response.json()["detail"]
