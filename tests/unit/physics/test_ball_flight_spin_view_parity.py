"""Surface parity for the ball-flight spin view (#18320, #18328).

The headless core in ``physics.ball_flight_spin_view`` is the single source of
truth; the REST route, the ``ud-sim`` CLI and the ``ud-sim-mcp`` tool must
return exactly what the core returns for the same inputs.
"""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes.ball_flight import router
from src.shared.python.physics.ball_flight_spin_view import (
    build_spin_readout,
    impact_contract,
    spin_view,
)
from src.sim_run.cli import main as cli_main
from src.sim_run.mcp import SimulationMcpServer

pytestmark = pytest.mark.unit

CORE_ARGS: dict[str, object] = {
    "spin_rate_rpm": 2600.0,
    "axis_tilt_deg": 12.0,
    "drawn_lateral_m": 14.2,
    "spin_angle_rad": 0.5,
    "cycle_pos": 0.41,
}
API_BODY: dict[str, object] = {
    "spin_rate_rpm": 2600.0,
    "spin_axis_tilt_deg": 12.0,
    "drawn_lateral_deviation_m": 14.2,
    "spin_angle_rad": 0.5,
    "cycle_pos": 0.41,
}


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_api_spin_view_matches_headless_core(client: TestClient) -> None:
    expected = spin_view(**CORE_ARGS)  # type: ignore[arg-type]
    response = client.post("/tools/ball-flight/spin-view", json=API_BODY)
    assert response.status_code == 200
    assert response.json() == expected


def test_api_simulate_response_carries_spin_readout(client: TestClient) -> None:
    response = client.post(
        "/tools/ball-flight/simulate",
        json={
            "ball_speed_mps": 70.0,
            "launch_angle_deg": 12.0,
            "spin_rate_rpm": 2600.0,
            "spin_axis_tilt_deg": 12.0,
            "model_name": "nathan",
            "max_time_s": 10.0,
            "time_step_s": 0.05,
        },
    )
    assert response.status_code == 200
    data = response.json()
    lateral = data["summary"]["lateral_deviation_m"]
    assert lateral is not None and lateral > 1.0
    assert data["spin_readout"] == build_spin_readout(2600.0, 12.0, lateral)
    assert data["impact_contract"] == impact_contract()


def test_api_spin_view_rejects_invalid_tilt(client: TestClient) -> None:
    response = client.post(
        "/tools/ball-flight/spin-view",
        json={"spin_rate_rpm": 2600.0, "spin_axis_tilt_deg": 91.0},
    )
    assert response.status_code == 422


def test_mcp_ball_flight_spin_view_matches_headless_core() -> None:
    server = SimulationMcpServer()
    names = {spec["name"] for spec in server.tool_specs()}
    assert "ball_flight_spin_view" in names
    envelope = server.invoke_tool(
        "ball_flight_spin_view",
        {
            "spin_rate_rpm": 2600.0,
            "spin_axis_tilt_deg": 12.0,
            "drawn_lateral_deviation_m": 14.2,
            "spin_angle_rad": 0.5,
            "cycle_pos": 0.41,
        },
    )
    payload = json.loads(envelope["content"][0]["text"])
    assert payload == spin_view(**CORE_ARGS)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        server.invoke_tool(
            "ball_flight_spin_view",
            {"spin_rate_rpm": -1.0, "spin_axis_tilt_deg": 0.0},
        )


def test_cli_ball_flight_spin_view_matches_headless_core(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = cli_main(
        [
            "ball-flight-spin-view",
            "--spin-rate-rpm",
            "2600",
            "--spin-axis-tilt-deg",
            "12",
            "--drawn-lateral-deviation-m",
            "14.2",
            "--spin-angle-rad",
            "0.5",
            "--cycle-pos",
            "0.41",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == spin_view(**CORE_ARGS)  # type: ignore[arg-type]


def test_cli_ball_flight_spin_view_rejects_invalid_input(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = cli_main(["ball-flight-spin-view", "--spin-axis-tilt-deg", "91"])
    assert code == 2
    assert "spin_axis_tilt_deg" in capsys.readouterr().err
