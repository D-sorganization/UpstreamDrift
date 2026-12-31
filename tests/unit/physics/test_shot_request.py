"""Desktop and Web requests must replay the same Shot Lab experiment."""

import json
import shutil
import subprocess
from dataclasses import asdict
from itertools import product
from typing import Any

import pytest

from src.shared.python.physics.shot_lab import Scenario, deliver
from src.shared.python.physics.shot_presets import preset
from src.shared.python.physics.shot_request import ShotRequest
from src.shared.python.physics.shot_sampling import Spreads, sample

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["neutral", "fade", "draw", "low", "high"])
@pytest.mark.parametrize("left", [False, True])
def test_native_and_json_requests_preserve_ordered_attempts(
    name: str, left: bool
) -> None:
    base = preset(name, left=left)
    spreads = Spreads(aim_deg=0, strong_deg=1.75, residual_path_deg=0.2)
    for setup, residual in product((False, True), repeat=2):
        native = ShotRequest(
            schema_version="1.0",
            scenario=base,
            spreads=spreads,
            seed=23,
            count=5,
            setup=setup,
            residual=residual,
        )
        remote = ShotRequest.from_json(native.model_dump_json())
        assert remote == native
        expected = sample(
            base, spreads, seed=23, count=5, setup=setup, residual=residual
        )
        assert native.attempts() == remote.attempts() == expected
        assert remote.deliveries() == [deliver(shot) for shot in expected]


def _request() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "scenario": asdict(Scenario(aim_deg=10, ball_mm=-75, open_deg=-3.12)),
        "spreads": asdict(Spreads(strike_high_mm=100)),
        "seed": 2**53 - 1,
        "count": 12,
        "setup": True,
        "residual": True,
    }


def test_custom_request_preserves_misses_and_browser_safe_seed() -> None:
    request = ShotRequest.from_json(json.dumps(_request()))
    assert request.seed == 2**53 - 1
    assert request.scenario.open_deg == -3.12
    outcomes = request.deliveries()
    assert len(outcomes) == 12
    assert any(d.status == "miss" for d in outcomes)
    assert ShotRequest.from_json(request.model_dump_json()).deliveries() == outcomes


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("schema_version", "2.0"),
        ("seed", True),
        ("seed", "2"),
        ("seed", 2**53),
        ("seed", -(2**53)),
        ("count", False),
        ("count", 1.25),
        ("count", 0),
        ("count", 10_001),
        ("setup", 1),
        ("residual", "false"),
        ("scenario.left", 0),
        ("scenario.open_deg", "2"),
        ("scenario.aim_deg", True),
        ("scenario.aim_deg", 11),
        ("scenario.grip_gain", 1.1),
        ("spreads.aim_deg", -1),
        ("spreads.aim_deg", False),
        ("spreads.ball_mm", float("inf")),
        ("spreads.unknown", 2),
        ("scenario.unknown", 2),
        ("unexpected", None),
    ],
)
def test_refuses_invalid_wire_inputs(key: str, value: Any) -> None:
    payload = _request()
    parent, _, field = key.rpartition(".")
    target = payload[parent] if parent else payload
    target[field] = value
    with pytest.raises(ValueError):
        ShotRequest.from_json(json.dumps(payload))


def test_duplicate_nested_fields_do_not_silently_replace_ui_values() -> None:
    text = json.dumps(_request()).replace(
        '"aim_deg": 10', '"aim_deg": 2, "aim_deg": 10'
    )
    with pytest.raises(ValueError, match="aim_deg"):
        ShotRequest.from_json(text)


@pytest.mark.parametrize("field", ["scenario", "spreads"])
def test_native_request_rejects_boolean_magnitudes(field: str) -> None:
    settings = _request()
    settings["scenario"] = Scenario(aim_deg=True if field == "scenario" else 0.0)
    settings["spreads"] = Spreads(ball_mm=True if field == "spreads" else 1.0)
    with pytest.raises(ValueError):
        ShotRequest(**settings)


def test_web_json_round_trip_replays_native_custom_settings() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to exercise JavaScript JSON serialization")
    native = ShotRequest(
        schema_version="1.0",
        scenario=Scenario(left=True, ball_mm=-0.00001, aim_deg=0.1 + 0.2),
        spreads=Spreads(aim_deg=0.0, ball_mm=11.25),
        seed=-(2**53 - 1),
        count=10,
        setup=True,
        residual=False,
    )
    encoded = subprocess.run(
        [
            node,
            "-e",
            "process.stdout.write(JSON.stringify(JSON.parse(require('fs').readFileSync(0,'utf8'))))",
        ],
        input=native.model_dump_json(),
        text=True,
        capture_output=True,
        timeout=10,
        check=True,
    )
    browser = ShotRequest.from_json(encoded.stdout)
    assert browser == native
    assert browser.deliveries() == native.deliveries()
