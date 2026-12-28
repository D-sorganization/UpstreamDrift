"""Synthetic capture manifests are separate from cross-engine output policy."""

from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from src.shared.python.reporting.swing_report import (
    SwingReportContractError,
    SwingReportManifest,
    validate_manifest,
    validate_swing_report,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture
def capture() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "handedness": "right",
        "signs": {"lead": [1, 1], "trail": [-1, -1]},
        "clock": {"time_base": "capture_start", "dt_ms": 4, "impact_offset_ms": -920},
        "events": {
            name: {"elapsed_ms": t, "provenance": "measured"}
            for name, t in zip(
                ["Address", "Top", "P6", "Impact", "Finish"],
                [0, 680, 840, 920, 1200],
                strict=True,
            )
        },
        "conventions": {
            "top": "shaft_angular_velocity_reversal_in_fsp",
            "sequence": ["norm", "global_z", "axial_roll", "fsp_normal"],
            "wrist_forearm": "ISB_Wu_2005",
            "x_factor": ["horizontal_projection", "cardan_axial"],
            "plane": {"window_ms": [680, 920], "normal": [0, 0, 1], "rms_m": 0.002},
        },
        "shaft": {
            "model": "flexible",
            "frame": "club",
            "lead_lag": {
                "units": "mm",
                "value": 2,
                "bounds": [1, 3],
                "provenance": "fitted",
                "residual": 0.1,
            },
            "toe_up_droop": {
                "units": "mm",
                "reason": "missing_input",
                "detail": "No toe data",
            },
        },
        "metrics": {
            "speed": {
                "event": "Impact",
                "units": "m/s",
                "value": 40,
                "bounds": [39, 41],
                "provenance": "simulated",
            }
        },
    }


@pytest.mark.parametrize("left", [False, True])
def test_frozen_round_trip(capture: dict, left: bool) -> None:
    if left:
        capture["handedness"] = "left"
        capture["signs"] = {"lead": [-1, -1], "trail": [1, 1]}
        capture["events"]["Impact"]["provenance"] = "fitted"
    result = validate_manifest(capture)
    assert result.to_dict() == capture
    with pytest.raises(FrozenInstanceError):
        result.__setattr__("handedness", "unknown")
    with pytest.raises(TypeError):
        target: Any = result.events["Top"]
        target["elapsed_ms"] = 1
    result.to_dict()["events"]["Top"]["elapsed_ms"] = 0
    capture["conventions"]["plane"]["normal"][2] = 0
    assert result.events["Top"]["elapsed_ms"] == 680
    assert result.conventions["plane"]["normal"] == (0, 0, 1)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("schema_version", "2.0.0"),
        ("clock.dt_ms", True),
        ("clock.dt_ms", 0),
        ("clock.impact_offset_ms", 920),
        ("events.P6.elapsed_ms", 600),
        ("events.Top.elapsed_ms", float("nan")),
        ("events.Impact.provenance", "simulated"),
        ("events.Top.definition", "alternate"),
        ("events.top", {"elapsed_ms": 710, "provenance": "measured"}),
        ("events.Impact", None),
        ("conventions.top", "peak_height"),
        ("conventions.sequence", ["norm"] * 4),
        ("conventions.plane.normal", [1, 1, 0]),
        ("conventions.plane.window_ms", [20, 10]),
        ("conventions.plane.rms_m", float("inf")),
        ("handedness", "left"),
        ("signs.trail", [-1, 1]),
        ("signs.lead", [True, True]),
        ("shaft.frame", "world"),
        ("shaft.lead_lag.provenance", "measured"),
        ("shaft.lead_lag.residual", -1),
        ("shaft.lead_lag.residual", None),
        ("metrics.speed.bounds", None),
        ("shaft.toe_up_droop.value", 0),
        ("shaft.toe_up_droop.detail", " "),
        ("metrics.speed.event", "Unknown"),
        ("metrics.speed.bounds", [42, 43]),
        ("metrics.speed.units", ""),
        ("metrics.speed.value", "40"),
        ("metrics.speed.value", 10**400),
        ("metrics.speed.provenance", None),
    ],
)
def test_reject_forgery(capture: dict, path: str, value: Any) -> None:
    *keys, field = path.split(".")
    target = capture
    for key in keys:
        target = target[key]
    if value is None:
        del target[field]
    else:
        target[field] = value
    with pytest.raises(SwingReportContractError):
        validate_manifest(capture)


def test_negative_offset_must_cancel_the_actual_impact_time(capture: dict) -> None:
    capture["clock"]["impact_offset_ms"] = -900
    with pytest.raises(SwingReportContractError, match="Impact must align to zero"):
        validate_manifest(capture)

    capture["events"]["Impact"]["elapsed_ms"] = 900
    assert validate_manifest(capture).to_dict() == capture


def test_distinct_contracts(capture: dict, valid_full: dict) -> None:
    validate_swing_report(valid_full)
    with pytest.raises(SwingReportContractError):
        validate_manifest(valid_full)
    with pytest.raises(SwingReportContractError):
        validate_swing_report(capture)


def test_constructor_cannot_bypass_validation(capture: dict) -> None:
    capture["metrics"]["speed"]["provenance"] = "validated"
    with pytest.raises(SwingReportContractError):
        SwingReportManifest(**capture)
