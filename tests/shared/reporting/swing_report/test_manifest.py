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


def test_deep_nesting_is_refused_before_it_overflows(capture: dict) -> None:
    nested: list[Any] = []
    for _ in range(5000):
        nested = [nested]
    capture["conventions"]["x"] = nested
    # Assert outside the handler: pytest takes minutes to format a recursive traceback.
    outcome = "accepted"
    try:
        validate_manifest(capture)
    except (RecursionError, SwingReportContractError) as exc:
        outcome = str(exc)
    assert "nested too deeply" in outcome


def test_constructor_cannot_bypass_validation(capture: dict) -> None:
    capture["metrics"]["speed"]["provenance"] = "validated"
    with pytest.raises(SwingReportContractError):
        SwingReportManifest(**capture)


@pytest.fixture
def swing() -> dict:
    """A circular head path, y force at x=0.5 m adds 1 N·m about +z."""
    import math

    angles = [i / 20 for i in range(61)]
    head = [[math.cos(a), math.sin(a), 0] for a in angles]
    return {
        "frame": "world_Zup",
        "times_s": [(680 + 4 * i) / 1000 for i in range(61)],
        "grip_hub_m": [[0, 0, 0]] * 61,
        "clubhead_m": head,
        "clubhead_velocity_m_s": [[-12.5 * y, 12.5 * x, 0] for x, y, _ in head],
        "clubhead_acceleration_m_s2": [
            [-156.25 * x, -156.25 * y, 0] for x, y, _ in head
        ],
        "face_normal": [[0, 0, 1]] * 61,
        "point_m": [[0.5, 0, 0]] * 61,
        "force_n": [[0, 2, 0]] * 61,
        "torque_nm": [[0, 0, 29.25 - i] for i in range(61)],
        "segments_m": [[[[0, 0, 0], [0, 0, 1]]]] * 61,
    }


@pytest.mark.parametrize("left", [False, True])
def test_hub_crossing(capture: dict, swing: dict, left: bool) -> None:
    from src.shared.python.reporting.swing_report.hub import hub_report

    sign = -1 if left else 1
    swing["torque_nm"][0][1] = 3  # mirror an axial vector with det(R) R
    if left:
        capture.update(handedness="left", signs={"lead": [-1, -1], "trail": [1, 1]})
        for key in (
            "clubhead_m",
            "clubhead_velocity_m_s",
            "clubhead_acceleration_m_s2",
            "point_m",
        ):
            swing[key] = [[-x, y, z] for x, y, z in swing[key]]
        swing["torque_nm"] = [[x, -y, -z] for x, y, z in swing["torque_nm"]]
    manifest = validate_manifest(capture)
    result = hub_report(manifest, swing)
    assert result["lateral"] == ("Toe" if left else "Heel")
    assert result == hub_report(manifest, swing)
    assert result["reversal"] == pytest.approx(-119)
    assert result["values"][1][2] == pytest.approx(0)
    assert result["values"][3][2] == pytest.approx(0)
    assert result["plots"][0][0] == pytest.approx([2, 0, 0])
    assert result["plots"][2][0] == pytest.approx([0, sign * 2, 0])
    assert result["plots"][3][0][1] == pytest.approx(3)
    assert result["couple"][0] == pytest.approx([0, sign * 3, sign * 30.25])
    assert result["loads"][0] == pytest.approx([2, (3**2 + 30.25**2) ** 0.5])


@pytest.mark.parametrize("case", ["gap", "flip", "touch", "outside", "exact"])
def test_hub_reversal_limits(capture: dict, swing: dict, case: str) -> None:
    from src.shared.python.reporting.swing_report.hub import hub_report

    if case == "gap":
        swing["clubhead_velocity_m_s"][30] = [0, 0, 0]
    elif case == "flip":
        swing["torque_nm"] = [[0, 0, 1]] * 61
        swing["clubhead_acceleration_m_s2"][31] = [0, 1, 0]
    elif case == "outside":
        capture["events"]["Top"]["elapsed_ms"] = 810
    else:
        swing["torque_nm"][30][2] = -1
        if case == "touch":
            swing["torque_nm"][31:] = [[0, 0, 1]] * 30
    result = hub_report(validate_manifest(capture), swing)
    if case == "exact":
        assert result["reversal"] == pytest.approx(-120)
    else:
        assert result["reversal"] is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("frame", "club"),
        ("units", "lbf"),
        ("times_s", [0, 1, 2]),
        ("force_n", [[True, 2, 3]] * 61),
        ("segments_m", []),
        ("face_normal", [[float("inf"), 0, 1]] * 61),
    ],
)
def test_invalid_hub(capture: dict, swing: dict, field: str, value: Any) -> None:
    from src.shared.python.reporting.swing_report.hub import hub_report

    with pytest.raises(ValueError):
        hub_report(validate_manifest(capture), {**swing, field: value})


def test_hub_cli(capture: dict, swing: dict, tmp_path: Any) -> None:
    import json
    from src.shared.python.reporting.swing_report.cli import main

    m, s, out = (tmp_path / name for name in ("meta.json", "data.json", "load.html"))
    m.write_text(json.dumps(capture))
    s.write_text(json.dumps(swing))
    argv = ["capture", "--manifest", str(m), "--net-wrench", str(s), "--out", str(out)]
    assert main(argv) == 0
    html = out.read_text(encoding="utf-8")
    assert "MacKenzie" in html and "NaN" not in html and "https:" not in html
    assert main(argv) != 0


def test_manifest_max_gap(capture: dict, swing: dict) -> None:
    from src.shared.python.reporting.swing_report.hub import hub_report

    capture["clock"]["dt_ms"] = 5
    swing["times_s"][1] += 0.001
    assert hub_report(validate_manifest(capture), swing)["reversal"] == pytest.approx(
        -119
    )
    # The zero lies one quarter of the way from 801 to 804 ms, Impact at 920 ms.
    swing["times_s"][30] += 0.001
    result = hub_report(validate_manifest(capture), swing)
    assert result["reversal"] == pytest.approx(-118.25)
    swing["times_s"][1] += 0.001
    with pytest.raises(ValueError):
        hub_report(validate_manifest(capture), swing)


def test_zero_plateau_and_later_recrossing(capture: dict, swing: dict) -> None:
    from src.shared.python.reporting.swing_report.hub import hub_report

    swing["torque_nm"][26:30] = [[0, 0, -1]] * 2 + [[0, 0, -2]] * 2
    result = hub_report(validate_manifest(capture), swing)
    assert result["reversal"] == pytest.approx(-136)
    assert result["values"][0] == pytest.approx(result["plots"][0][26])
