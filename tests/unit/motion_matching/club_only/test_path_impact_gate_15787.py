"""Club-path continuity and impact-frame tolerance gate (#15787, slice 4)."""

from __future__ import annotations

import dataclasses
import inspect
import json
import math

import numpy as np
import pytest

from src.shared.python.motion_matching.club_only import path_impact_gate as gate

pytestmark = pytest.mark.unit

RATE_HZ = 240.0
RADIUS_M = 1.0
OMEGA = 20.0  # rad/s about +z: club speed 20 m/s, smooth at 240 Hz
IMPACT_INDEX = 60


def _quat_z(angle: np.ndarray) -> np.ndarray:
    half = np.asarray(angle, dtype=float) / 2.0
    return np.stack([np.cos(half), 0 * half, 0 * half, np.sin(half)], axis=-1)


def _path() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(120) / RATE_HZ
    ang = OMEGA * t
    pos = np.stack([RADIUS_M * np.cos(ang), RADIUS_M * np.sin(ang), 0 * t], axis=-1)
    return t, pos, _quat_z(ang)


def _target(**over: object) -> gate.ImpactTarget:
    t, pos, quat = _path()
    base = {
        "time_s": float(t[IMPACT_INDEX]),
        "position_m": pos[IMPACT_INDEX],
        "orientation_wxyz": quat[IMPACT_INDEX],
        "speed_m_s": RADIUS_M * OMEGA,
    }
    return gate.ImpactTarget(**(base | over))


def _run(t=None, pos=None, quat=None, *, impact_time_s=None, target=None, **kw):
    t0, p0, q0 = _path()
    return gate.evaluate_path_impact_gate(
        t0 if t is None else t,
        p0 if pos is None else pos,
        q0 if quat is None else quat,
        impact_time_s=float(t0[IMPACT_INDEX])
        if impact_time_s is None
        else impact_time_s,
        target=target or _target(),
        **kw,
    )


def test_smooth_path_at_the_target_impact_passes() -> None:
    result = _run()
    assert result.passed, result.blockers
    assert result.blockers == ()


def test_single_frame_position_teleport_is_a_velocity_jump() -> None:
    t, pos, quat = _path()
    pos = pos.copy()
    pos[100:, 0] += 0.5
    result = _run(t, pos, quat)
    assert not result.passed
    assert "velocity_jump" in result.blockers


def test_single_frame_rotation_flip_is_a_rotation_jump() -> None:
    t, pos, _ = _path()
    ang = OMEGA * t
    ang[100:] += 0.6
    result = _run(t, pos, _quat_z(ang))
    assert not result.passed
    assert "rotation_jump" in result.blockers


@pytest.mark.parametrize(
    ("override", "blocker"),
    [
        ({"time_s": 0.25 + 0.005}, "impact_time"),
        ({"position_m": np.array([1.05, 0.0, 0.0])}, "impact_position"),
        (
            {"orientation_wxyz": _quat_z(np.array(OMEGA * 0.25 + 0.2))},
            "impact_orientation",
        ),
        ({"speed_m_s": RADIUS_M * OMEGA + 3.0}, "impact_speed"),
    ],
)
def test_each_impact_quantity_is_gated(override: dict, blocker: str) -> None:
    result = _run(target=_target(**override))
    assert blocker in result.blockers


def test_values_just_inside_every_tolerance_pass() -> None:
    tol = gate.GATE_TOLERANCES
    t, pos, _ = _path()
    target = _target(
        time_s=float(t[IMPACT_INDEX]) + 0.99 * tol.impact_time_s,
        position_m=pos[IMPACT_INDEX]
        + np.array([0.0, 0.0, 0.99 * tol.impact_position_m]),
        speed_m_s=RADIUS_M * OMEGA + 0.5 * tol.impact_speed_m_s,
    )
    assert _run(target=target).passed


def test_thresholds_are_fixed_and_cannot_be_loosened() -> None:
    tol = gate.GATE_TOLERANCES
    with pytest.raises(dataclasses.FrozenInstanceError):
        tol.impact_time_s = 1.0  # type: ignore[misc]
    params = set(inspect.signature(gate.evaluate_path_impact_gate).parameters)
    assert not {p for p in params if "tol" in p or "thresh" in p or "limit" in p}
    with pytest.raises(TypeError):
        _run(tolerances=gate.GateTolerances())  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        gate.GateTolerances(impact_time_s=1.0)


@pytest.mark.parametrize("bad", [True, False, math.nan, math.inf, -math.inf, "1.0"])
def test_scalar_inputs_reject_bool_nan_inf_before_conversion(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        _run(impact_time_s=bad)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        _run(target=_target(speed_m_s=bad))


def _poisoned(bad: object) -> np.ndarray:
    pos = _path()[1].astype(object)
    pos[5, 1] = bad
    return pos


@pytest.mark.parametrize("bad", [True, math.nan, math.inf])
def test_array_inputs_reject_bool_nan_inf(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        _run(pos=_poisoned(bad))
    with pytest.raises((TypeError, ValueError)):
        _run(pos=_path()[1].tolist()[:5] + [[True, 0.0, 0.0]] + _path()[1].tolist()[6:])
    with pytest.raises(TypeError):
        _run(pos=np.zeros((120, 3), dtype=bool))


def test_time_and_quaternion_contracts_are_enforced() -> None:
    t, pos, quat = _path()
    with pytest.raises(ValueError):
        _run(t[::-1].copy(), pos, quat)
    with pytest.raises(ValueError):
        _run(quat=quat * 2.0)


def test_receipt_is_json_with_every_check_and_no_workbook_by_default() -> None:
    receipt = _run().receipt
    json.dumps(receipt)
    assert receipt["schema"] == gate.PATH_IMPACT_GATE_SCHEMA
    assert receipt["governing_issue"] == 15787 and receipt["workbook"] is None
    assert len(receipt["checks"]) == 6


def test_workbook_resolves_inside_capture_dir_and_receipt_has_no_raw_path(
    tmp_path, monkeypatch
) -> None:
    private = tmp_path / "private_capture_root"
    private.mkdir()
    (private / "Club_Data.xlsx").write_bytes(b"workbook-bytes")
    monkeypatch.setenv("CAPTURE_DATA_DIR", str(private))
    receipt = _run(workbook_name="Club_Data.xlsx").receipt
    text = json.dumps(receipt)
    assert str(tmp_path) not in text and "private_capture_root" not in text
    assert receipt["workbook"]["label"] == "Club_Data.xlsx"
    assert len(receipt["workbook"]["sha256"]) == 64


@pytest.mark.parametrize(
    "name",
    ["../outside.xlsx", "sub/Club_Data.xlsx", "/etc/passwd", "..", "", "a\\b.xlsx"],
)
def test_workbook_names_that_leave_capture_dir_are_rejected(
    name: str, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("CAPTURE_DATA_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        _run(workbook_name=name)


def test_symlink_escaping_capture_dir_is_rejected(tmp_path, monkeypatch) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.xlsx"
    outside.write_bytes(b"x")
    (root / "link.xlsx").symlink_to(outside)
    monkeypatch.setenv("CAPTURE_DATA_DIR", str(root))
    with pytest.raises(ValueError):
        _run(workbook_name="link.xlsx")
