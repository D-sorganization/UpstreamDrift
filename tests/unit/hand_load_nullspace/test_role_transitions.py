from __future__ import annotations

import ast
import inspect
from typing import Any

import numpy as np
import pytest

from src.shared.python.hand_load_nullspace import role_transitions as rt_mod
from src.shared.python.hand_load_nullspace.role_transitions import (
    ClubGripFrame,
    RoleTransitionError,
    TransitionConfig,
    TransitionKind,
    detect_role_transitions,
)

pytestmark = pytest.mark.unit


def _canonical_frame() -> ClubGripFrame:
    x, y, z = np.eye(3)
    return ClubGripFrame(z, x, y)


def test_club_grip_frame_so3_invariant_and_rejections() -> None:
    frame = _canonical_frame()
    rot = np.column_stack([frame.e_shaft, frame.e_plane_normal, frame.e_release])
    assert abs(np.linalg.det(rot) - 1.0) <= 1e-9
    assert np.linalg.norm(rot.T @ rot - np.eye(3), ord="fro") <= 1e-9

    x, y, z = np.eye(3)
    for normal, release in [(x, -y), (x + 0.5 * z, y)]:
        with pytest.raises(RoleTransitionError, match="INVALID_SO3_FRAME"):
            ClubGripFrame(z, normal, release)


@pytest.mark.parametrize("fs_hz", [96.0, 240.0, 1000.0])
def test_detects_all_three_event_types_across_sample_rates(fs_hz: float) -> None:
    t: np.ndarray = np.arange(0.0, 0.30, 1.0 / fs_hz, dtype=np.float64)
    m_ztcf, m_zvcf, omega, f_hand = np.zeros((4, t.size, 3))

    # (a) Dominance crossover near t=0.10 s: |M_ZTCF| drops from 20 to 2, |M_ZVCF| rises -2 to -20
    m_ztcf[:, 1] = np.where(t < 0.10, 20.0, 2.0)
    m_zvcf[:, 1] = np.where(t < 0.10, -2.0, -20.0)
    # (b) Signed release-power reversal: omega_rel = +5 -> P_rel = +90 W then -90 W at t=0.10 s
    omega[:, 1] = 5.0
    # (c) Axial (e_shaft=z) flips at 0.15 s; transverse (e_plane_normal=x) flips at 0.20 s
    f_hand[:, 2] = np.where(t < 0.15, 40.0, -40.0)
    f_hand[:, 0] = np.where(t < 0.20, -30.0, 30.0)

    events = detect_role_transitions(
        timestamps_s=t,
        frame=[_canonical_frame()] * t.size,
        m_ztcf_nm=m_ztcf,
        m_zvcf_nm=m_zvcf,
        omega_club_rad_s=omega,
        f_hand_n=f_hand,
        config=TransitionConfig(dwell_ms=15.0),
    )
    assert len(events) == 4
    by_kind = {e.kind: e for e in events}
    assert set(by_kind) == set(TransitionKind)
    dom = by_kind[TransitionKind.DOMINANCE_CROSSOVER]
    assert dom.from_role == "ztcf_dominant" and dom.to_role == "zvcf_dominant"
    assert dom.m_ztcf_rel_nm == pytest.approx(2.0, abs=1e-9)
    assert dom.m_zvcf_rel_nm == pytest.approx(-20.0, abs=1e-9)
    assert dom.dominance_index == pytest.approx((2.0 - 20.0) / 22.0, abs=1e-9)
    assert dom.confirmed_frame_index == np.searchsorted(
        t, dom.timestamp_s + 0.015 - 1e-12
    )
    assert dom.dwell_elapsed_ms >= 15.0 - 1e-9
    assert abs(dom.timestamp_s - 0.10) <= (1.0 / fs_hz) + 1e-9

    pwr = by_kind[TransitionKind.RELEASE_POWER_REVERSAL]
    assert pwr.from_role == "assisting" and pwr.to_role == "opposing"
    assert by_kind[TransitionKind.AXIAL_FORCE_REVERSAL].from_role == "push"
    assert by_kind[TransitionKind.TRANSVERSE_FORCE_REVERSAL].to_role == "push"


def test_no_double_trigger_on_noisy_chatter_and_empty_returns_empty_tuple() -> None:
    t: np.ndarray = np.arange(0.0, 0.25, 0.001, dtype=np.float64)  # 1000 Hz
    m_ztcf, m_zvcf, omega, f_hand = np.zeros((4, t.size, 3))

    # Steady state + 5 ms sub-dwell glitch (< 15 ms dwell) + near-zero noise
    m_ztcf[:, 1] = 10.0
    m_zvcf[:, 1] = 1.0
    m_zvcf[80:85, 1] = 25.0  # 5 ms spike: must NOT trigger
    omega[:, 1] = 2.0
    f_hand[:, 2] = 0.2 * np.sin(2.0 * np.pi * 60.0 * t)  # sub-hysteresis chatter

    events = detect_role_transitions(
        timestamps_s=t,
        frame=_canonical_frame(),
        m_ztcf_nm=m_ztcf,
        m_zvcf_nm=m_zvcf,
        omega_club_rad_s=omega,
        f_hand_n=f_hand,
        config=TransitionConfig(dwell_ms=15.0),
    )
    assert events == ()


def test_near_zero_moment_floor_suppresses_dominance_crossover() -> None:
    t: np.ndarray = np.arange(0.0, 0.25, 0.001, dtype=np.float64)
    m_ztcf, m_zvcf, omega, f_hand = np.zeros((4, t.size, 3))

    # Sustained sign flip below moment_noise_floor_nm (0.50 N*m): must not trigger.
    m_ztcf[:, 1] = np.where(t < 0.10, 0.20, 0.02)
    m_zvcf[:, 1] = np.where(t < 0.10, 0.02, 0.20)

    events = detect_role_transitions(
        timestamps_s=t,
        frame=_canonical_frame(),
        m_ztcf_nm=m_ztcf,
        m_zvcf_nm=m_zvcf,
        omega_club_rad_s=omega,
        f_hand_n=f_hand,
        config=TransitionConfig(dwell_ms=15.0, moment_noise_floor_nm=0.50),
    )
    assert events == ()


@pytest.mark.parametrize(
    ("kwargs", "expected_code"),
    [
        ({"config": None}, "INVALID_CONFIG"),
        ({"frame": iter(())}, "SHAPE_MISMATCH"),
        ({"frame": 42}, "SHAPE_MISMATCH"),
        ({"frame": "abcd"}, "SHAPE_MISMATCH"),
        ({"timestamps_s": np.array([])}, "EMPTY_SERIES"),
        ({"timestamps_s": np.array([0.0])}, "NON_MONOTONIC_TIMESTAMPS"),
        ({"metadata": []}, "INVALID_METADATA"),
        ({"metadata": {1: "x"}}, "INVALID_METADATA"),
        ({"metadata": {"x": [np.inf]}}, "INVALID_METADATA"),
        (
            {"timestamps_s": np.array([0.0, 0.01, 0.01, 0.02])},
            "NON_MONOTONIC_TIMESTAMPS",
        ),
        ({"timestamps_s": np.array([0.0, np.nan, 0.02, 0.03])}, "NON_FINITE_VALUE"),
        ({"m_ztcf_nm": np.full((4, 3), np.inf)}, "NON_FINITE_VALUE"),
        ({"f_hand_n": np.ones((4, 3), dtype=np.bool_)}, "INVALID_NUMERIC_TYPE"),
    ],
)
def test_edge_case_rejections(kwargs: dict[str, Any], expected_code: str) -> None:
    base: dict[str, Any] = {
        "timestamps_s": np.array([0.0, 0.01, 0.02, 0.03], dtype=np.float64),
        "frame": _canonical_frame(),
        "m_ztcf_nm": np.ones((4, 3), dtype=np.float64),
        "m_zvcf_nm": np.zeros((4, 3), dtype=np.float64),
        "omega_club_rad_s": np.ones((4, 3), dtype=np.float64),
        "f_hand_n": np.ones((4, 3), dtype=np.float64),
    }
    base.update(kwargs)
    with pytest.raises(RoleTransitionError) as exc_info:
        detect_role_transitions(**base)
    assert exc_info.value.code == expected_code


def test_cyclic_metadata_and_ast_zero_assert_hygiene() -> None:
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    deep: dict[str, Any] = {}
    for _ in range(rt_mod.MAX_DEPTH):
        deep = {"child": deep}
    for obj in (deep, cyclic):
        with pytest.raises(RoleTransitionError, match="CYCLIC_OR_DEEP_METADATA"):
            rt_mod._validate_metadata(obj)
    rt_mod._validate_metadata(deep["child"])

    tree = ast.parse(inspect.getsource(rt_mod))
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(tree))
    assert not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
        for n in ast.walk(tree)
    )


@pytest.mark.parametrize(
    "value", [0, -5, True, np.bool_(True), np.nan, np.inf, 10**400]
)
def test_config_rejects_invalid_settings_at_construction(value: Any) -> None:
    with pytest.raises(RoleTransitionError, match="INVALID_CONFIG"):
        TransitionConfig(dwell_ms=value)
    with pytest.raises(RoleTransitionError, match="INVALID_CONFIG"):
        TransitionConfig(force_hysteresis_n=value)


def test_numeric_array_avoids_object_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = np.asarray

    def checked(data: Any, dtype: Any = None) -> np.ndarray:
        assert dtype is not object
        return original(data, dtype=dtype)

    data = np.eye(3)
    monkeypatch.setattr(np, "asarray", checked)
    frame = ClubGripFrame(*data)
    data[0, 0] = 0
    assert frame.e_shaft[0] == 1
