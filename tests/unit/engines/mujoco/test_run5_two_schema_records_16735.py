"""Run 5 angular speeds reported as #16739 Schema A records (#16735)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")

from mujoco_humanoid_golf.run5_two_schema_records import (  # noqa: E402
    DEFAULT_RUN5_SCHEMA_SETTINGS,
    Run5SchemaSettings,
    run5_angular_speed_records,
    run5_control_angular_speed_records,
)
from mujoco_humanoid_golf.verification_runs_2_4_5 import (  # noqa: E402
    DT_S,
    SEGMENTS,
    VerificationRunError,
    simulate_swing,
)

from src.shared.python.biomechanics.two_schema_reporting import (  # noqa: E402
    ANGULAR_SPEED_SCHEMA_ID,
    canonical_sha256,
    validate_record,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

DT = 0.01


def _omega() -> np.ndarray:
    """Three segments spinning about world z with peaks at steps 2, 5 and 7 of 10."""
    steps = np.arange(10)
    omega = np.zeros((10, 3, 3))
    for k, peak_step in enumerate((2, 5, 7)):
        omega[:, k, 2] = (k + 1.0) * np.exp(-((steps - peak_step) ** 2) / 4.0)
    omega[:, 0, 0] = 0.1  # off-axis torso component
    return omega


def _by_segment(records: tuple[dict, ...]) -> dict[tuple[str, str, str], dict]:
    return {(r["segment"], r["rate_kind"], r["quantity"]): r for r in records}


def test_absolute_norm_and_signed_records_report_peaks_relative_to_impact() -> None:
    omega = _omega()
    records = _by_segment(run5_angular_speed_records(omega, DT))
    club = records[("club", "absolute", "norm")]
    assert club["peak_value_rad_s"] == pytest.approx(3.0)
    # Step k is the state after k+1 steps; the last step is impact (t = 0).
    assert club["peak_time_s"] == pytest.approx((7 + 1 - 10) * DT)
    assert club["frame"] == "z_up_rh" and club["axis"] is None
    torso = records[("torso", "absolute", "norm")]
    assert torso["peak_value_rad_s"] == pytest.approx(math.hypot(0.1, 1.0))
    signed = records[("arm", "absolute", "signed_component")]
    assert signed["axis"] == "z"
    assert signed["peak_value_rad_s"] == pytest.approx(2.0)


def test_relative_records_are_distal_minus_proximal() -> None:
    omega = _omega()
    records = _by_segment(run5_angular_speed_records(omega, DT))
    relative = records[("club_rel_arm", "relative", "norm")]
    expected = np.linalg.norm(omega[:, 2] - omega[:, 1], axis=1)
    assert relative["peak_value_rad_s"] == pytest.approx(float(expected.max()))
    assert ("arm_rel_torso", "relative", "norm") in records
    assert ("torso_rel_world", "relative", "norm") not in records


def test_every_record_is_canonical_schema_a_and_hash_stable() -> None:
    records = run5_angular_speed_records(_omega(), DT)
    assert len(records) == 3 * 2 + 2
    for record in records:
        assert validate_record(ANGULAR_SPEED_SCHEMA_ID, record) == record
    again = run5_angular_speed_records(_omega(), DT)
    assert [canonical_sha256(r) for r in records] == [
        canonical_sha256(r) for r in again
    ]


def test_negative_signed_axis_flips_the_component() -> None:
    settings = dataclasses.replace(DEFAULT_RUN5_SCHEMA_SETTINGS, signed_axis="-z")
    omega = -_omega()
    records = _by_segment(run5_angular_speed_records(omega, DT, settings=settings))
    assert records[("club", "absolute", "signed_component")]["axis"] == "-z"
    assert records[("club", "absolute", "signed_component")][
        "peak_value_rad_s"
    ] == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("omega", "dt"),
    [
        (np.zeros((10, 2, 3)), DT),  # wrong segment count
        (np.zeros((1, 3, 3)), DT),  # fewer than two steps
        (np.full((10, 3, 3), np.nan), DT),
        (np.full((10, 3, 3), np.inf), DT),
        (np.zeros((10, 3, 3), dtype=bool), DT),
        ("not an array", DT),
        (np.zeros((10, 3, 3)), 0.0),
        (np.zeros((10, 3, 3)), math.inf),
        (np.zeros((10, 3, 3)), True),
        (np.zeros((10, 3, 3)), "0.01"),
    ],
)
def test_bad_inputs_raise_explicitly(omega: object, dt: object) -> None:
    with pytest.raises(VerificationRunError):
        run5_angular_speed_records(omega, dt)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "change",
    [
        {"signed_axis": "w"},
        {"time_origin": ""},
        {"filtering": "naïve"},
        {"ground_mode": "ice"},
        {"triangle_atol_rad_s": -1.0},
        {"triangle_atol_rad_s": math.nan},
        {"triangle_atol_rad_s": True},
    ],
)
def test_bad_settings_are_rejected(change: dict[str, object]) -> None:
    with pytest.raises(VerificationRunError):
        Run5SchemaSettings(**change)  # type: ignore[arg-type]
    with pytest.raises(VerificationRunError):
        run5_angular_speed_records(_omega(), DT, settings="x")  # type: ignore[arg-type]


def test_control_swing_records_match_the_run5_trajectory() -> None:
    records = _by_segment(run5_control_angular_speed_records())
    swing = simulate_swing(DEFAULT_RUN5_SCHEMA_SETTINGS.ground_mode, DT_S)
    magnitudes = np.linalg.norm(swing.omega_world_radps, axis=2)
    for k, name in enumerate(SEGMENTS):
        record = records[(name, "absolute", "norm")]
        assert record["peak_value_rad_s"] == pytest.approx(
            float(magnitudes[:, k].max())
        )
        assert -magnitudes.shape[0] * DT_S < record["peak_time_s"] <= 0.0
