"""GRF plausibility gate and output labels (#18311 WP1, #18313).

Synthetic public fixtures only. A smooth synthetic swing must pass as
``GRF_PLAUSIBLE``; noisy, drifting, friction-violating, and rate-scaled
series must fail as ``GRF_UNVERIFIED``; an assumed time base must carry
``ASSUMED_TIMEBASE`` and block certification even when the gates pass.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.biomechanics.grf_cop_physics import GrfCopContractError
from src.shared.python.biomechanics.grf_plausibility import (
    _oscillation_count,
    evaluate_ground_reaction_plausibility,
    load_grf_plausibility_thresholds,
)

pytestmark = pytest.mark.unit

FS_HZ = 240.0
MASS_KG = 75.0
G = 9.80665
BW = MASS_KG * G
T_S = 1.2


def _smooth_swing(n: int = 289) -> tuple[np.ndarray, np.ndarray]:
    """Single-hump vertical force, gentle horizontal load, smooth COM path."""
    t = np.linspace(0.0, T_S, n)
    hump = np.sin(np.pi * t / T_S) ** 2
    force = np.column_stack(
        (
            0.08 * BW * np.sin(2.0 * np.pi * t / T_S),
            0.05 * BW * np.sin(2.0 * np.pi * t / T_S),
            BW * (1.0 + 0.45 * hump),
        )
    )
    com = np.column_stack(
        (
            0.03 * np.sin(2.0 * np.pi * t / T_S),
            0.02 * (1.0 - np.cos(2.0 * np.pi * t / T_S)),
            1.0 + 0.04 * np.sin(2.0 * np.pi * t / T_S) ** 2,
        )
    )
    return force, com


def _evaluate(force, com, **kwargs):
    kwargs.setdefault("body_mass_kg", MASS_KG)
    kwargs.setdefault("sample_rate_hz", FS_HZ)
    kwargs.setdefault("timebase", "measured")
    return evaluate_ground_reaction_plausibility(force, com, **kwargs)


def test_smooth_synthetic_swing_passes_as_plausible_never_verified() -> None:
    force, com = _smooth_swing()
    report = _evaluate(force, com)
    assert report.passed is True
    assert report.primary_label == "GRF_PLAUSIBLE"
    assert report.labels == ("GRF_PLAUSIBLE",)
    assert "VERIFIED" not in report.primary_label.replace("GRF_UNVERIFIED", "")
    assert report.blocked_as_forward_dynamics_reference is False
    assert report.certification_blocked is False
    # Mandatory reports beyond a bare vertical range.
    assert report.vertical_min_bw >= 1.0
    assert 1.4 < report.vertical_max_bw < 1.5
    assert report.horizontal_peak_bw < 0.2
    assert report.oscillation_count <= 3
    assert report.root_jerk_max_m_s3 < 50.0


def test_noisy_force_and_com_fail_as_unverified() -> None:
    force, com = _smooth_swing()
    rng = np.random.default_rng(18313)
    noisy_force = force + rng.normal(0.0, 0.35 * BW, force.shape)
    noisy_com = com + rng.normal(0.0, 0.01, com.shape)
    report = _evaluate(noisy_force, noisy_com)
    assert report.passed is False
    assert report.primary_label == "GRF_UNVERIFIED"
    assert report.blocked_as_forward_dynamics_reference is True
    assert report.certification_blocked is True
    failed = {c.name for c in report.checks if not c.passed}
    assert failed  # at least one physical/plausibility gate fired
    jerk_check = next(c for c in report.checks if c.name == "root_jerk")
    assert jerk_check.passed is False
    assert report.oscillation_count > 3 or report.root_jerk_max_m_s3 >= 50.0


def test_drift_to_negative_vertical_force_fails_nonnegative_gate() -> None:
    force, com = _smooth_swing()
    drift = np.linspace(0.0, -1.8 * BW, force.shape[0])
    force = force.copy()
    force[:, 2] += drift
    report = _evaluate(force, com)
    assert report.passed is False
    check = next(c for c in report.checks if c.name == "vertical_nonnegative")
    assert check.passed is False
    assert report.vertical_min_bw < 0.0


def test_drift_upward_exceeding_vertical_max_fails() -> None:
    force, com = _smooth_swing()
    force = force.copy()
    force[:, 2] += np.linspace(0.0, 2.5 * BW, force.shape[0])
    report = _evaluate(force, com)
    assert report.passed is False
    check = next(c for c in report.checks if c.name == "vertical_max_bw")
    assert check.passed is False


def test_friction_cone_violation_fails() -> None:
    force, com = _smooth_swing()
    force = force.copy()
    force[:, 0] = 1.5 * force[:, 2]  # required mu 1.5 > provisional bound
    report = _evaluate(force, com)
    assert report.passed is False
    check = next(c for c in report.checks if c.name == "friction_cone")
    assert check.passed is False
    assert report.friction_required_peak > 1.2


def test_assumed_timebase_blocks_certification_but_keeps_pass_label() -> None:
    force, com = _smooth_swing()
    report = _evaluate(force, com, timebase="assumed")
    assert report.passed is True
    assert report.labels == ("GRF_PLAUSIBLE", "ASSUMED_TIMEBASE")
    assert report.certification_blocked is True
    assert report.blocked_as_forward_dynamics_reference is False


def test_rate_error_scales_force_out_of_range_and_assumed_blocks() -> None:
    # Force derived with a 4x-too-high rate from the same COM curvature
    # scales the dynamic part by 16x: the vertical peak leaves the gate.
    force, com = _smooth_swing()
    scaled = force.copy()
    scaled[:, 2] = BW + (scaled[:, 2] - BW) * 16.0
    report = _evaluate(scaled, com, timebase="assumed")
    assert report.passed is False
    assert report.primary_label == "GRF_UNVERIFIED"
    assert "ASSUMED_TIMEBASE" in report.labels
    assert report.blocked_as_forward_dynamics_reference is True


def test_cop_outside_foot_hull_is_report_only_not_a_gate_failure() -> None:
    force, com = _smooth_swing()
    n = force.shape[0]
    cop = np.tile(np.array([[5.0, 5.0]]), (n, 1))  # far outside the hull
    hull = [(-0.15, -0.1), (0.15, -0.1), (0.15, 0.25), (-0.15, 0.25)]
    report = _evaluate(force, com, cop_xy=cop, foot_hull_xy=hull)
    assert report.passed is True  # CoP report-only until validated (#18313)
    assert report.cop is not None
    assert report.cop.status == "report_only"
    assert report.cop.inside_fraction == 0.0
    assert report.cop.min_signed_margin_m < 0.0


def test_cop_inside_foot_hull_reports_inside() -> None:
    force, com = _smooth_swing()
    n = force.shape[0]
    cop = np.tile(np.array([[0.0, 0.05]]), (n, 1))
    hull = [(-0.15, -0.1), (0.15, -0.1), (0.15, 0.25), (-0.15, 0.25)]
    report = _evaluate(force, com, cop_xy=cop, foot_hull_xy=hull)
    assert report.cop is not None
    assert report.cop.inside_fraction == 1.0
    assert report.cop.min_signed_margin_m > 0.0


def test_labels_travel_with_output_payload() -> None:
    force, com = _smooth_swing()
    report = _evaluate(force, com, timebase="assumed")
    payload = report.apply_labels({"force_n": [[0.0, 0.0, 1.0]]})
    assert payload["grf_labels"] == ["GRF_PLAUSIBLE", "ASSUMED_TIMEBASE"]
    assert payload["grf_plausibility"]["primary_label"] == "GRF_PLAUSIBLE"
    dumped = report.to_dict()
    assert dumped["labels"] == ["GRF_PLAUSIBLE", "ASSUMED_TIMEBASE"]
    assert dumped["thresholds_status"] == "provisional"
    assert dumped["thresholds_version"] == 1


def test_thresholds_are_versioned_provisional_settings_file() -> None:
    thresholds = load_grf_plausibility_thresholds()
    assert thresholds.schema_version == 1
    assert thresholds.status == "provisional"
    assert thresholds.vertical_max_bw > 1.0
    assert thresholds.friction_mu_max > 0.0


@pytest.mark.parametrize(
    ("mass", "rate", "timebase"),
    [
        (True, FS_HZ, "measured"),
        (MASS_KG, float("nan"), "measured"),
        (MASS_KG, float("inf"), "measured"),
        (0.0, FS_HZ, "measured"),
        (-1.0, FS_HZ, "measured"),
        (MASS_KG, 0.0, "measured"),
        (MASS_KG, FS_HZ, "guessed"),
        (MASS_KG, FS_HZ, True),
    ],
)
def test_scalar_contract_rejects_bool_nonfinite_and_bad_timebase(
    mass, rate, timebase
) -> None:
    force, com = _smooth_swing()
    with pytest.raises(GrfCopContractError):
        evaluate_ground_reaction_plausibility(
            force, com, body_mass_kg=mass, sample_rate_hz=rate, timebase=timebase
        )


def test_series_contract_rejects_mismatch_nan_and_short_series() -> None:
    force, com = _smooth_swing()
    with pytest.raises(GrfCopContractError):
        _evaluate(force, com[:-1])
    bad = force.copy()
    bad[0, 0] = math.nan
    with pytest.raises(GrfCopContractError):
        _evaluate(bad, com)
    with pytest.raises(GrfCopContractError):
        _evaluate(force[:4], com[:4])
    with pytest.raises(GrfCopContractError):
        _evaluate(force[:, :2], com)


def test_cyclic_nested_input_raises_contract_error_not_recursion() -> None:
    force, com = _smooth_swing()
    cyclic: list = []
    cyclic.append(cyclic)
    with pytest.raises(GrfCopContractError):
        _evaluate(cyclic, com)
    with pytest.raises(GrfCopContractError):
        _evaluate(force, cyclic)


def test_fully_unloaded_horizontal_force_fails_friction_cone() -> None:
    _, com = _smooth_swing()
    force = np.column_stack(
        (
            np.full(com.shape[0], 0.9 * BW),
            np.zeros(com.shape[0]),
            np.zeros(com.shape[0]),
        )
    )
    report = _evaluate(force, com)
    assert report.passed is False
    assert report.primary_label == "GRF_UNVERIFIED"
    check = next(c for c in report.checks if c.name == "friction_cone")
    assert check.passed is False
    assert (
        report.friction_required_peak
        > load_grf_plausibility_thresholds().friction_mu_max
    )


def test_lightly_loaded_horizontal_force_fails_friction_cone() -> None:
    _, com = _smooth_swing()
    force = np.column_stack(
        (
            np.full(com.shape[0], 0.9 * BW),
            np.zeros(com.shape[0]),
            np.full(com.shape[0], 0.04 * BW),
        )
    )
    report = _evaluate(force, com)
    assert report.passed is False
    check = next(c for c in report.checks if c.name == "friction_cone")
    assert check.passed is False


def test_unloaded_segment_with_large_horizontal_force_fails_friction_cone() -> None:
    force, com = _smooth_swing()
    force = force.copy()
    force[:40] = [0.9 * BW, 0.0, 0.0]
    report = _evaluate(force, com)
    assert report.passed is False
    check = next(c for c in report.checks if c.name == "friction_cone")
    assert check.passed is False


def test_unloaded_segment_within_tolerance_passes_friction_cone() -> None:
    force, com = _smooth_swing()
    force = force.copy()
    force[:40] = [0.02 * BW, 0.0, 0.0]
    report = _evaluate(force, com)
    check = next(c for c in report.checks if c.name == "friction_cone")
    assert check.passed is True


def test_alternating_com_jitter_fails_root_jerk_gate() -> None:
    force, com = _smooth_swing()
    jittered = com.copy()
    signs = np.where(np.arange(com.shape[0]) % 2 == 0, 1.0, -1.0)
    jittered[:, 2] += 0.10 * signs
    report = _evaluate(force, jittered)
    assert report.passed is False
    check = next(c for c in report.checks if c.name == "root_jerk")
    assert check.passed is False
    assert report.root_jerk_max_m_s3 > 10 * check.threshold


def test_wrong_sample_rate_fails_root_jerk_gate_directly() -> None:
    force, com = _smooth_swing()
    report = _evaluate(force, com, sample_rate_hz=1.5 * FS_HZ)
    assert report.passed is False
    check = next(c for c in report.checks if c.name == "root_jerk")
    assert check.passed is False


def test_shared_row_object_is_not_cyclic() -> None:
    force_row = [0.0, 0.0, BW]
    com_row = [0.0, 0.0, 1.0]
    report = _evaluate([force_row] * 64, [com_row] * 64)
    assert report.passed is True
    assert report.primary_label == "GRF_PLAUSIBLE"


def test_missing_status_in_settings_raises_contract_error(tmp_path) -> None:
    shipped = (
        Path(__file__).resolve().parents[3]
        / "src"
        / "config"
        / ("grf_plausibility_thresholds.v1.json")
    )
    raw = json.loads(shipped.read_text(encoding="utf-8"))
    del raw["status"]
    bad = tmp_path / "thresholds.json"
    bad.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(GrfCopContractError):
        load_grf_plausibility_thresholds(bad)


def test_oscillation_count_monotone_and_reversals() -> None:
    assert _oscillation_count(np.array([1.0, 0.9, 0.8]), 0.05) == 0
    assert _oscillation_count(np.array([0.8, 0.9, 1.0]), 0.05) == 0
    assert _oscillation_count(np.array([1.0, 1.45, 1.0]), 0.05) == 1
    assert _oscillation_count(np.array([1.0, 0.5, 1.0, 0.5]), 0.05) == 2


def test_cop_without_hull_or_mismatched_cop_rejected() -> None:
    force, com = _smooth_swing()
    n = force.shape[0]
    cop = np.zeros((n, 2))
    with pytest.raises(GrfCopContractError):
        _evaluate(force, com, cop_xy=cop)
    hull = [(-0.1, -0.1), (0.1, -0.1), (0.1, 0.2), (-0.1, 0.2)]
    with pytest.raises(GrfCopContractError):
        _evaluate(force, com, cop_xy=cop[:-1], foot_hull_xy=hull)
    with pytest.raises(GrfCopContractError):
        _evaluate(force, com, cop_xy=cop, foot_hull_xy=hull[:2])
