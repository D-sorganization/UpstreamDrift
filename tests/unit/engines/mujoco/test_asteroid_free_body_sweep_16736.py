"""Zero-mock offline tests for UpstreamDrift#16736 (Run 1 of #16735)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mujoco_humanoid_golf.asteroid_free_body_sweep import (
    AsteroidBooleanCoercionError,
    AsteroidNonFiniteError,
    AsteroidSweepError,
    AsteroidSweepPoint,
    build_free_body_asteroid_xml,
    run_asteroid_free_body_point,
    run_asteroid_mass_offset_sweep,
)

from src.shared.python.biomechanics.two_schema_reporting import (
    ANGULAR_SPEED_SCHEMA_ID,
    ENERGY_TRANSFER_SCHEMA_ID,
    SCHEMA_VERSION,
    validate_record,
)

pytestmark = pytest.mark.unit

THRUST_N = np.array([0.0, 0.0, 150.0])
REF = {"ref_mass_kg": 1200.0, "ref_radii_m": np.array([1.2, 0.9, 0.7])}
BASE = {"mass_ratio": 1.0, "force_line_offset_m": np.array([0.1, 0.0, 0.0])}
BASE |= {"thrust_force_world_n": THRUST_N, "dt_s": 0.001}
BASE |= {"burn_duration_s": 0.20, "coast_duration_s": 0.20, **REF}


def _run(**overrides: Any) -> AsteroidSweepPoint:
    return run_asteroid_free_body_point(**(BASE | overrides))


def test_tv01_zero_offset_pure_translation_and_zero_spin() -> None:
    """r_off = 0 -> zero torque, zero spin, exact impulse closure, no aliasing."""
    offset = np.zeros(3)
    res = _run(force_line_offset_m=offset, burn_duration_s=0.4, coast_duration_s=0.6)
    offset[0] = 9.0  # caller mutation must not leak into the frozen result
    assert res.force_line_offset_m.dtype == np.float64
    assert not np.any(res.force_line_offset_m)
    np.testing.assert_allclose(
        res.delta_linear_momentum_kg_mps, THRUST_N * 0.4, atol=1e-11
    )
    assert res.coast_linear_momentum_drift_kg_mps <= 1e-12
    assert res.coast_angular_momentum_drift_nms <= 1e-12
    assert res.max_external_reaction_norm == 0.0
    assert res.final_angular_speed_radps <= 1e-13
    assert res.report.rotational_energy_share <= 1e-24


def test_tv02_force_line_lever_arm_torque_scaling() -> None:
    """Doubling r_off perpendicular to F doubles angular impulse dL = r x J."""
    kw = {"burn_duration_s": 0.05, "coast_duration_s": 0.25, "dt_s": 0.0005}
    p1 = _run(force_line_offset_m=np.array([0.25, 0.0, 0.0]), **kw)
    p2 = _run(force_line_offset_m=np.array([0.50, 0.0, 0.0]), **kw)
    expected_dl1 = np.cross([0.25, 0.0, 0.0], THRUST_N * 0.05)
    np.testing.assert_allclose(p1.delta_angular_momentum_nms, expected_dl1, rtol=1e-4)
    norms = [np.linalg.norm(p.delta_angular_momentum_nms) for p in (p1, p2)]
    assert np.isclose(norms[1] / norms[0], 2.0, rtol=1e-3)


def test_tv03_mass_ratio_sensitivity_translational_and_rotational_scaling() -> None:
    """Self-similar mass ratio eta scales |dv| ~ eta^-1 and |omega| ~ eta^(-5/3)."""
    sweep = {"mass_ratios": (0.5, 1.0, 2.0), "thrust_force_world_n": THRUST_N, **REF}
    sweep |= {"force_line_offsets_m": (np.zeros(3), np.array([0.30, 0.0, 0.0]))}
    sweep |= {"burn_duration_s": 0.04, "coast_duration_s": 0.20, "dt_s": 0.0005}
    summary = run_asteroid_mass_offset_sweep(**sweep)
    assert len(summary.points) == 6
    pts = {(p.mass_ratio, float(p.force_line_offset_m[0])): p for p in summary.points}
    v = [pts[(eta, 0.0)].final_com_speed_mps for eta in (1.0, 2.0)]
    w = [pts[(eta, 0.3)].final_angular_speed_radps for eta in (1.0, 2.0)]
    assert np.isclose(v[1] / v[0], 2.0**-1.0, rtol=1e-11)
    assert np.isclose(w[1] / w[0], 2.0 ** (-5.0 / 3.0), rtol=1e-3)
    for empty in ({"mass_ratios": ()}, {"force_line_offsets_m": ()}):  # PRE-02
        with pytest.raises(AsteroidSweepError):
            run_asteroid_mass_offset_sweep(**(sweep | empty))


def test_tv04_two_schema_16739_invariants_and_work_energy_closure() -> None:
    """#16739 frame-invariant |omega|, T_trans + T_rot = T_total, work closure."""
    rpt = _run(
        mass_ratio=0.8,
        force_line_offset_m=np.array([0.35, -0.20, 0.10]),
        thrust_force_world_n=np.array([80.0, 60.0, 100.0]),
        burn_duration_s=0.30,
        coast_duration_s=0.30,
    ).report
    assert "upstreamdrift-16739/v1" not in str(rpt)
    assert (rpt.coordinate_frame, rpt.units) == ("z_up_rh", "SI")
    assert rpt.frame_parity_residual_radps <= 1e-12
    angular = validate_record(ANGULAR_SPEED_SCHEMA_ID, rpt.angular_speed_record)
    assert angular["schema_version"] == SCHEMA_VERSION
    assert angular["frame"] == "z_up_rh"
    assert angular["peak_value_rad_s"] == pytest.approx(
        rpt.omega_world_norm_radps, abs=1e-15
    )
    energy = validate_record(ENERGY_TRANSFER_SCHEMA_ID, rpt.energy_transfer_record)
    assert energy["schema_version"] == SCHEMA_VERSION
    assert energy["target_segment"] == "asteroid"
    assert energy["external_work_on_target_j"] == pytest.approx(
        rpt.work_applied_j, abs=1e-12
    )
    assert energy["target_energy_change_j"] == pytest.approx(rpt.t_total_j, abs=1e-12)
    assert np.isclose(rpt.omega_body_norm_radps, rpt.omega_world_norm_radps, atol=1e-12)
    assert np.isclose(rpt.t_total_j, rpt.t_trans_j + rpt.t_rot_j, atol=1e-12)
    assert 0.0 < rpt.rotational_energy_share < 1.0
    assert rpt.work_energy_residual_j <= 1e-10 * max(1.0, rpt.t_total_j)


@pytest.mark.parametrize(
    ("bad", "exc_cls"),
    [
        ({"mass_ratio": True}, AsteroidBooleanCoercionError),
        ({"dt_s": np.bool_(True)}, AsteroidBooleanCoercionError),
        ({"ref_radii_m": np.array([True, True, True])}, AsteroidBooleanCoercionError),
        ({"force_line_offset_m": [True, 0.0, 0.0]}, AsteroidBooleanCoercionError),
        ({"mass_ratio": np.nan}, AsteroidNonFiniteError),
        ({"thrust_force_world_n": [1.0, np.inf, 0.0]}, AsteroidNonFiniteError),
        ({"mass_ratio": 0.0}, AsteroidSweepError),
        ({"dt_s": 0.05}, AsteroidSweepError),
        ({"thrust_force_world_n": np.zeros(3)}, AsteroidSweepError),
        ({"ref_radii_m": [1.0, -1.0, 1.0]}, AsteroidSweepError),
        ({"force_line_offset_m": [0.1, 0.0]}, AsteroidSweepError),
        ({"burn_duration_s": 0.003}, AsteroidSweepError),
        ({"coast_duration_s": 0.0015}, AsteroidSweepError),
        ({"ref_mass_kg": "heavy"}, AsteroidSweepError),
    ],
)
def test_tv05_dbc_fail_closed_pre_coercion_guards(
    bad: dict[str, Any], exc_cls: type[Exception]
) -> None:
    """Reject bool/np.bool_, NaN/Inf, bad shapes and non-physical bounds."""
    with pytest.raises(exc_cls):
        _run(**bad)


def test_tv06_lever_arm_impulse_matches_discrete_applied_torque() -> None:
    """dL equals the trapezoid-in-R applied world angular impulse to 1e-7 rel."""
    res = _run(
        mass_ratio=1.5,
        force_line_offset_m=np.array([0.0, 0.4, -0.2]),
        thrust_force_world_n=np.array([120.0, 0.0, 40.0]),
        burn_duration_s=0.10,
        coast_duration_s=0.05,
    )
    d_l = res.delta_angular_momentum_nms
    err = np.linalg.norm(d_l - res.expected_angular_impulse_nms)
    assert err <= 1e-7 * max(1.0, float(np.linalg.norm(d_l)))
    assert res.max_external_reaction_norm == 0.0


@pytest.mark.parametrize(
    ("mass_kg", "radii_m", "dt_s"),
    [
        (0.0, [1.0, 1.0, 1.0], 0.001),
        (-1.0, [1.0, 1.0, 1.0], 0.001),
        (True, [1.0, 1.0, 1.0], 0.001),
        (np.nan, [1.0, 1.0, 1.0], 0.001),
        (1.0, [1.0, -1.0, 1.0], 0.001),
        (1.0, [1.0, 1.0], 0.001),
        (1.0, [True, 1.0, 1.0], 0.001),
        (1.0, [1.0, np.inf, 1.0], 0.001),
        (1.0, [1.0, 1.0, 1.0], 0.0),
        (1.0, [1.0, 1.0, 1.0], 0.05),
        (1.0, [1.0, 1.0, 1.0], np.bool_(True)),
    ],
)
def test_tv07_build_xml_dbc_fail_closed(mass_kg: Any, radii_m: Any, dt_s: Any) -> None:
    """Public XML builder rejects bool/NaN/bad-shape/non-positive inputs."""
    with pytest.raises(AsteroidSweepError):
        build_free_body_asteroid_xml(mass_kg, radii_m, dt_s)


def test_tv07_build_xml_valid_inputs_render_mass_and_dt() -> None:
    xml = build_free_body_asteroid_xml(1200.0, np.array([1.2, 0.9, 0.7]), 0.001)
    assert 'mass="1200.0"' in xml
    assert 'timestep="0.001"' in xml
