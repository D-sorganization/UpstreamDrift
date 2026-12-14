"""Failing-first zero-mock DbC & parity suite for UpstreamDrift#15794."""

import dataclasses
import numpy as np
import pytest

pytestmark = pytest.mark.unit

from src.shared.python.physics import cross_engine_parity_contract as M  # noqa: E402

B, S, E = M.CanonicalBodyInertiaV1, M.SimulationOutputV1, M.evaluate_cross_engine_parity
Cap = M.CapabilityMatrixCellV2


def _a(v):
    return np.array(v, dtype=np.float64)


def _tol():
    vals = (1e-4, 1e-3, 1e-3, 1e-2, 1e-3, 2e-3, 1e-2, 3e-2, 1e-2, 50.0)
    return M.ParityToleranceSpecV1("core_four_engine_v1", "parity_tolerances_v1", *vals)


def _body(mass, diag, com=None):
    return B("b", mass, _a(com or [0.0] * 3), np.diag(_a(diag)))


def _eval(eng, tc, pos, ang):
    names = ("pos_err_m", "ang_err_rad", "tau_ref_nm", "tau_cand_nm")
    vals = (_a(pos), _a(ang), _a([0.002, -0.001, 0.0]), _a(tc))
    return E("mujoco", eng, _tol(), **dict(zip(names, vals, strict=True)))


def test_tv01_quaternion_and_inertia_spd():
    q = _a([0.5, 0.5, -0.5, 0.5])
    cpos, cneg = M.canonicalize_quaternion_wxyz(q), M.canonicalize_quaternion_wxyz(-q)
    np.testing.assert_allclose(cpos, cneg, rtol=0.0, atol=1e-15)
    assert cpos[0] > 0.0
    M.verify_spatial_inertia_spd(_body(12.5, [0.24, 0.21, 0.09], [0.0, 0.01, 0.18]))
    with pytest.raises(M.CrossEngineParityContractError, match="triangle"):
        M.verify_spatial_inertia_spd(_body(2.0, [0.04, 0.04, 0.20]))


def test_tv02_kinematic_and_id_floor_gates():
    ok = _eval("pinocchio", [0.002005, -0.001004, 0.0], [8e-5, 9e-5], [8e-4, 9e-4])
    assert ok.passed is True and ok.id_rel_l2_floored <= 1.0e-3
    bad = _eval("opensim", [0.00202, -0.001, 0.0], [5e-5], [5e-4])
    assert bad.passed is False and "id_rel_l2_floored" in bad.failed_metrics


def test_tv03_grip_flex_shaft_and_cop_gates():
    v = E(
        "mujoco",
        "drake",
        _tol(),
        grip_closure_err_m=7e-4,
        tip_deflection_err_m=1.5e-3,
        modal_freqs_ref_hz=_a([4.20, 26.32]),
        modal_freqs_cand_hz=_a([4.23, 26.15]),
        fz_ref_n=_a([10.0, 120.0, 350.0]),
        fz_cand_n=_a([10.2, 121.5, 345.0]),
        cop_ref_m=_a([[0.0, 0.0], [0.10, 0.02], [0.12, 0.03]]),
        cop_cand_m=_a([[0.08, 0.0], [0.104, 0.023], [0.125, 0.026]]),
    )
    assert v.passed is True and v.cop_rms_m <= 0.010


def test_tv04_simulation_output_split():
    z = np.zeros((2, 3))
    out = S("mujoco", "a" * 64, "f", "t", "z_up_rh", _a([0.0, 0.002]), z, z, z, z)
    with pytest.raises(dataclasses.FrozenInstanceError):
        out.engine_id = "x"  # type: ignore[misc]
    assert not isinstance(out, M.DynamicsQueryProtocol)


def _cell(eng, st, rec="", age=0, issue=""):
    fx = "capture_a_driver_v2" if rec else ""
    names = ("fixture_id", "receipt_sha256", "linked_issue", "release_age")
    return Cap(
        "inverse_dynamics_torque",
        eng,
        st,
        "core_four_engine_v1",
        **dict(zip(names, (fx, rec, issue, age), strict=True)),
    )


def test_tv05_capability_matrix_expiry():
    cells = [
        _cell("mujoco", "verified", "b" * 64),
        _cell("drake", "claimed", age=2),
        _cell("pinocchio", "verified", "c" * 64),
        _cell("opensim", "unsupported", issue="#15793"),
    ]
    M.validate_capability_matrix_v2(cells)
    cells[1] = dataclasses.replace(cells[1], release_age=3)
    with pytest.raises(M.CrossEngineParityContractError, match="expired"):
        M.validate_capability_matrix_v2(cells)


def test_tv06_missing_engine_rejected():
    with pytest.raises(M.CrossEngineParityContractError, match="opensim"):
        M.validate_capability_matrix_v2([_cell("mujoco", "verified", "d" * 64)])


def test_tv07_bool_and_nonfinite_rejected():
    with pytest.raises(M.CrossEngineParityContractError):
        _body(True, [1.0, 1.0, 1.0])
    with pytest.raises(M.CrossEngineParityContractError):
        M.canonicalize_quaternion_wxyz(_a([1.0, np.nan, 0.0, 0.0]))


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), True, "0.02", 0.0])
def test_tv08_tolerance_must_be_finite_positive_real(bad):
    with pytest.raises(M.CrossEngineParityContractError):
        dataclasses.replace(_tol(), pos_m=bad)


def test_tv09_net_impulse_gate_and_fz_cop_length_contract():
    ref = _a([[0.0, 0.0, 90.0], [0.0, 0.0, 120.0]])
    ok = E(
        "mujoco",
        "drake",
        _tol(),
        net_impulse_ref_ns=ref,
        net_impulse_cand_ns=_a([[0.5, 0.2, 90.5], [0.3, -0.1, 120.4]]),
    )
    assert ok.passed is True
    bad = E(
        "mujoco",
        "drake",
        _tol(),
        net_impulse_ref_ns=ref,
        net_impulse_cand_ns=_a([[0.0, 0.0, 90.0], [0.0, 0.0, 125.0]]),
    )
    assert bad.passed is False and "net_impulse_rel" in bad.failed_metrics
    with pytest.raises(M.CrossEngineParityContractError, match="length"):
        E(
            "mujoco",
            "drake",
            _tol(),
            fz_ref_n=_a([10.0, 120.0]),
            fz_cand_n=_a([10.2, 121.5]),
            cop_ref_m=_a([[0.0, 0.0], [0.10, 0.02], [0.12, 0.03]]),
            cop_cand_m=_a([[0.08, 0.0], [0.104, 0.023], [0.125, 0.026]]),
        )


def test_tv10_unknown_metric_keyword_rejected():
    with pytest.raises(M.CrossEngineParityContractError, match="unknown"):
        E("mujoco", "drake", _tol(), pos_error_m=_a([10.0]))


def test_tv11_empty_evaluation_cannot_pass():
    with pytest.raises(M.CrossEngineParityContractError, match="no metrics"):
        E("mujoco", "drake", _tol())


def test_tv12_signed_error_magnitudes_are_compared():
    assert E("mujoco", "drake", _tol(), pos_err_m=_a([-5.0])).passed is False
    v = E("mujoco", "drake", _tol(), grip_closure_err_m=-1.0)
    assert v.passed is False and "grip_closure_m" in v.failed_metrics
