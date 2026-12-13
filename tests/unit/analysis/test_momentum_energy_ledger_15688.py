"""Failing-first contract and physics tests for UpstreamDrift#15688 (TV-01..TV-08)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from src.shared.python.physics.momentum_energy_ledger import (
    LedgerConservationError,
    LedgerContractError,
    LedgerFabricatedFrameError,
    LedgerNonFiniteError,
    LedgerUnitError,
    MomentumEnergyFrame,
    MomentumEnergyLedger,
    build_momentum_energy_ledger,
    verify_ledger_invariants,
)

G_Z, Z3 = -9.80665, np.zeros(3, dtype=np.float64)
SI_UNITS = {
    "energy": "J",
    "angular_momentum": "N*m*s",
    "power": "W",
    "linear_momentum": "kg*m/s",
}


def _frame(k: int, dt: float = 0.01, **over: object) -> MomentumEnergyFrame:
    vals: dict[str, object] = {
        "time_s": k * dt,
        "source_step_index": k,
        "is_interpolated": False,
        "t_trans_j": 0.0,
        "t_rot_j": 0.0,
        "v_pot_j": 0.0,
        "p_lin_kg_m_s": Z3.copy(),
        "l_com_n_m_s": Z3.copy(),
        "w_joint_j": 0.0,
        "w_ext_j": 0.0,
        "w_diss_j": 0.0,
        "tau_ext_com_n_m": Z3.copy(),
        "f_ext_n": Z3.copy(),
        "total_mass_kg": 1.0,
    }
    vals.update(over)
    return MomentumEnergyFrame(**vals)  # type: ignore[arg-type]


def _v(x: float, y: float, z: float) -> np.ndarray:
    return np.array([x, y, z], dtype=np.float64)


@pytest.mark.unit
def test_tv01_rigid_body_free_fall_conservation() -> None:
    m, iz, wz = 2.5, 0.08, 12.0
    rows = []
    for k in range(61):
        t, vz = k * 0.01, 3.0 + G_Z * k * 0.01
        z = 10.0 + 3.0 * t + 0.5 * G_Z * t * t
        rows.append(
            _frame(
                k,
                dt=0.01,
                t_trans_j=0.5 * m * (1.5**2 + vz**2),
                t_rot_j=0.5 * iz * wz**2,
                v_pot_j=-m * G_Z * z,
                p_lin_kg_m_s=_v(m * 1.5, 0, m * vz),
                l_com_n_m_s=_v(0, 0, iz * wz),
                total_mass_kg=m,
            )
        )
    led = build_momentum_energy_ledger(rows, units=SI_UNITS, energy_atol_j=1e-11)
    e = led.t_trans_j + led.t_rot_j + led.v_pot_j
    assert np.max(np.abs(e - e[0])) <= 1e-11
    assert np.max(led.energy_residual_j) <= 1e-11
    assert np.all(led.t_trans_j >= 0) and np.all(led.t_rot_j >= 0)
    verify_ledger_invariants(led)


@pytest.mark.unit
def test_tv02_dissipative_contact_work_accounting() -> None:
    rows = []
    for k in range(101):
        v = max(0.0, 4.0 - 2.0 * k * 0.02)
        rows.append(
            _frame(
                k,
                dt=0.02,
                t_trans_j=0.5 * v * v,
                p_lin_kg_m_s=_v(v, 0, 0),
                w_diss_j=0.5 * (16 - v * v),
                f_ext_n=_v(-2.0 if v > 0 else 0.0, 0, -G_Z),
            )
        )
    led = build_momentum_energy_ledger(rows, units=SI_UNITS, energy_atol_j=1e-11)
    assert math.isclose(float(led.w_diss_j[-1]), 8.0, abs_tol=1e-12)
    assert np.max(led.energy_residual_j) <= 1e-11


@pytest.mark.unit
def test_tv03_angular_momentum_conservation_zero_external_torque() -> None:
    t_rot = 0.5 * (0.05 * (4.0 + 2.25) + 0.12 * 100.0)
    rows = [
        _frame(
            k,
            dt=0.0025,
            t_rot_j=t_rot,
            l_com_n_m_s=_v(0.04, -0.03, 1.2),
            total_mass_kg=1.2,
        )
        for k in range(41)
    ]
    led = build_momentum_energy_ledger(rows, units=SI_UNITS, ang_mom_atol_n_m_s=1e-12)
    assert np.max(led.angular_momentum_residual_n_m_s) <= 1e-12


@pytest.mark.unit
def test_tv04_actuated_joint_work_energy_closure() -> None:
    rows = []
    for k in range(26):
        w, om = 0.5 * 5.0 * (20.0 * k * 0.02) * (k * 0.02), 20.0 * k * 0.02
        rows.append(
            _frame(
                k,
                dt=0.02,
                t_rot_j=0.5 * 0.25 * om**2,
                l_com_n_m_s=_v(0, 0, 0.25 * om),
                w_joint_j=w,
                w_ext_j=w,
                tau_ext_com_n_m=_v(0, 0, 5.0),
            )
        )
    led = build_momentum_energy_ledger(
        rows, units=SI_UNITS, energy_atol_j=1e-11, ang_mom_atol_n_m_s=1e-11
    )
    assert np.max(led.energy_residual_j) <= 1e-11
    assert np.max(led.angular_momentum_residual_n_m_s) <= 1e-11


@pytest.mark.unit
def test_tv05_nonfinite_and_bool_inputs_rejected() -> None:
    with pytest.raises(LedgerNonFiniteError):
        _frame(0, t_trans_j=float("nan"))
    with pytest.raises(LedgerNonFiniteError):
        _frame(0, p_lin_kg_m_s=_v(np.inf, 0, 0))
    with pytest.raises(LedgerContractError):
        _frame(0, t_trans_j=True)  # type: ignore[arg-type]
    with pytest.raises(LedgerContractError):
        _frame(0, p_lin_kg_m_s=np.array([True, False, True]))


@pytest.mark.unit
def test_tv06_fabricated_and_nonmonotonic_frames_rejected() -> None:
    with pytest.raises(LedgerFabricatedFrameError):
        build_momentum_energy_ledger([_frame(0), _frame(1, is_interpolated=True)])
    with pytest.raises(LedgerFabricatedFrameError):
        build_momentum_energy_ledger([_frame(0), _frame(0, time_s=0.01)])
    with pytest.raises(LedgerFabricatedFrameError):
        build_momentum_energy_ledger([_frame(0), _frame(1, time_s=0.0)])
    with pytest.raises(LedgerContractError):
        build_momentum_energy_ledger([])


@pytest.mark.unit
def test_tv07_unit_tags_and_conservation_fail_closed() -> None:
    with pytest.raises(LedgerUnitError):
        build_momentum_energy_ledger([_frame(0)], units={**SI_UNITS, "energy": "kJ"})
    with pytest.raises(LedgerUnitError):
        build_momentum_energy_ledger([_frame(0)], units={"energy": "J"})
    with pytest.raises(LedgerConservationError):
        build_momentum_energy_ledger(
            [_frame(0), _frame(1, t_trans_j=10.0)], units=SI_UNITS, energy_atol_j=1e-9
        )
    with pytest.raises(LedgerConservationError):
        build_momentum_energy_ledger([_frame(0, t_rot_j=-1.0)], units=SI_UNITS)


@pytest.mark.unit
def test_tv08_json_roundtrip_strict() -> None:
    rows = [
        _frame(k, t_trans_j=0.5 * k, w_ext_j=0.5 * k, w_joint_j=0.5 * k)
        for k in range(3)
    ]
    led = build_momentum_energy_ledger(rows, units=SI_UNITS, energy_atol_j=1e-11)
    restored = MomentumEnergyLedger.from_dict(
        json.loads(json.dumps(led.to_dict(), allow_nan=False))
    )
    assert np.allclose(restored.t_trans_j, led.t_trans_j)
    assert (
        restored.units == led.units and restored.frame_provenance == "native_step_only"
    )
