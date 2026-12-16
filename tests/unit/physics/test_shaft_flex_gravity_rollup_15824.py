"""Failing-first TDD suite for #15824 shaft-flex/gravity roll-up consistency.

The fixture is an analytic 1-DOF flexible shaft under gravity in the
``z_up_rh`` frame (SI, float64): ``q(t) = q_eq + A cos(omega t)`` with
``q_eq = -m g / k``, so the exact acceleration is ``-g - (k/m) q`` and the
mechanical energy ``T + V_g + U_shaft`` is conserved.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.shared.python.physics.shaft_flex_gravity_rollup_15824 import (
    SCHEMA_VERSION,
    RollupContractError,
    RollupLedgerInput,
    audit_shaft_flex_gravity_rollup,
)

pytestmark = pytest.mark.unit

N_FRAMES = 1001


def _fixture(
    *,
    gravity_on: bool = True,
    corrupt_gravity_off: float = 0.0,
    corrupt_shaft_off: float = 0.0,
    corrupt_damping_w: float = 0.0,
) -> RollupLedgerInput:
    """Build the analytic shaft-under-gravity roll-up ledger."""
    dt = 1e-4
    t = np.arange(N_FRAMES, dtype=np.float64) * dt
    m, k = 1.0, 100.0
    g = 9.80665 if gravity_on else 0.0
    omega = np.sqrt(k / m)
    q_eq = -m * g / k
    amp = 0.08
    q = (q_eq + amp * np.cos(omega * t))[:, None]
    qd = (-amp * omega * np.sin(omega * t))[:, None]
    a_grav = np.full_like(q, -g)
    a_elast = -(k / m) * q
    a_full = a_grav + a_elast
    zeros = np.zeros_like(q)
    zeros_1d = np.zeros_like(t)
    return RollupLedgerInput(
        timestamps_s=t,
        qd_traj=qd,
        a_full=a_full,
        a_act=zeros,
        a_coriolis=zeros,
        a_gravity=a_grav,
        a_shaft_elastic=a_elast,
        a_shaft_damping=zeros,
        a_constraint=zeros,
        a_other=zeros,
        a_ztcf=a_full,
        a_zvcf=zeros,
        a_gravity_off=a_elast + corrupt_gravity_off,
        a_shaft_elastic_off=a_grav + corrupt_shaft_off,
        ke_j=0.5 * m * qd[:, 0] ** 2,
        vg_j=m * g * q[:, 0],
        u_shaft_j=0.5 * k * q[:, 0] ** 2,
        p_act_w=zeros_1d,
        p_elastic_w=-(k * q[:, 0]) * qd[:, 0],
        u_shaft_dot_w=(k * q[:, 0]) * qd[:, 0],
        p_damping_w=np.full_like(t, corrupt_damping_w),
        p_constraint_w=zeros_1d,
        p_other_w=zeros_1d,
        frame_id="z_up_rh",
        contact_convention="frozen_reaction",
    )


def _with(base: RollupLedgerInput, **changes: object) -> RollupLedgerInput:
    return dataclasses.replace(base, **changes)  # type: ignore[arg-type]


def test_tv01_analytic_gravity_and_gravity_off_rollup_closes() -> None:
    """AC-01..06: full-gravity and gravity-off roll-ups close, digest is stable."""
    inp = _fixture(gravity_on=True)
    r1 = audit_shaft_flex_gravity_rollup(inp, vel_tol=1e-6, energy_tol_j=1e-9)
    r2 = audit_shaft_flex_gravity_rollup(inp, vel_tol=1e-6, energy_tol_j=1e-9)
    assert r1.schema_version == SCHEMA_VERSION
    assert r1.passed is True
    assert (r1.n_frames, r1.n_dof) == (N_FRAMES, 1)
    assert r1.max_pointwise_closure_rel <= 1e-10
    assert r1.vel_rollup_err_inf <= 1e-6
    assert r1.zvcf_ztcf_rollup_err_inf <= 1e-10
    assert r1.gravity_cf_rollup_err_inf <= 1e-10
    assert r1.shaft_elastic_cf_rollup_err_inf <= 1e-10
    assert r1.energy_rollup_err_j <= 1e-9
    assert abs(r1.delta_vg_j) > 1e-3
    assert len(r1.receipt_sha256) == 64
    assert r1.receipt_sha256 == r2.receipt_sha256
    assert r1 == r2

    r_ng = audit_shaft_flex_gravity_rollup(
        _fixture(gravity_on=False), vel_tol=1e-6, energy_tol_j=1e-9
    )
    assert r_ng.passed is True
    assert r_ng.delta_vg_j == 0.0
    assert r_ng.receipt_sha256 != r1.receipt_sha256


def test_tv01b_receipt_is_frozen_and_inputs_not_mutated() -> None:
    """AC-06 / INV-01: receipts are immutable and caller buffers untouched."""
    inp = _fixture()
    before = inp.a_full.copy()
    receipt = audit_shaft_flex_gravity_rollup(inp)
    np.testing.assert_array_equal(inp.a_full, before)
    assert inp.a_full.flags.writeable
    with pytest.raises(dataclasses.FrozenInstanceError):
        receipt.passed = False  # type: ignore[misc]


def test_tv02_gravity_counterfactual_rollup_leak_fails_closed() -> None:
    """AC-03: injected gravity-off bias fails closed on the counterfactual roll-up."""
    inp = _fixture(corrupt_gravity_off=0.25)
    with pytest.raises(RollupContractError, match="gravity_cf_rollup"):
        audit_shaft_flex_gravity_rollup(inp)


def test_tv02b_shaft_elastic_counterfactual_leak_fails_closed() -> None:
    """AC-04: injected shaft-elastic-off bias fails closed."""
    inp = _fixture(corrupt_shaft_off=-0.5)
    with pytest.raises(RollupContractError, match="shaft_elastic_cf_rollup"):
        audit_shaft_flex_gravity_rollup(inp)


def test_tv02c_ztcf_zvcf_split_leak_fails_closed() -> None:
    """AC-02: a ZTCF/ZVCF split that does not sum to full fails closed."""
    base = _fixture()
    inp = _with(base, a_zvcf=np.full_like(base.a_full, 1e-3))
    with pytest.raises(RollupContractError, match="zvcf_ztcf_rollup"):
        audit_shaft_flex_gravity_rollup(inp)


def test_tv02d_pointwise_ledger_gap_fails_closed() -> None:
    """AC-01: a ledger term that breaks per-frame closure fails closed."""
    base = _fixture()
    inp = _with(base, a_other=np.full_like(base.a_full, 1e-6))
    with pytest.raises(RollupContractError, match="pointwise_closure"):
        audit_shaft_flex_gravity_rollup(inp)


def test_tv03_positive_damping_power_fails_closed() -> None:
    """AC-05: positive damping power (> 1e-14 W) violates the dissipation bound."""
    inp = _fixture(corrupt_damping_w=1e-4)
    with pytest.raises(RollupContractError, match="p_damping_w"):
        audit_shaft_flex_gravity_rollup(inp)


def test_tv03b_energy_rollup_mismatch_fails_closed() -> None:
    """AC-05: unexplained mechanical-energy change fails closed."""
    base = _fixture()
    inp = _with(base, p_act_w=np.full_like(base.timestamps_s, 1.0))
    with pytest.raises(RollupContractError, match="energy_rollup"):
        audit_shaft_flex_gravity_rollup(inp)


def test_tv03c_elastic_power_parity_fails_closed() -> None:
    """AC-05: P_elastic must equal -dU_shaft/dt at every frame."""
    base = _fixture()
    inp = _with(base, p_elastic_w=base.p_elastic_w + 1e-3)
    with pytest.raises(RollupContractError, match="elastic_power"):
        audit_shaft_flex_gravity_rollup(inp)


@pytest.mark.parametrize(
    ("field", "bad_val"),
    [
        ("frame_id", "y_up_rh"),
        ("contact_convention", "sticky"),
        ("p_damping_w", np.array([True] * N_FRAMES)),
        ("ke_j", np.full(N_FRAMES, np.nan)),
        ("a_full", np.full((N_FRAMES, 1), np.inf)),
        ("timestamps_s", np.zeros(N_FRAMES, dtype=np.float64)),
        ("vg_j", np.zeros(N_FRAMES - 1)),
        ("a_gravity", np.zeros((N_FRAMES, 2))),
    ],
)
def test_tv04_dbc_rejects_bool_nan_frame_shape_and_nonmonotonic_time(
    field: str, bad_val: object
) -> None:
    """AC-07: bool, NaN/Inf, bad frame, bad shape, non-monotonic time fail."""
    inp = _with(_fixture(), **{field: bad_val})
    with pytest.raises(RollupContractError):
        audit_shaft_flex_gravity_rollup(inp)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vel_tol": 0.0},
        {"vel_tol": float("nan")},
        {"energy_tol_j": -1.0},
        {"energy_tol_j": True},
    ],
)
def test_tv05_dbc_rejects_bad_tolerances(kwargs: dict[str, object]) -> None:
    """AC-07: tolerances must be finite, strictly positive, non-bool floats."""
    with pytest.raises(RollupContractError):
        audit_shaft_flex_gravity_rollup(_fixture(), **kwargs)  # type: ignore[arg-type]


def test_tv06_contract_error_is_value_error() -> None:
    """AC-07: RollupContractError is a ValueError subclass."""
    assert issubclass(RollupContractError, ValueError)
