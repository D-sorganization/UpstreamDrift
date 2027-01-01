"""Zero-mock MuJoCo tests for Queued Runs 2, 4, 5 of #16735 (#16738)."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")

from mujoco_humanoid_golf.verification_runs_2_4_5 import (  # noqa: E402
    SEGMENTS,
    VerificationRunError,
    run2_grounded_impulse_sweep,
    run4_torque_angle_transfer,
    run5_sequencing_robustness,
    simulate_swing,
)

from src.shared.python.physics.verification_runs_protocol import (  # noqa: E402
    GROUND_MODES,
    plane_force_offset_correlation,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.mark.parametrize("mode", GROUND_MODES)
def test_run2_sweep_locks_noise_floor_then_applies_effect_gate(mode: str) -> None:
    run = run2_grounded_impulse_sweep(mode)
    assert run.lock.locked_before_sweep is True
    assert run.lock.sweep_inspected is False
    assert len(run.trials) == 3 * 2 * 4  # impulse times x pulse signs x offsets
    assert abs(plane_force_offset_correlation(run.trials)) < 1e-6
    # Measured: a 0.05 N s grip pulse moves no observable but mobility by 5 %.
    assert run.accepted is False
    if mode == "free":
        assert run.control.friction_utilization is None
        assert run.control.per_foot_cop_margin_m == (0.0, 0.0)
    else:
        assert run.control.friction_utilization is not None
        assert 0.0 <= run.control.friction_utilization <= 1.0 + 1e-9
        assert min(run.control.per_foot_cop_margin_m) > 0.0  # CoP inside both feet


def test_clubhead_speed_shares_close_on_clubhead_speed() -> None:
    out = simulate_swing("mu_0.8")
    shares = out.record.clubhead_speed_shares_mps
    assert set(shares) == {"base", *SEGMENTS}
    assert math.fsum(shares.values()) == pytest.approx(out.clubhead_speed_mps, 1e-9)
    assert out.clubhead_speed_mps > 2.0  # reduced-order chain


def test_run4_closes_work_and_separates_ideal_from_damped_dissipation() -> None:
    run = run4_torque_angle_transfer()
    assert run.accepted is True
    assert run.ideal.closure_rel_error <= 0.01
    assert run.damped.closure_rel_error <= 0.01
    assert run.ideal.w_dissipated_j == 0.0
    assert run.damped.w_dissipated_j > run.lock.noise_floor("w_dissipated_j")
    assert run.ideal.w_ground_recv_j == pytest.approx(0.0, abs=1e-12)  # fixed base
    assert run.damped.metabolic_isometric_eccentric_cost_j >= 0.0


def test_run5_signed_fsp_gate_and_paired_timing_maps() -> None:
    result = run5_sequencing_robustness(n_boot=60)
    assert result.abs_omega_context_only is True
    assert set(result.fsp_timing_intervals_s) == set(SEGMENTS)
    assert set(result.abs_omega_timing_intervals_s) == set(SEGMENTS)
    assert result.gate_passed is True
    assert result.peak_order_claim == SEGMENTS  # proximal-to-distal


def test_run5_heavy_noise_withholds_the_claim() -> None:
    result = run5_sequencing_robustness(n_boot=60, noise_radps=1.0)
    assert result.gate_passed is False
    assert result.peak_order_claim is None


@pytest.mark.parametrize(
    "call",
    [
        lambda: simulate_swing("ice"),
        lambda: simulate_swing("free", dt_s=0.0),
        lambda: simulate_swing("free", dt_s=float("nan")),
        lambda: run4_torque_angle_transfer(c_gear=-1.0),
        lambda: run5_sequencing_robustness(n_boot=1),
    ],
)
def test_contract_violations_raise(call: object) -> None:
    with pytest.raises(VerificationRunError):
        call()  # type: ignore[operator]
