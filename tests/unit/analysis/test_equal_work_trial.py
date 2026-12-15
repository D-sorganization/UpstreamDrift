"""Run 3 equal-work trial (#16737): pure helpers plus real MuJoCo checks."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.analysis import equal_work_trial as ewt

pytestmark = pytest.mark.unit


def test_split_work_separates_signed_power() -> None:
    w_pos, w_neg = ewt.split_work([1.0, 1.0, -2.0, -2.0], dt=0.5)
    assert w_pos == pytest.approx(1.0)
    assert w_neg == pytest.approx(-2.0)
    assert ewt.split_work([], dt=0.5) == (0.0, 0.0)


def test_split_work_rejects_nonpositive_dt() -> None:
    with pytest.raises(ValueError, match="dt must be positive"):
        ewt.split_work([1.0], dt=0.0)


def test_noise_floor_is_max_of_three_sigma_and_eps() -> None:
    assert ewt.noise_floor(0.001, 0.002) == pytest.approx(0.003)
    assert ewt.noise_floor(0.0, 0.004) == pytest.approx(0.004)


def test_noise_floor_rejects_negative_inputs() -> None:
    with pytest.raises(ValueError, match="sigma_repeat"):
        ewt.noise_floor(-0.001, 0.002)
    with pytest.raises(ValueError, match="eps_dt"):
        ewt.noise_floor(0.001, -0.002)


def test_eps_dt_uses_reference_entry() -> None:
    loads = {0.002: 1.02, 0.001: 1.01, 0.0005: 1.0, 0.00025: 1.0}
    assert ewt.eps_dt(loads, ref_dt=0.0005) == pytest.approx(0.02)


def test_eps_dt_rejects_missing_or_zero_reference() -> None:
    with pytest.raises(ValueError, match="reference"):
        ewt.eps_dt({0.001: 1.0}, ref_dt=0.0005)
    with pytest.raises(ValueError, match="zero"):
        ewt.eps_dt({0.0005: 0.0}, ref_dt=0.0005)


def test_closure_residual_relative_to_net_work() -> None:
    assert ewt.closure_residual(1.0, 4.0, 3.03) == pytest.approx(0.03 / 3.03)


def test_closure_residual_rejects_zero_work() -> None:
    with pytest.raises(ValueError, match="zero"):
        ewt.closure_residual(0.0, 0.0, 0.0)


def test_solve_scale_hits_target_monotone() -> None:
    scale = ewt.solve_scale(lambda a: 3.0 * a, target=6.0, lo=0.0, hi=10.0)
    assert scale == pytest.approx(2.0, rel=1e-6)


def test_solve_scale_supports_decreasing_fn() -> None:
    scale = ewt.solve_scale(lambda a: -3.0 * a, target=-6.0, lo=0.0, hi=10.0)
    assert scale == pytest.approx(2.0, rel=1e-6)


def test_solve_scale_rejects_unbracketed_target_and_bad_interval() -> None:
    with pytest.raises(ValueError, match="not bracketed"):
        ewt.solve_scale(lambda a: a, target=100.0, lo=0.0, hi=1.0)
    with pytest.raises(ValueError, match="lo < hi"):
        ewt.solve_scale(lambda a: a, target=0.0, lo=1.0, hi=1.0)


PENDULUM = """
<mujoco><option gravity="0 0 0" timestep="0.002"/>
<worldbody><body name="arm"><joint name="j" type="hinge" axis="0 0 1" damping="0"/>
<geom type="capsule" fromto="0 0 0 1 0 0" size="0.02" mass="1"/></body></worldbody>
</mujoco>
"""


def test_simulate_rejects_empty_drive_dofs_and_bad_window() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(PENDULUM)
    with pytest.raises(ValueError, match="drive_dofs"):
        ewt.simulate(model, [], torque=lambda t: 0.0, t_end=0.1)
    with pytest.raises(ValueError, match="t_end"):
        ewt.simulate(model, [0], torque=lambda t: 0.0, t_end=0.0)


def test_undamped_drive_closure_matches_work_in_real_mujoco() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(PENDULUM)
    model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    res = ewt.simulate(
        model, drive_dofs=[0], torque=lambda t: 0.5 if t < 0.2 else 0.0, t_end=0.4
    )
    assert res["w_pos"] > 0.0
    closure = ewt.closure_residual(
        res["e_mech"][0], res["e_mech"][-1], res["w_pos"] + res["w_neg"]
    )
    assert closure < 0.01


def test_settled_golfer_zero_drive_keeps_club_ke_and_energy_constant() -> None:
    """Zero drive from the settled state must not move the club or E_mech."""
    pytest.importorskip("mujoco")
    model, _ = ewt.build_golfer(coupled=True)
    bodies = ewt.club_bodies(model)
    dof = ewt.dof_index(model, "lumbar_axial_rotation")
    run = ewt.settled_runner(model, [dof], bodies, t1=0.15, t_end=0.30, dt=0.0001)
    res = run(0.0)
    club = np.asarray(res["club_ke"], dtype=float)
    e_mech = np.asarray(res["e_mech"], dtype=float)
    assert float(np.max(club) - club[0]) < 1e-6
    assert float(np.max(np.abs(e_mech - e_mech[0]))) < 1e-6


def test_coupled_golfer_builds_and_reaches_equal_positive_work() -> None:
    mujoco = pytest.importorskip("mujoco")
    model, _ = ewt.build_golfer(coupled=True)
    bodies = ewt.club_bodies(model)
    assert bodies, "coupled golfer must expose club bodies"
    dof = ewt.dof_index(model, "lumbar_axial_rotation")
    t1, t_end = 0.15, 0.30
    run = ewt.settled_runner(model, [dof], bodies, t1, t_end, 0.00025)

    amp = ewt.solve_scale(lambda a: float(run(a)["w_pos"]), 1.0, 0.0, 200.0, iters=30)
    res = run(amp)
    assert float(res["w_pos"]) == pytest.approx(1.0, rel=0.05)
    assert len(res["club_ke"]) == len(res["e_mech"])
    mujoco.mj_forward(model, mujoco.MjData(model))
