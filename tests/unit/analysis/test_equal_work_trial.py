"""Run 3 equal-work trial (#16737): pure helpers plus real MuJoCo checks."""

from __future__ import annotations

import json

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


COUPLED_PAIR = """
<mujoco><option gravity="0 0 0" timestep="0.001"/>
<worldbody>
<body name="a"><joint name="ja" type="hinge" axis="0 0 1"/>
<geom type="capsule" fromto="0 0 0 1 0 0" size="0.02" mass="1"/></body>
<body name="b" pos="0 1 0"><joint name="jb" type="hinge" axis="0 0 1"/>
<geom type="capsule" fromto="0 0 0 1 0 0" size="0.02" mass="1"/>
<body name="tip/Club" pos="1 0 0"><geom type="sphere" size="0.05" mass="0.2"/></body></body>
<body name="c" pos="0 2 0"><joint name="jc" type="hinge" axis="0 0 1"/>
<geom type="capsule" fromto="0 0 0 1 0 0" size="0.02" mass="1"/></body>
</worldbody>
<equality><joint joint1="ja" joint2="jb" polycoef="0.4 1 0 0 0"/></equality>
</mujoco>
"""


def test_projection_is_the_minimum_displacement_feasible_state() -> None:
    """``ja = 0.4 + jb`` from rest: the nearest feasible state splits 0.2/-0.2."""
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(COUPLED_PAIR)
    qpos, residual = ewt.project_to_equality_manifold(model)
    assert residual < 1e-9
    np.testing.assert_allclose(qpos, [0.2, -0.2, 0.0], atol=1e-9)
    assert ewt.displacement_by_joint(model, qpos) == pytest.approx(
        {"ja": 0.2, "jb": -0.2}, abs=1e-9
    )


def test_settle_fails_closed_when_start_needs_a_large_move() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(COUPLED_PAIR)
    with pytest.raises(ewt.InfeasibleStartError, match="ja") as info:
        ewt.settle(model, max_displacement=0.1)
    assert info.value.displacement == pytest.approx({"ja": 0.2, "jb": -0.2}, abs=1e-9)
    qpos, qvel = ewt.settle(model, max_displacement=0.25)
    np.testing.assert_allclose(qpos, [0.2, -0.2, 0.0], atol=1e-9)
    assert not np.any(qvel)


def test_settle_rejects_the_exported_golfer_grip() -> None:
    """The exported native grip is ~160 deg out at qpos0: no small projection."""
    pytest.importorskip("mujoco")
    model, _ = ewt.build_golfer(coupled=True)
    with pytest.raises(ewt.InfeasibleStartError) as info:
        ewt.settle(model)
    worst = max(abs(v) for v in info.value.displacement.values())
    assert worst > ewt.SETTLE_MAX_DISPLACEMENT


def test_simulate_fails_closed_on_mujoco_instability() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(PENDULUM)
    with pytest.raises(ValueError, match="unstable"):
        ewt.simulate(model, [0], torque=lambda t: 1.0e15, t_end=0.01)


def test_settled_runner_zero_drive_keeps_club_ke_and_energy_constant() -> None:
    """Zero drive from the settled state must not move the club or E_mech."""
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(COUPLED_PAIR)
    model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    bodies = ewt.club_bodies(model)
    assert bodies
    run = ewt.settled_runner(
        model, [0], bodies, t1=0.1, t_end=0.2, dt=0.001, max_displacement=0.25
    )
    res = run(0.0)
    assert float(np.max(res["club_ke"])) < 1e-12
    e_mech = np.asarray(res["e_mech"], dtype=float)
    assert float(np.max(np.abs(e_mech - e_mech[0]))) < 1e-12


def test_settled_runner_reaches_equal_positive_work() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(COUPLED_PAIR)
    bodies = ewt.club_bodies(model)
    run = ewt.settled_runner(
        model, [2], bodies, t1=0.1, t_end=0.2, dt=0.001, max_displacement=0.25
    )
    amp = ewt.solve_scale(lambda a: float(run(a)["w_pos"]), 1.0, 0.0, 50.0, iters=40)
    assert float(run(amp)["w_pos"]) == pytest.approx(1.0, rel=1e-3)


def test_coupled_golfer_builds_with_club_and_drive_dofs() -> None:
    pytest.importorskip("mujoco")
    model, _ = ewt.build_golfer(coupled=True)
    assert ewt.club_bodies(model), "coupled golfer must expose club bodies"
    assert ewt.dof_index(model, "lumbar_axial_rotation") >= 0
    assert ewt.dof_index(model, "RSInputY") >= 0


def test_main_reports_blocked_instead_of_a_sweep_on_infeasible_start(
    tmp_path,
) -> None:
    pytest.importorskip("mujoco")
    assert ewt.main(str(tmp_path)) == 2
    results = json.loads((tmp_path / "run3_results.json").read_text())
    assert results["status"] == "blocked_infeasible_start"
    assert "conditions" not in results
    worst = max(abs(v) for v in results["nearest_feasible_displacement"].values())
    assert worst > ewt.SETTLE_MAX_DISPLACEMENT
    assert not (tmp_path / "run3_noise_floor.json").exists()


def _toy_golfer(monkeypatch) -> None:
    """Route ``main`` to a feasible toy model with the golfer's dof names."""
    mujoco = pytest.importorskip("mujoco")
    xml = (
        COUPLED_PAIR.replace('name="ja"', 'name="lumbar_axial_rotation"')
        .replace('joint1="ja"', 'joint1="lumbar_axial_rotation"')
        .replace('name="jc"', 'name="RSInputY"')
    )

    def toy(coupled: bool):
        model = mujoco.MjModel.from_xml_string(xml)
        model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
        return model, mujoco

    monkeypatch.setattr(ewt, "build_golfer", toy)
    monkeypatch.setattr(ewt, "SETTLE_MAX_DISPLACEMENT", 0.25)


def test_main_completes_the_sweep_when_start_and_floor_pass(
    tmp_path, monkeypatch
) -> None:
    _toy_golfer(monkeypatch)
    # Keep the toy sweep cheap: the real protocol runs 50 bisection
    # iterations of a 0.30 s window per condition (minutes on a laptop,
    # over the 60 s CI timeout). Only the window and iteration count
    # shrink; settle, simulate, bisection and the gates stay real.
    real_scale, real_runner = ewt.solve_scale, ewt.settled_runner
    monkeypatch.setattr(
        ewt,
        "solve_scale",
        lambda fn, target, lo, hi: real_scale(fn, target, lo, hi, iters=6),
    )
    monkeypatch.setattr(
        ewt,
        "settled_runner",
        lambda model, dofs, bodies, t1, t_end, dt: real_runner(
            model, dofs, bodies, t1, 0.20, 0.0005
        ),
    )
    assert ewt.main(str(tmp_path)) == 0
    floor = json.loads((tmp_path / "run3_noise_floor.json").read_text())
    results = json.loads((tmp_path / "run3_results.json").read_text())
    assert floor["gate_pass"] is True
    assert results["status"] == "complete"
    assert set(results["conditions"]) == {
        "trunk_coupled",
        "trunk_uncoupled",
        "shoulder",
    }


def test_main_skips_the_sweep_when_the_noise_floor_gate_fails(
    tmp_path, monkeypatch
) -> None:
    _toy_golfer(monkeypatch)
    monkeypatch.setattr(ewt, "noise_floor", lambda sigma, eps: 1.0)
    assert ewt.main(str(tmp_path)) == 2
    floor = json.loads((tmp_path / "run3_noise_floor.json").read_text())
    results = json.loads((tmp_path / "run3_results.json").read_text())
    assert floor["gate_pass"] is False
    assert results["status"] == "blocked_noise_floor"
    assert "conditions" not in results


def test_blocked_start_records_a_diagnostic_probe_of_the_relaxed_start(
    tmp_path, monkeypatch
) -> None:
    """A blocked start also reports whether relaxing the bound would unblock Run 3."""
    _toy_golfer(monkeypatch)
    monkeypatch.setattr(ewt, "SETTLE_MAX_DISPLACEMENT", 1e-12)
    assert ewt.main(str(tmp_path)) == 2
    results = json.loads((tmp_path / "run3_results.json").read_text())
    probe = results["relaxed_start_probe"]
    assert results["status"] == "blocked_infeasible_start"
    assert "conditions" not in results
    assert probe["diagnostic_only"] is True
    assert probe["max_abs_displacement_rad"] > 1e-12
    assert probe["gate_pass"] is (probe["eta_floor"] <= 0.001)


def test_probe_failure_is_recorded_not_raised(tmp_path, monkeypatch) -> None:
    _toy_golfer(monkeypatch)
    monkeypatch.setattr(ewt, "SETTLE_MAX_DISPLACEMENT", 1e-12)

    def boom(*args, **kwargs):
        raise RuntimeError("probe exploded")

    monkeypatch.setattr(ewt, "simulate", boom)
    assert ewt.main(str(tmp_path)) == 2
    probe = json.loads((tmp_path / "run3_results.json").read_text())[
        "relaxed_start_probe"
    ]
    assert probe["diagnostic_only"] is True
    assert "probe exploded" in probe["error"]


def test_exported_golfer_relaxed_start_still_fails_the_noise_floor(tmp_path) -> None:
    """Evidence for #16737: relaxing the 5 deg bound alone cannot unblock Run 3."""
    pytest.importorskip("mujoco")
    assert ewt.main(str(tmp_path)) == 2
    probe = json.loads((tmp_path / "run3_results.json").read_text())[
        "relaxed_start_probe"
    ]
    assert probe["gate_pass"] is False
    assert probe["eta_floor"] > 0.001
