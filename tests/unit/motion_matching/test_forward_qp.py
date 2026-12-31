"""Analytic and real forward-step checks for the opt-in retuner."""

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.motion_matching.forward_qp import QPStep, retune_rollout

pytestmark = pytest.mark.unit


def step():
    return QPStep(
        names=("wrist", "elbow"),
        phase="impact",
        drift=np.zeros(2),
        response=np.eye(2),
        task=np.ones((1, 2)),
        target=np.array([3.0]),
        rom=np.array([[-1.0, 1.0], [-4.0, 4.0]]),
        torque=np.array([[-0.5, 0.5], [-4.0, 4.0]]),
    )


def run(problem, *, weight=0.01, forward=lambda u: u.copy()):
    return retune_rollout(
        [problem], initial_nm=np.zeros(2), dt_s=1.0, rate_weight=weight, advance=forward
    )


def test_redistributes_without_clipping_and_smooths():
    result = run(step())
    wrist, elbow = result.active_nm[0]
    assert wrist == pytest.approx(0.5)
    assert elbow == pytest.approx(2.5 / 1.01, abs=1e-6)
    assert run(step(), weight=1.0).active_nm[0, 1] < elbow
    assert np.array_equal(result.measured, result.active_nm)


def test_rom_hard_even_when_tracking_impossible():
    result = run(
        replace(step(), target=np.array([12.0]), rom=np.array([[-1, 1], [-1, 1]]))
    )
    assert result.measured[0].sum() == pytest.approx(1.5)
    assert np.all(result.measured <= 1.0)


def test_infeasible_before_advance():
    problem = replace(step(), rom=np.array([[1.0, 2.0], [-4.0, 4.0]]))
    with pytest.raises(ValueError, match="^infeasible at joint wrist, phase impact$"):
        run(problem, forward=lambda _: pytest.fail("unsafe advance"))


def test_checks_measured_state_even_if_prediction_passes():
    with pytest.raises(ValueError, match="infeasible at joint elbow, phase impact"):
        run(step(), forward=lambda _: np.array([0.0, 4.01]))


@pytest.mark.parametrize("weight", [0, -1, np.nan, np.inf])
def test_rate_cost_required(weight):
    with pytest.raises(ValueError):
        run(step(), weight=weight)


def test_nonfinite_rollout():
    with pytest.raises(ValueError):
        run(step(), forward=lambda _: np.array([0.0, np.nan]))


def test_mujoco_semi_implicit_rollout():
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string("""
    <mujoco><option timestep="0.01" gravity="0 0 0"/>
    <worldbody><body><joint type="hinge"/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>""")
    data = mj.MjData(model)
    dt = model.opt.timestep

    def problems():
        for _ in range(8):
            yield QPStep(
                names=("hinge",),
                phase="takeaway",
                drift=data.qpos + dt * data.qvel,
                response=np.array([[dt**2 / 0.004]]),
                task=np.eye(1),
                target=np.array([0.05]),
                rom=np.array([[-0.2, 0.2]]),
                torque=np.array([[-0.1, 0.1]]),
            )

    def advance(u):
        data.qfrc_applied[:] = u
        mj.mj_step(model, data)
        return data.qpos

    result = retune_rollout(
        problems(), initial_nm=np.zeros(1), dt_s=dt, rate_weight=1e-8, advance=advance
    )
    assert data.time == pytest.approx(0.08)
    assert result.measured[0, 0] == pytest.approx(0.0025)
    assert result.measured[-1, 0] > result.measured[0, 0]
    assert np.all(np.abs(result.active_nm) <= 0.1)


@pytest.mark.parametrize(
    "invalid", [np.array([False, False]), np.array([0j, 1j]), np.array(["0", "0"])]
)
def test_reject_coercion_in_forward_step(invalid):
    with pytest.raises(ValueError):
        run(step(), forward=lambda _: invalid)
    with pytest.raises(ValueError):
        run(
            replace(step(), drift=invalid),
            forward=lambda _: pytest.fail("unsafe advance"),
        )
    with pytest.raises(ValueError):
        retune_rollout(
            [step()],
            initial_nm=invalid,
            dt_s=1.0,
            rate_weight=0.01,
            advance=lambda _: pytest.fail("unsafe advance"),
        )


@pytest.mark.parametrize(
    "kw",
    [
        {"dt_s": True},
        {"rate_weight": np.bool_(True)},
        {"dt_s": 10**400},
        {"rate_weight": "1"},
        {"initial_nm": [True, 0]},
        {"advance": 123},
        {"advance": lambda _: [False, 1]},
        {"steps": None},
        {"steps": [None]},
    ],
)
def test_rollout_contract(kw):
    args = {
        "steps": [step()],
        "initial_nm": np.zeros(2),
        "dt_s": 1.0,
        "rate_weight": 0.01,
        "advance": lambda u: u,
    }
    with pytest.raises(ValueError) as exc:
        retune_rollout(**(args | kw))
    assert type(exc.value).__name__.startswith("ForwardQP")


@pytest.mark.parametrize(
    "kw",
    [
        {"phase": None},
        {"names": (1, "a")},
        {"target": [1.0]},
        {"drift": [0.0, 0.0]},
        {"task": np.ones((1, 2), bool)},
    ],
)
def test_step_contract(kw):
    with pytest.raises(ValueError) as exc:
        replace(step(), **kw).validate()
    assert type(exc.value).__name__ == "ForwardQPTypeError"


def test_roundoff_and_readonly():
    problem = step()
    problem.check(np.array([0.5 + 1e-12, 0]), problem.torque)
    result = run(problem, forward=lambda _: np.array([1.0 + 1e-12, 0]))
    for data in (result.active_nm, result.measured):
        with pytest.raises(ValueError):
            data[0, 0] = 0
        with pytest.raises(ValueError):
            data.setflags(write=True)
    with pytest.raises(ValueError):
        problem.check(np.array([0.50000002, 0]), problem.torque)


@pytest.mark.parametrize(
    "kw", [{"response": np.diag([1.0, 1e-15])}, {"task": np.full((1, 2), 1e10)}]
)
def test_conditioning(kw):
    with pytest.raises(ValueError, match="condition"):
        run(replace(step(), **kw))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint64, np.int8])
def test_integer_response_matches_float_response(dtype):
    expected = run(step()).active_nm
    actual = run(replace(step(), response=np.eye(2, dtype=dtype))).active_nm
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_primal_tolerance_scales_with_limit_magnitude():
    problem = step()
    large = np.array([[0.0, 1e6], [-4.0, 4.0]])
    problem.check(np.array([1e6 + 0.005, 0.0]), large)
    with pytest.raises(ValueError, match="infeasible at joint wrist"):
        problem.check(np.array([1e6 + 0.02, 0.0]), large)
    small = np.array([[0.0, 1e-4], [-4.0, 4.0]])
    with pytest.raises(ValueError, match="infeasible at joint wrist"):
        problem.check(np.array([1e-4 + 1e-8, 0.0]), small)


def test_preload_and_active_rom():
    problem = replace(
        step(),
        torque=np.array([[5.0, 15.0], [-4.0, 4.0]]),
        rom=np.array([[6.0, 8.0], [-4.0, 4.0]]),
    )
    assert run(problem).active_nm[0, 0] == pytest.approx(6.0)


def test_diagnostic_lp_method(monkeypatch):
    from src.shared.python.motion_matching import forward_qp as qp

    original = qp.linprog

    def checked(*args, **kwargs):
        assert kwargs["method"] == "highs-ds"
        return original(*args, **kwargs)

    monkeypatch.setattr(qp, "linprog", checked)
    test_infeasible_before_advance()


@pytest.mark.parametrize("lock", [0.0, 0.3])
def test_torque_lock_is_exact_and_feasible(lock):
    problem = replace(step(), torque=np.array([[lock, lock], [-4.0, 4.0]]))
    wrist, elbow = run(problem).active_nm[0]
    assert wrist == lock
    assert elbow == pytest.approx((3.0 - lock) / 1.01, abs=1e-6)


def test_torque_lock_still_enforces_rom():
    problem = replace(
        step(),
        torque=np.array([[0.0, 0.0], [-4.0, 4.0]]),
        rom=np.array([[0.5, 1.0], [-4.0, 4.0]]),
    )
    with pytest.raises(ValueError, match="^infeasible at joint wrist, phase impact$"):
        run(problem, forward=lambda _: pytest.fail("unsafe advance"))


@pytest.mark.parametrize(
    "bad",
    [
        [np.nan, 2.0],
        [np.inf, 2.0],
        [-np.inf, 2.0],
        [0.0],
        [0.0, 2.0, 0.0],
        [[0.0, 2.0]],
        [[0.0], [2.0]],
        0.0,
    ],
)
def test_torque_lock_does_not_mask_invalid_solver_result(monkeypatch, bad):
    from src.shared.python.motion_matching import forward_qp as qp

    original = qp.solve_qp

    def corrupted(*args, **kwargs):
        return replace(original(*args, **kwargs), x=np.array(bad))

    monkeypatch.setattr(qp, "solve_qp", corrupted)
    problem = replace(step(), torque=np.array([[0.0, 0.0], [-4.0, 4.0]]))
    with pytest.raises(qp.ForwardQPContractError, match="^missing or nonfinite"):
        run(problem, forward=lambda _: pytest.fail("unsafe advance"))


@pytest.mark.parametrize("dtype", [np.int8, np.int64])
def test_tolerance_at_signed_integer_minimum(dtype):
    low = np.iinfo(dtype).min
    limits = np.array([[low, low], [-4, 4]], dtype=dtype)
    step().check(np.array([float(low), 0.0]), limits)
    with pytest.raises(ValueError, match="^infeasible at joint wrist, phase impact$"):
        step().check(np.array([low * (1.0 - 1e-6), 0.0]), limits)


def test_zero_rom_lock_rejected_before_advance():
    problem = replace(step(), rom=np.array([[-1.0, 1.0], [0.0, 0.0]]))
    message = r"^unsupported ROM \[0, 0\] at joint elbow, phase impact$"
    with pytest.raises(ValueError, match=message) as exc:
        run(problem, forward=lambda _: pytest.fail("unsafe advance"))
    assert type(exc.value).__name__ == "ForwardQPContractError"


@pytest.mark.parametrize(
    "kw",
    [
        {"torque": np.array([[0.0, 0.0], [-4.0, 4.0]])},
        {"rom": np.array([[0.3, 0.3], [-4.0, 4.0]])},
        {"rom": np.array([[-0.3, -0.3], [-4.0, 4.0]])},
    ],
)
def test_supported_locks_still_validate(kw):
    replace(step(), **kw).validate()
