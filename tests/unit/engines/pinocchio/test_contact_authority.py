"""Fixed-state hard-contact authority on a synthetic manipulator (#17550)."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.pinocchio.python import contact_derivatives as cd

pytestmark = pytest.mark.unit
PIN = "c0d952b09749fc16adcdcb44183c31587bfdd67f2694b5928879084eab12921e"


@pytest.fixture
def state() -> dict[str, Any]:
    pin = pytest.importorskip("pinocchio")
    if not isinstance(getattr(pin, "__version__", None), str):
        pytest.skip("Native Pinocchio bindings required")
    model = pin.buildSampleModelManipulator()
    return {
        "pin": pin,
        "model": model,
        "q": np.arange(1, 7) / 10,
        "frame_id": model.getFrameId("effector_body"),
        "loads": np.eye(6),
        "contact": np.eye(3, 6),
        "mode": "hard",
        "preload": np.array([[0.0, 0.0, 50.0]]),
        "friction": np.array([0.6]),
        "bounds": np.tile([-1.0, 1.0], (6, 1)),
        "direction": np.array([1.0, 0.0, 0.0]),
        "joints": tuple(model.names)[1:],
        "thresholds": Path(__file__).with_suffix(".json"),
        "sha256": PIN,
    }


def _solve(**inputs: Any) -> cd.ContactAuthority:
    take = inputs.pop
    constraints = cd.ContactState(
        take("mode"), take("contact"), take("preload"), take("friction")
    )
    task = cd.TorqueTask(
        take("loads"), take("joints"), take("bounds"), take("direction")
    )
    return cd.contact_authority(constraints=constraints, task=task, **inputs)


@pytest.mark.parametrize("hard", [True, False])
def test_kkt_and_native_torque_differences(state: dict[str, Any], hard: bool) -> None:
    pin, model, q = state["pin"], state["model"], state["q"]
    if not hard:
        state.update(
            mode="free",
            contact=np.empty((0, 6)),
            preload=np.empty((0, 3)),
            friction=np.empty(0),
        )
    c = state["contact"]
    result = _solve(**state)
    mass = pin.crba(model, model.createData(), q)
    kkt = np.block([[mass, -c.T], [c, np.zeros((len(c), len(c)))]])
    expected = np.linalg.solve(kkt, np.eye(len(kkt), 6))
    np.testing.assert_allclose(result.response, expected[:6], atol=1e-12)
    np.testing.assert_allclose(result.reactions, expected[6:], atol=1e-12)
    assert result.rank == len(c) and np.isfinite(result.condition)
    assert result.residual < 1e-12

    def acceleration(torque: Any) -> Any:
        args = (model, model.createData(), q, np.zeros(6), torque)
        return pin.forwardDynamics(*args, c, np.zeros(3)) if hard else pin.aba(*args)

    j = pin.computeFrameJacobian(
        model, model.createData(), q, state["frame_id"], pin.LOCAL_WORLD_ALIGNED
    )[:3]
    for column, axis in zip(result.authority.columns.T, np.eye(6), strict=True):
        probe = axis / 2
        np.testing.assert_allclose(
            column, j @ (acceleration(probe) - acceleration(-probe)), atol=1e-12
        )


def test_redundancy_preserves_response(state: dict[str, Any]) -> None:
    original = _solve(**state)
    for key in ("contact", "preload", "friction"):
        state[key] = np.concatenate([state[key]] * 2)
    duplicate = _solve(**state)
    assert duplicate.rank == 3
    assert duplicate.condition == pytest.approx(original.condition)
    np.testing.assert_allclose(duplicate.response, original.response, atol=1e-12)
    np.testing.assert_allclose(
        duplicate.reactions[:3], original.reactions / 2, atol=1e-12
    )


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("mode", "soft", "mode"),
        ("contact", np.diag([1.0, 1.0, 1e-10]) @ np.eye(3, 6), "ambiguous"),
        ("contact", np.diag([1e5, 1e5, 1e-8]) @ np.eye(3, 6), "residual"),
        ("preload", [[0.0, 0.0, 0.1]], "unilateral"),
        ("preload", [[0.0, 0.0, 4.0]], "friction"),
        ("friction", [-0.1], "invalid"),
        ("sha256", "0" * 64, "digest"),
    ],
)
def test_refusals(state: dict[str, Any], key: str, value: Any, reason: str) -> None:
    state[key] = value
    with pytest.raises(ValueError, match=reason):
        _solve(**state)


def test_large_loads(state: dict[str, Any]) -> None:
    state["loads"] *= 1e8
    state["bounds"] /= 1e8
    assert _solve(**state).residual < 1e-12


@pytest.mark.parametrize(
    "key", "q loads contact preload friction bounds direction".split()
)
@pytest.mark.parametrize("bad", [True, np.nan, np.inf, "1"])
def test_numeric_inputs(state: dict[str, Any], key: str, bad: Any) -> None:
    state[key] = np.full(state[key].shape, bad).tolist()
    with pytest.raises(ValueError, match="boolean|finite"):
        _solve(**state)


def test_missing_contact_thresholds(state: dict[str, Any], tmp_path: Path) -> None:
    path = tmp_path / "thresholds.json"
    path.write_bytes(b'{"pulse_tolerances":[]}')
    state.update(thresholds=path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="threshold"):
        _solve(**state)


def test_matched_free_hinge(state: dict[str, Any]) -> None:
    mj = pytest.importorskip("mujoco")
    if not isinstance(getattr(mj, "__version__", None), str):
        pytest.skip("Native MuJoCo bindings required")
    pin = state["pin"]
    model = pin.Model()
    joint = model.addJoint(0, pin.JointModelRZ(), pin.SE3.Identity(), "hinge")
    model.appendBodyToJoint(joint, pin.Inertia.FromSphere(2.0, 0.1), pin.SE3.Identity())
    offset = np.array([0.4, 0.1, 0.0])
    frame = model.addFrame(
        pin.Frame("head", joint, pin.SE3(np.eye(3), offset), pin.OP_FRAME)
    )
    state.update(
        model=model,
        frame_id=frame,
        q=np.array([0.4]),
        loads=np.eye(1),
        joints=("hinge",),
        bounds=np.array([[-1.0, 1.0]]),
        mode="free",
        contact=np.empty((0, 1)),
        preload=np.empty((0, 3)),
        friction=np.empty(0),
    )
    other = mj.MjModel.from_xml_string("""
        <mujoco><worldbody><body><joint axis="0 0 1"/>
        <geom type="sphere" size=".1" mass="2"/>
        <site pos=".4 .1 0"/></body></worldbody></mujoco>""")
    data = mj.MjData(other)
    data.qpos[:] = state["q"]
    mj.mj_forward(other, data)
    jac = np.empty((3, 1))
    mj.mj_jacSite(other, data, jac, None, 0)
    result = _solve(**state)
    np.testing.assert_allclose(result.authority.columns, jac / data.qM[0], atol=1e-12)


def test_invalid_configuration(state: dict[str, Any]) -> None:
    pin = state["pin"]
    model = pin.Model()
    model.addJoint(0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), "base")
    state.update(model=model, q=np.zeros(7), frame_id=0)
    with pytest.raises(ValueError, match="pose"):
        _solve(**state)


def test_rectangular_loads_and_one_sided_bounds(state: dict[str, Any]) -> None:
    original = _solve(**state)
    loads = np.eye(6)[:, [0, 2]]
    state.update(
        loads=loads,
        joints=("x", "z"),
        preload=[[0.0, 0.0, 1.0]],
        bounds=[[0.0, 0.5], [-3.0, 0.0]],
    )
    one_sided = _solve(**state)
    np.testing.assert_allclose(
        one_sided.response, original.response @ loads, atol=1e-12
    )
    state["bounds"][1] = [0.0, 3.0]
    with pytest.raises(ValueError, match="unilateral"):
        _solve(**state)


@pytest.mark.parametrize("limits", [(0.1, 0.01, 0.1), (True, 0.5, 1), (0.1, 0.2, 0)])
def test_threshold_ranges(tmp_path: Path, limits: tuple[float, ...]) -> None:
    path = tmp_path / "limits.json"
    keys = ("drop_relative", "retain_relative", "residual_absolute")
    path.write_text(
        json.dumps({"pinocchio_contact": dict(zip(keys, limits, strict=True))})
    )
    with pytest.raises(ValueError, match="threshold"):
        cd._contact_thresholds(path, hashlib.sha256(path.read_bytes()).hexdigest())
