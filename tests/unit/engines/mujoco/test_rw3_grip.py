"""Bilateral grip slip and wrist recovery on a synthetic paired pose (#17845)."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
from scipy.optimize import least_squares

from src.engines.physics_engines.mujoco.python.rw3_grip import (
    RW3GripIK,
    grip_model,
    grip_slip,
    wrist_audit,
)
from src.shared.python.anatomical_angles.rw3_wrist import decompose_wrist
from src.shared.python.motion_pipeline.contracts import Marker, MarkerFrame
from src.shared.python.motion_pipeline.sources.rw3_adapter import RW3Trajectory
from tests.unit.engines.mujoco.test_rw3_sensor_ik import DRIVER_BODIES

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4]
SPEC = json.loads(
    (
        ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver_v2.json"
    ).read_text(encoding="utf-8")
)
ANCHORS = {
    "LMCa": [0.03, -0.02, 0.01],
    "LMCb": [0.03, 0.02, 0.01],
    "RMCa": [0.04, -0.03, 0],
    "RMCb": [0.04, 0.03, 0],
    "grip1": [-0.025, -1.124, 0.059],
    "grip2": [0, -1.0478, 0.0635],
}


@pytest.fixture(scope="module")
def model() -> mj.MjModel:
    return grip_model(SPEC, ANCHORS)


def _idx(m: mj.MjModel, name: str) -> int:
    return int(m.joint(name).qposadr[0])


def _pose(m: mj.MjModel, q: np.ndarray) -> mj.MjData:
    data = mj.MjData(m)
    data.qpos[:] = q
    mj.mj_forward(m, data)
    return data


def _paired(m: mj.MjModel) -> np.ndarray:
    # Close the synthetic address using shoulders and club translation only.
    ids = [
        _idx(m, n + x)
        for n in ("LSInput", "RSInput", "ClubFreeP")
        for x in ("xyz" if n == "ClubFreeP" else "XYZ")
    ]

    def pose(x: np.ndarray) -> np.ndarray:
        q = m.qpos0.copy()
        q[ids] = x
        return q

    def gaps(x: np.ndarray) -> np.ndarray:
        return grip_slip(m, pose(x))[0]

    result = least_squares(gaps, np.zeros(len(ids)), gtol=1e-12)
    assert np.linalg.norm(result.fun) < 1e-8
    return pose(result.x)


def test_connections_and_slip_jacobian(model: mj.MjModel) -> None:
    m = model
    assert mj.mjtEq.mjEQ_WELD not in m.eq_type
    eq = np.flatnonzero(m.eq_type == mj.mjtEq.mjEQ_CONNECT)
    assert len(eq) == 2
    np.testing.assert_allclose(m.eq_solref[eq], [[0.02, 1]] * 2)
    np.testing.assert_allclose(m.eq_solimp[eq], [[0.8, 0.95, 0.01, 0.5, 2]] * 2)
    q = _paired(m)
    q[_idx(m, "ClubFreePx")] += 0.005
    r, j = grip_slip(m, q)
    np.testing.assert_allclose(
        np.linalg.norm(r.reshape(2, 3), axis=1), 0.005, atol=1e-8
    )
    d = _pose(m, q)
    expected = np.r_[
        d.site("LMC").xpos - d.site("grip1").xpos,
        d.site("RMC").xpos - d.site("grip2").xpos,
    ]
    np.testing.assert_allclose(r, expected, atol=1e-12)
    assert np.isfinite(d.qacc).all()
    np.testing.assert_allclose(
        d.efc_pos[d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY][-6:], r, atol=1e-10
    )
    h = 1e-6
    v = np.linspace(-0.5, 0.5, m.nv)
    fd = (grip_slip(m, q + h * v)[0] - grip_slip(m, q - h * v)[0]) / (2 * h)
    np.testing.assert_allclose(j @ v, fd, rtol=1e-6, atol=1e-9)


def _sample(d: mj.MjData, bindings: dict[str, str]) -> RW3Trajectory:
    markers, poses = {}, {}
    for n, b in bindings.items():
        x, y, z = d.body(b).xpos
        markers[n] = Marker(name=n, x=x, y=y, z=z)
        poses[n] = d.body(b).xmat.reshape(3, 3).tolist()
    return RW3Trajectory(
        id="synthetic",
        frames=[MarkerFrame(timestamp=0, markers=markers)],
        rotations=[poses],
        neutral_frame=None,
        sensor_frames={},
        rate_hz=100,
        declared_samples=1,
    )


def _angles(u: np.ndarray, side: str, address: np.ndarray, r: np.ndarray) -> np.ndarray:
    hand = r @ address.T @ u
    series = decompose_wrist(
        u[None], hand[None], side, neutral_rad=0, epicondylar_rad=0
    )
    return np.rad2deg(np.array(series.samples[0].angles_rad[:2]))


@pytest.mark.parametrize(
    "left,right,sigma",
    [
        ([21, 18, -25], [-16, -14, 35], 0.02),
        ([-5, -39, -15], [3, -12, 12], 0.005),
    ],
)
def test_independent_wrists_and_reprojection(
    model: mj.MjModel, left: list[int], right: list[int], sigma: float
) -> None:
    m = model
    q = _paired(m)
    static = _pose(m, q)
    names = {m.body(i).name.split("/")[-1]: m.body(i).name for i in range(m.nbody)}
    bindings = {n: names[b] for n, b in DRIVER_BODIES.items()}
    ik = RW3GripIK(m, bindings, q, _sample(static, bindings), 0)
    target = q.copy()
    angles_by_side = {"L": left, "R": right}
    for side, angles in angles_by_side.items():
        for suffix, a in zip(("FInput", "WInputX", "WInputY"), angles, strict=True):
            target[_idx(m, side + suffix)] = np.deg2rad(a)
    truth = _pose(m, target)
    obs = _sample(truth, bindings)
    cov = {n: np.diag([0.002**2] * 3 + [0.01**2] * 3) for n in bindings}
    solved = ik.fit_wrists(q, obs, 0, cov, slip_sigma_m=sigma)
    np.testing.assert_array_equal(
        ik.fit_wrists(q, obs, 0, cov, slip_sigma_m=sigma), solved
    )
    # Refit from a numerical near-zero (e.g., prior address fit).
    warm = q.copy()
    warm[target != q] = np.finfo(float).eps
    np.testing.assert_allclose(
        ik.fit_wrists(warm, obs, 0, cov, slip_sigma_m=sigma), solved, atol=1e-7
    )
    np.testing.assert_array_equal(solved[target == q], q[target == q])
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            ik.fit_wrists(q, obs, 0, cov, slip_sigma_m=bad)
    fit = ik.linearize(solved, obs, 0, cov)
    rigid = ik.linearize(q, obs, 0, cov)
    assert np.linalg.norm(fit.residual) < np.linalg.norm(rigid.residual)
    np.testing.assert_allclose(fit.twist[fit.names.index("Club")], 0, atol=1e-12)
    assert np.linalg.norm(grip_slip(m, solved)[0]) > 1e-4
    for side in "LR":
        j = fit.names.index(side + "Hand")
        x, y = (
            static.xaxis[m.joint(side + k).id] * (1 if side == "L" else -1)
            for k in ("WInputX", "FInput")
        )
        u = np.column_stack([x, y, np.cross(x, y)])

        hand = truth.body(bindings[side + "Hand"]).xmat.reshape(3, 3)
        direct = _angles(u, side, rigid.rotations[j], hand)
        signs = -np.sign(angles_by_side[side][2]), np.sign(angles_by_side[side][1])
        assert np.min(direct * signs) > 10
        recovered = _angles(u, side, rigid.rotations[j], fit.rotations[j])
        assert np.max(abs(recovered - direct)) < 5
    tighter = ik.fit_wrists(q, obs, 0, cov, slip_sigma_m=0.001)
    assert np.linalg.norm(grip_slip(m, tighter)[0]) < np.linalg.norm(
        grip_slip(m, solved)[0]
    )


def test_golf_ranges_not_barbell_clamps(model: mj.MjModel) -> None:
    qs = np.tile(model.qpos0, (6, 1))
    qs[:, _idx(model, "RWInputY")] = np.deg2rad([20, -30, 35, 65, -77.85, 67.04])
    audit = wrist_audit(model, qs)["RWInputY"]
    assert audit.near_limit.tolist() == [False, False, False, True, True, True]
    assert audit.above_20 == 5 and audit.above_30 == 4
    assert audit.margin_deg[-1] == pytest.approx(-1)


@pytest.mark.parametrize(
    "bad", [[True, 0, 0], [np.nan, 0, 0], [0, 0], ANCHORS["grip2"]]
)
def test_invalid_calibration(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        grip_model(SPEC, dict(ANCHORS, grip1=bad))


def test_preserve_native_frames(model: mj.MjModel) -> None:
    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )
    from src.shared.python.motion_matching.full_body_v2 import separate_v2_hands

    xml, _ = export_full_body_mjcf(json.dumps(separate_v2_hands(SPEC)).encode())
    base = mj.MjModel.from_xml_string(xml)
    for key in (
        "body_mass",
        "body_inertia",
        "body_iquat",
        "jnt_axis",
        "jnt_qposadr",
        "jnt_dofadr",
    ):
        np.testing.assert_allclose(getattr(model, key), getattr(base, key), atol=1e-12)
    np.testing.assert_allclose(model.stat.center, base.stat.center)
    assert model.stat.extent == pytest.approx(base.stat.extent)


@pytest.mark.parametrize("bad", [np.nan, np.inf, True])
def test_invalid_states(model: mj.MjModel, bad: float) -> None:
    q = model.qpos0.tolist()
    q[0] = bad
    with pytest.raises(ValueError):
        grip_slip(model, q)
    with pytest.raises(ValueError):
        wrist_audit(
            model, np.array([q], dtype=object if isinstance(bad, bool) else float)
        )
