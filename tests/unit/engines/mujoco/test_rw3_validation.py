"""Independent holdouts, attribution order, matched rates and noise gates."""

from copy import deepcopy
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.mujoco.python.rw3_validation import (
    CHANNELS,
    Capture,
    Prediction,
    Trunk,
    validate,
)
from src.shared.python.motion_pipeline.contracts import Marker
from src.shared.python.motion_pipeline.sources.rw3_adapter import RW3Trajectory
from tests.unit.engines.mujoco.test_rw3_sensor_ik import NAMES, _fixture

pytestmark = pytest.mark.unit
N = 101
TIME = np.arange(N) / 100
IDENTITY = np.eye(3)
TRUNK = Trunk(IDENTITY, IDENTITY, [1, 0, 0], [0, 0, 0], [1, 0, 0])


def _swing(name: str, code: int) -> RW3Trajectory:
    s = _fixture()[1]
    s.id = name
    s.declared_samples = N
    f = s.frames[0]
    f.markers["Pelvis"].x = code
    for n in ("LMCa", "LMCb", "LWRa", "LWRb", "knuckle", "LAC", "RAC"):
        f.markers[n] = Marker(name=n, x=999, y=0, z=0)
    s.metadata["secret"] = "LHand"
    s.frames = [deepcopy(f) for _ in TIME]
    for i, frame in enumerate(s.frames):
        frame.timestamp = TIME[i]
        frame.frame_index = i
    s.rotations = [{n: IDENTITY.tolist() for n in s.rotations[0]} for _ in TIME]
    return s


def _predict() -> Prediction:
    a = np.zeros((N, 5))
    return Prediction(a, a.copy(), np.tile(IDENTITY, (N, 12, 1, 1)), np.full(N, 12.0))


def _inputs() -> dict[str, Any]:
    return {
        "swings": [_swing("a", 1), _swing("b", 2)],
        "mask": {"LHand"},
        "direct_deg": {n: np.zeros((N, 5)) for n in "ab"},
        "trunk": TRUNK,
        "cutoff_hz": 8.0,
        "static_errors_deg": np.ones((50, len(CHANNELS))),
    }


def test_no_leakage_ladder_and_worst_swing() -> None:
    kw = _inputs()
    calls = []

    def fit(
        train: tuple[Capture, ...], test: Capture, relax: tuple[int, ...], weight: float
    ) -> Prediction:
        allowed = set(kw["swings"][0].rotations[0]) - {"LHand"}
        assert set(test.poses) == allowed
        assert not hasattr(test, "metadata")
        assert len(train) == 1 and "LHand" in train[0].poses
        code = test.poses["Pelvis"][0, 0, 3]
        assert train[0].poses["Pelvis"][0, 0, 3] == 3 - code
        calls.append((code, relax, weight))
        with pytest.raises(ValueError):
            test.poses["Pelvis"].fill(0)
        pred = _predict()
        pred.margin_deg[5:8] = [2.001, 2, -1]
        pred.ik_deg[:, 0] = code * 4 / weight
        pred.sites_deg[:, 0] = code
        return pred

    result = validate(fit=fit, **kw)
    assert calls == [
        (code, frames, w)
        for code in (1, 2)
        for frames, w in (((), 1), ((6, 7), 1), ((6, 7), 0.1), ((6, 7), 10))
    ]
    assert result.worst["AB.LFE"] == ("b", 8)
    base, relaxed, light, heavy = result.swings["b"]
    np.testing.assert_allclose(base.p95_deg[[0, 5, 10]], [8, 2, 6])
    assert light.p95_deg[0] == pytest.approx(80)
    assert heavy.p95_deg[0] == pytest.approx(0.8)
    assert base.verdict[0] == "fail" and base.advisory[0] == "review"
    kw["static_errors_deg"] *= 9
    assert validate(fit=fit, **kw).swings["b"][0].verdict[0] == "pass"


def test_neutral_relative_turn_and_matched_bandwidth() -> None:
    kw = _inputs()
    upper = Rotation.from_euler("z", 7, degrees=True).as_matrix()
    kw["trunk"] = Trunk(IDENTITY, upper, [1, 0, 0], [0, 0, 0], [1, 0, 0])
    for s in kw["swings"]:
        for row, t in zip(s.rotations, TIME, strict=True):
            for n, a in (
                ("Pelvis", 13),
                ("Club", 30 * t),
                ("UprBody", 25),
                ("LHand", 10 + 2 * np.sin(80 * np.pi * t)),
            ):
                row[n] = Rotation.from_euler("z", a, degrees=True).as_matrix().tolist()

    def fit(*args: Any) -> Prediction:
        p = _predict()
        for n, a in (("Pelvis", 13), ("UprBody", 20), ("LHand", 10)):
            p.rotations[:, sorted(kw["swings"][0].rotations[0]).index(n)] = (
                Rotation.from_euler("z", a, degrees=True).as_matrix()
            )
        return p

    s = validate(fit=fit, **kw).swings["a"][0]
    assert s.x_deg[0] == pytest.approx(5)
    assert s.p95_deg[CHANNELS.index("X")] == pytest.approx(5)
    assert s.p95_deg[CHANNELS.index("LHand")] > 1.8
    assert s.rate_p95_deg_s["LHand"] < 0.1
    assert s.rate_p95_deg_s["Club"] == pytest.approx(30)


BAD_EVIDENCE = "clock id mask noise nyquist rotation duplicate degenerate branch"


@pytest.mark.parametrize("bad", BAD_EVIDENCE.split())
def test_bad_evidence(bad: str) -> None:
    kw = _inputs()
    if bad == "duplicate":
        kw["swings"][1] = _swing("b", 1)
    elif bad == "degenerate":
        kw["trunk"] = Trunk(IDENTITY, IDENTITY, [0, 0, 1], [0, 0, 0], [1, 0, 0])
    elif bad == "branch":
        kw["swings"][0].rotations[3]["Club"] = np.diag([-1.0, -1.0, 1.0]).tolist()
    elif bad == "clock":
        kw["swings"][1].frames[2].timestamp = 0.013
    elif bad == "id":
        kw["swings"][1].id = "a"
    elif bad == "mask":
        kw["mask"] = {"knuckle"}
    elif bad == "noise":
        kw["static_errors_deg"][20, 0] = np.nan
    elif bad == "nyquist":
        kw["cutoff_hz"] = 50
    else:
        kw["swings"][0].rotations[0]["LHand"] = (-IDENTITY).tolist()
    with pytest.raises(ValueError):
        validate(fit=lambda *a: _predict(), **kw)


def test_hidden_rows_absent_from_native_objective() -> None:
    from src.engines.physics_engines.mujoco.python.rw3_sensor_ik import RW3SensorIK

    m, s, cov = _fixture()
    ik = RW3SensorIK(m, NAMES, m.qpos0, s, 0)
    poses = {"Pelvis": np.column_stack((IDENTITY, [0.2, 0.1, 0.3]))[None]}
    q = m.qpos0.copy()
    residual, jac = Capture(np.zeros(1), poses).objective(ik, s, 0, cov)(q)
    s.frames[0].markers["Pelvis"] = Marker(name="Pelvis", x=0.2, y=0.1, z=0.3)
    s.rotations[0]["Pelvis"] = IDENTITY.tolist()
    full = ik.linearize(q, s, 0, cov)
    j = full.names.index("Pelvis")
    rows = slice(6 * j, 6 * j + 6)
    np.testing.assert_allclose(residual, full.residual[rows])
    np.testing.assert_allclose(jac, full.jacobian[rows])
