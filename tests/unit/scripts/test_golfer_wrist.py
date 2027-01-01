"""Exercise the actual vertex transform on both sides of a moving grip."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("mujoco")
from scripts.golfer.poses import Golfer


@pytest.mark.unit
@pytest.mark.parametrize("side", ["L", "R"])
def test_hinge_and_grip(side):
    actor = Golfer.__new__(Golfer)
    eye = np.eye(3)
    elbow = np.array([0.0, 0.0, 0.283])
    zero = np.zeros(3)
    # The trail follower can move relative to the rigid grip.
    delta = np.array([0.006, 0.0, 0.0]) if side == "R" else zero
    actor.club = 2
    actor.B = {side: (0, 1, 3)}
    actor.last = {side: None}
    actor.side = {
        side: {
            "E": elbow,
            "W": zero,
            "ax": eye[2],
            "Re": eye,
            "Rv": eye,
            "Rh": eye,
            "ph": zero,
            "pv": zero,
        }
    }
    for angle in np.linspace(-1.2, 1.2, 101):
        rot = Rotation.from_rotvec(angle * eye[0]).as_matrix()
        actor.d = SimpleNamespace(
            xpos=np.array([elbow, zero, delta, zero]),
            xmat=np.array([eye, eye, rot, rot]),
        )
        palm = -0.06 * eye[2]
        wrist, end, hand, shaft = actor.move(
            side, np.array([zero, elbow, palm, elbow / 2])
        )
        assert np.linalg.norm(wrist) <= 0.005
        assert abs(np.linalg.norm(end - wrist) / 0.283 - 1) <= 0.005
        np.testing.assert_allclose(hand, delta + rot @ palm, atol=1e-9)
        np.testing.assert_allclose(shaft, elbow / 2, atol=1e-9)


@pytest.mark.unit
def test_audit_checks_both_arms_and_fractional_samples(tmp_path, monkeypatch):
    import csv

    actor = Golfer.__new__(Golfer)
    actor.TW = np.zeros((3, 2))
    actor.last = {}
    elbow = np.array([0.0, 0.0, 0.283])
    actor.side = {q: {"W": np.zeros(3), "E": elbow} for q in "LR"}
    actor.B = dict.fromkeys("LR", (0, 1, 2))
    actor.m = SimpleNamespace(
        joint=lambda name: SimpleNamespace(id=int(name.startswith("R")))
    )
    actor.d = SimpleNamespace(
        xanchor=np.zeros((2, 3)),
        xpos=np.array([elbow]),
        joint=lambda name: SimpleNamespace(
            qpos=np.deg2rad([{"WInputY": 10, "WInputX": -40, "FInput": 20}[name[1:]]])
        ),
    )
    monkeypatch.setattr(actor, "move", lambda side, vertices: vertices)
    monkeypatch.setattr(actor, "pose", lambda u: None)
    report = tmp_path / "angles.csv"
    actor.audit(report, [1.25])
    with report.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(float(r["frame"]), r["side"]) for r in rows] == [
        (u, q) for u in (0, 1, 1.25, 2) for q in "LR"
    ]
    for r in rows:
        np.testing.assert_allclose(
            [float(r[k]) for k in ("flex_deg", "radial_deg", "pronation_deg")],
            [-10, -40, -20],
        )
        assert r["outside"] == "True"

    def pose(u):
        actor.d.xanchor[1, 0] = 0.006 if u == 1.25 else 0

    monkeypatch.setattr(actor, "pose", pose)
    with pytest.raises(ValueError, match="1.25.*R"):
        actor.audit(report, [1.25])
    monkeypatch.setattr(actor, "pose", lambda u: None)
    actor.d.xanchor[:] = 0
    actor.side["L"]["E"] = elbow * 1.006
    with pytest.raises(ValueError, match="0.0.*L"):
        actor.audit(report, [1.25])
