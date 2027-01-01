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


def _bound_actor(pivot_error):
    """One lead hand on a rigid club, bound with its pivot off by ``pivot_error``."""
    eye = np.eye(3)
    zero = np.zeros(3)
    elbow = np.array([0.0, 0.0, 0.283])
    wrist = np.array([0.1, 0.2, 0.3])
    club = Rotation.from_rotvec([0.7, 0.0, 0.0]).as_matrix()
    grip = np.array([[0.01, 0.0, -0.06], [0.0, 0.01, -0.09]])  # authored, club frame
    actor = Golfer.__new__(Golfer)
    actor.club = 2
    actor.B = {"L": (0, 1, 2), "R": (0, 1, 2)}
    actor.last = {"L": 0.25, "R": -0.25}
    actor.d = SimpleNamespace(
        xpos=np.array([wrist + club @ elbow, zero, wrist]),
        xmat=np.array([club, club, club]),
    )
    side = {
        "E": elbow,
        "W": pivot_error,
        "ax": eye[2],
        "Re": eye,
        "Rv": eye,
        "Rh": eye,
        "ph": zero,
        "pv": zero,
        "hv": grip,
        "grip": grip,
    }
    actor.side = {"L": side, "R": dict(side)}
    return actor


@pytest.mark.unit
def test_seated_hands_keep_their_authored_grip_placement():
    actor = _bound_actor(np.zeros(3))
    actor.check_hands_seated()
    assert actor.last == {"L": 0.25, "R": -0.25}


@pytest.mark.unit
def test_hand_pivot_away_from_the_bone_bind_is_rejected():
    # A pivot estimated from the mesh shape shifts the whole hand off the grip.
    with pytest.raises(ValueError, match="L hand .* off the grip"):
        _bound_actor(np.array([0.0, 0.03, 0.02])).check_hands_seated()


@pytest.mark.unit
def test_hand_with_nothing_past_the_wrist_is_rejected():
    actor = _bound_actor(np.zeros(3))
    for side in actor.side.values():
        side["hv"] = side["grip"] = np.array([[0.0, 0.0, 0.05]])
    with pytest.raises(ValueError, match="no vertex"):
        actor.check_hands_seated()


@pytest.mark.unit
@pytest.mark.parametrize("side", ["L", "R"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "field", ["hv", "grip", "E", "W", "ax", "Re", "Rh", "Rv", "pv"]
)
def test_seated_check_rejects_nonfinite_bind_data(side, bad, field):
    actor = _bound_actor(np.zeros(3))
    actor.side[side][field] = actor.side[side][field].copy()
    actor.side[side][field].flat[0] = bad
    last = dict(actor.last)
    with pytest.raises(ValueError, match=f"{side}.*finite"):
        actor.check_hands_seated()
    assert actor.last == last


@pytest.mark.unit
@pytest.mark.parametrize("side", ["L", "R"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "field,index", [("xpos", 0), ("xpos", 2), ("xmat", 0), ("xmat", 2)]
)
def test_seated_check_rejects_nonfinite_posed_transforms(side, bad, field, index):
    actor = _bound_actor(np.zeros(3))
    actor.B[side] = (3, 1, 4)
    actor.d.xpos = np.concatenate((actor.d.xpos, actor.d.xpos[[0, 2]]))
    actor.d.xmat = np.concatenate((actor.d.xmat, actor.d.xmat[[0, 2]]))
    # Index 2 is the shared club; index 0 selects this side's elbow.
    index = actor.B[side][0] if index == 0 else index
    getattr(actor.d, field)[index].flat[0] = bad
    last = dict(actor.last)
    with pytest.raises(ValueError, match="finite"):
        actor.check_hands_seated()
    assert actor.last == last


@pytest.mark.unit
@pytest.mark.parametrize("side", ["L", "R"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_seated_check_rejects_nonfinite_evaluated_vertices(side, bad, monkeypatch):
    actor = _bound_actor(np.zeros(3))
    move = actor.move

    def corrupt(q, vertices):
        result = move(q, vertices)
        if q == side:
            result[0, 0] = bad
        return result

    monkeypatch.setattr(actor, "move", corrupt)
    last = dict(actor.last)
    with pytest.raises(ValueError, match=f"{side}.*finite"):
        actor.check_hands_seated()
    assert actor.last == last


@pytest.mark.unit
@pytest.mark.parametrize("side", ["L", "R"])
@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("relative_error,accepted", [(2.5e-4, True), (5e-4, False)])
def test_seated_tolerance_is_relative_to_bind_forearm(
    side, scale, relative_error, accepted
):
    actor = _bound_actor(np.zeros(3))
    actor.side[side]["W"] = np.array([relative_error * 0.283, 0.0, 0.0])
    for z in actor.side.values():
        for field in ("E", "W", "pv", "hv", "grip"):
            z[field] = z[field] * scale
    actor.d.xpos *= scale
    last = dict(actor.last)
    if accepted:
        actor.check_hands_seated()
    else:
        with pytest.raises(ValueError, match=f"{side} hand .* off the grip"):
            actor.check_hands_seated()
    assert actor.last == last


@pytest.mark.unit
@pytest.mark.parametrize("side", ["L", "R"])
def test_seated_check_rejects_zero_bind_forearm(side):
    actor = _bound_actor(np.zeros(3))
    actor.side[side]["E"] = actor.side[side]["W"].copy()
    with pytest.raises(ValueError, match=f"{side}.*positive"):
        actor.check_hands_seated()
