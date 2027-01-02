import json
from dataclasses import asdict

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.momentum.core.physics import (
    DEFAULT_GRAVITY,
    compute,
    preset,
    wrench,
)

pytestmark = pytest.mark.unit


def test_spin_transfer_and_partition():
    t = np.arange(41) / 360
    r = np.zeros((len(t), 2, 3))
    r[:, 0, 0] = 1
    r[:, 0, 1] = t
    rot = Rotation.from_rotvec(np.outer(t, [0, 0, 2])).as_matrix()
    R = np.repeat(rot[:, None], 2, axis=1)
    inertia = np.broadcast_to(np.eye(3), R.shape)
    result = compute(
        t,
        ("a", "b"),
        np.ones(2),
        r,
        R,
        inertia,
        {"first": ("a",), "second": ("b",)},
        synthetic=True,
        fixed_point=(0.0, 0.0, 0.0),
    )
    for frame in result.frames:
        g = frame.groups["first"]
        h = g.angular["group_com"].vector
        np.testing.assert_allclose(h, [0, 0, 2], atol=1e-6, rtol=0)
        transferred = h + np.cross(np.subtract(g.com, frame.whole.com), g.linear)
        np.testing.assert_allclose(
            transferred, g.angular["system_com"].vector, atol=1e-9, rtol=0
        )
        total = np.sum(
            [v.angular["system_com"].vector for v in frame.groups.values()], axis=0
        )
        np.testing.assert_allclose(
            total, frame.whole.angular["system_com"].vector, atol=1e-9, rtol=0
        )
        assert g.angular["fixed"].vector[2] == pytest.approx(3, abs=1e-6)
    with pytest.raises(ValueError):
        compute(
            t,
            ("a", "b"),
            np.ones(2),
            r,
            R,
            inertia,
            {"bad": ("a", "a")},
            synthetic=True,
        )


def test_preset():
    names = ("thigh", "pelvis", "lumbar", "scapula", "hand", "club")
    assert preset(names, "B") == {"lower": names[:3], "upper": names[3:]}
    assert preset(names, "A")["torso"] == ("scapula",)


def test_open_chain():
    args = np.array([1.0, 0, 0]), np.array([0.0, 2, 0]), np.array([0.0, 0, 1])
    force, moment = wrench(*args)
    np.testing.assert_allclose(moment, [0, 0, 3], atol=1e-9)
    reverse = wrench(args[0], -args[1], -args[2])
    np.testing.assert_allclose(np.array(reverse) + [force, moment], 0, atol=1e-9)


def test_balance_and_trusted_range():
    t = np.arange(31) / 360
    r = np.zeros((31, 2, 3))
    r[:, :, 0] = np.outer(t**2, [1, -1])
    rot = np.broadcast_to(np.eye(3), (31, 2, 3, 3))
    point = np.tile([0.0, 1.0, 0.0], (31, 1))
    args = t, ("a", "b"), np.ones(2), r, rot, rot, {"both": ("a", "b")}
    cuts = {name: ((name,), point, True) for name in ("a", "b")}
    result = compute(
        *args,
        synthetic=True,
        cuts=cuts,
        gravity=(0.0, 0.0, 0.0),
        trusted=(5, 25),
        external_moment=np.zeros_like(point),
    )
    assert not result.frames[0].interfaces
    f = result.frames[15]
    a, b = f.interfaces.values()
    assert f.whole.angular["system_com"].axis_held
    assert f.external_moment_residual is not None
    np.testing.assert_allclose(f.external_moment_residual, 0, atol=1e-9)
    np.testing.assert_allclose(a.force, [2, 0, 0], atol=1e-9, rtol=0)
    np.testing.assert_allclose(a.moment, [0, 0, 2], atol=1e-9, rtol=0)
    np.testing.assert_allclose(np.add(a.force, b.force), 0, atol=1e-9)
    np.testing.assert_allclose(np.add(a.moment, b.moment), 0, atol=1e-9)
    with pytest.raises(ValueError):
        compute(*args, synthetic=True, trusted=(-1, 20))


@pytest.mark.parametrize("options", [{}, {"synthetic": True, "trust": (0, 1)}])
def test_rejects_missing_or_unknown_options(options):
    empty = np.empty(0)
    args = empty, (), empty, empty, empty, empty, {}
    with pytest.raises(TypeError):
        compute(*args, **options)


@pytest.mark.parametrize(
    "heel", ["club_heel", "clubhead_heel", "golf_club_heel", "club_shoulder"]
)
def test_preset_keeps_club_bodies_in_club(heel):
    names = ("thigh", "pelvis", "torso", "hand", "club_shaft", heel)
    assert preset(names, "A")["club"] == ("club_shaft", heel)
    assert heel not in preset(names, "B")["lower"]


def test_gravity_and_world_frame_spin_balance():
    t = np.arange(61) / 360
    spin = np.array([3.0, -2.0, 5.0])
    accel = np.array([1.0, 2.0, -3.0])
    mass, gravity = 2.0, np.array(DEFAULT_GRAVITY)
    r = (0.5 * np.outer(t**2, accel))[:, None]
    tilt = Rotation.from_rotvec([0.4, 0.7, -0.2])
    rot = (Rotation.from_rotvec(np.outer(t, spin)) * tilt).as_matrix()[:, None]
    inertia = rot @ np.diag([1.0, 2.0, 3.0]) @ rot.swapaxes(-1, -2)
    point = np.tile([0.0, 1.0, 0.0], (len(t), 1))
    result = compute(
        t,
        ("a",),
        np.array([mass]),
        r,
        rot,
        inertia,
        {"all": ("a",)},
        synthetic=True,
        cuts={"cut": (("a",), point, True)},
    )
    for i in (20, 30, 40):
        h = inertia[i, 0] @ spin
        force = mass * (accel - gravity)
        moment = np.cross(spin, h) + np.cross(r[i, 0] - point[i], force)
        whole = result.frames[i].whole.angular["group_com"]
        load = result.frames[i].interfaces["cut"]
        np.testing.assert_allclose(whole.vector, h, atol=1e-6, rtol=0)
        np.testing.assert_allclose(whole.rate, np.cross(spin, h), atol=1e-6, rtol=0)
        np.testing.assert_allclose(load.force, force, atol=1e-6, rtol=0)
        np.testing.assert_allclose(load.moment, moment, atol=1e-6, rtol=0)


def _static_args():
    rot = np.broadcast_to(np.eye(3), (31, 1, 3, 3))
    r = np.zeros((31, 1, 3))
    return [np.arange(31) / 360, ("a",), np.ones(1), r, rot, rot, {"all": ("a",)}]


def test_numpy_options_serialize_to_json():
    payload = compute(
        *_static_args(),
        synthetic=np.bool_(True),
        fixed_point=np.zeros(3),
        cuts={"c": (("a",), np.zeros((31, 3)), np.bool_(True))},
    )
    wire = json.loads(json.dumps(asdict(payload), allow_nan=False))
    assert wire["fixed_point"] == [0.0, 0.0, 0.0]
    assert wire["frames"][0]["interfaces"]["c"]["determinable"] is True


@pytest.mark.parametrize(
    ("index", "value", "error"),
    [
        (2, np.array([True]), TypeError),
        (2, np.array([np.nan]), ValueError),
        (2, np.array([np.inf]), ValueError),
        (2, np.array([-1.0]), ValueError),
        (4, np.broadcast_to(-np.eye(3), (31, 1, 3, 3)), ValueError),
    ],
)
def test_rejects_bad_samples(index, value, error):
    args = _static_args()
    args[index] = value
    with pytest.raises(error):
        compute(*args, synthetic=True)


def test_rejects_bool_trusted_bounds():
    with pytest.raises(TypeError):
        compute(*_static_args(), synthetic=True, trusted=(False, True))
