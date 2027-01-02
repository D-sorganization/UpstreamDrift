"""Synthetic checks for anatomical segment mapping."""

import numpy as np
import pytest
from src.shared.python.body_segment_parameters.segment_mapping import (
    apply_segments,
    profile,
)

pytestmark = pytest.mark.unit

TENSOR = "inertia_com_kg_m2"


@pytest.mark.parametrize(
    "name,sections",
    [
        ("pelvis", [[0, 0.30, 0.06], [1, 0.30, 0.31]]),
        ("upper_arm", [[0, 0.08, 0.08], [0.5, 0.1, 0.1], [1, 0.12, 0.12]]),
    ],
)
def test_reject_bad_profile(name, sections):
    with pytest.raises(ValueError, match="profile"):
        profile(name, 0.3, sections, 1010)


def test_cylinder():
    p = profile("upper_arm", 0.3, [[0, 0.1, 0.1], [0.5, 0.1, 0.1], [1, 0.1, 0.1]], 1070)
    m = 1070 * np.pi * 0.05**2 * 0.3
    assert p["mass_kg"] == pytest.approx(m)
    assert p[TENSOR][2][2] == pytest.approx(m * 0.05**2 / 2)
    assert p["com_m"][2] == pytest.approx(0.15)


def solid(name, m):
    return {
        "name": name,
        "mass_kg": m,
        "com_m": [0.0, 0.0, 0.0],
        "placement": np.eye(4).tolist(),
        "inertia_com_kg_m2": (np.eye(3) * 0.01).tolist(),
    }


def test_map_preserves_equipment_and_subtracts_satellite():
    main, small, club = solid("palm", 2), solid("link", 0.1), solid("grip", 0.5)
    spec = {
        "bodies": [{"solids": [main, club]}, {"solids": [small]}],
        "club": {"total_mass_kg": 0.5},
    }
    target = solid("hand", 1.0)
    target[TENSOR] = np.diag([0.06, 0.07, 0.08]).tolist()
    frame = np.eye(4)
    frame[:2, :2] = [[0, -1], [1, 0]]
    frame[0, 3] = 0.1
    frames = {"hand": {"palm": frame, "link": np.eye(4)}}
    mapped = apply_segments(spec, {"hand": target}, frames, 1.0)
    palm, grip = mapped["bodies"][0]["solids"]
    assert grip == club and main["mass_kg"] == 2
    assert palm["mass_kg"] == pytest.approx(0.9)
    np.testing.assert_allclose(palm["com_m"], [0.1, 0, 0])
    np.testing.assert_allclose(palm[TENSOR], np.diag([0.06, 0.05, 0.07]))
    with pytest.raises(ValueError):
        apply_segments(spec, {"hand": target}, frames, 2.0)
    frame[2, 2] = -1
    with pytest.raises(ValueError):
        apply_segments(spec, {"hand": target}, frames, 1.0)


def test_missing_articulated_landmarks():
    from src.shared.python.body_segment_parameters.segment_mapping import map_golfer

    with pytest.raises(ValueError, match="landmark"):
        map_golfer({"bodies": [], "joints": []}, {"segments": {}}, "prior")


def test_offset_link_and_receiver_placement():
    hand, link = solid("hand", 1), solid("link", 0.1)
    hand["placement"][0][3] = 0.2
    link["placement"][0][3] = 0.1
    spec = {"bodies": [{"solids": [hand, link]}], "club": {"total_mass_kg": 0.0}}
    target = solid("whole", 1.1)
    target[TENSOR] = (np.eye(3) * 0.05).tolist()
    frames = {"whole": {"hand": np.eye(4), "link": np.eye(4)}}
    out = apply_segments(spec, {"whole": target}, frames, 1.1)
    palm = out["bodies"][0]["solids"][0]
    assert palm["placement"] == hand["placement"]
    np.testing.assert_allclose(palm["com_m"], [-0.21, 0, 0])
    np.testing.assert_allclose(palm[TENSOR], np.diag([0.04, 0.0389, 0.0389]))


def test_foot_recombines_in_heel_frame():
    from src.shared.python.body_segment_parameters.segment_mapping import (
        _foot_parts,
        _moments,
    )

    v = solid("foot", 3)
    v[TENSOR] = np.diag([0.05, 0.05, 0.03]).tolist()
    v["parts"] = {k: solid(k, 1) for k in ("talus", "calcn", "toes")}
    for p, z in zip(v["parts"].values(), [-0.1, 0, 0.1], strict=True):
        p["com_m"][2] = z
    prior = solid("prior", 2)
    prior["com_m"][2] = 0.12
    prior[TENSOR] = np.diag([0.04, 0.043, 0.015]).tolist()
    parts = _foot_parts({"volume": v, "prior": prior}, "prior")
    for actual, expected in zip(
        zip(*[_moments(p, np.eye(4)) for p in parts.values()], strict=True),
        _moments(prior, np.eye(4)),
        strict=True,
    ):
        np.testing.assert_allclose(sum(actual), expected, atol=1e-12)


def test_reject_corrupt_foot_partition():
    from src.shared.python.body_segment_parameters.segment_mapping import _foot_parts

    v = solid("foot", 3)
    v["parts"] = {k: solid(k, 1) for k in ("talus", "calcn", "toes")}
    with pytest.raises(ValueError, match="partition"):
        _foot_parts({"volume": v}, "volume")
