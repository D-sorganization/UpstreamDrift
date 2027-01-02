"""Synthetic-data tests for the segment volume overlay geometry."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.momentum import volume_overlay as vo

pytestmark = pytest.mark.unit


def test_equivalent_ellipsoid_recovers_a_rotated_solid_ellipsoid() -> None:
    mass, semi = 3.0, np.array([0.30, 0.10, 0.05])
    a, b, c = semi**2
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    tensor = rot @ np.diag(mass / 5 * np.array([b + c, a + c, a + b])) @ rot.T
    got, axes = vo.equivalent_ellipsoid(mass, tensor)
    assert np.allclose(np.sort(got), np.sort(semi))
    assert np.allclose(axes @ np.diag(got**2) @ axes.T, rot @ np.diag(semi**2) @ rot.T)


@pytest.mark.parametrize(
    ("mass", "tensor"),
    [
        (0.0, np.eye(3)),
        (1.0, np.diag([1.0, 1.0, 3.0])),
        (1.0, np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
        (1.0, np.diag([-1.0, 1.0, 1.0])),
    ],
)
def test_equivalent_ellipsoid_rejects_unphysical_input(mass, tensor) -> None:
    with pytest.raises(ValueError):
        vo.equivalent_ellipsoid(mass, tensor)


def test_tapered_solid_spans_the_given_full_dimensions() -> None:
    pts = vo.tapered_solid_points(
        (0, 0, 0), (0, 0, 0.4), (0, 1, 0), (0.16, 0.10), (0.08, 0.08)
    )
    assert (pts[:, 2].min(), pts[:, 2].max()) == pytest.approx((0.0, 0.4))
    base = pts[pts[:, 2] < 1e-9]
    assert np.ptp(base[:, 1]) == pytest.approx(0.16)
    assert np.ptp(base[:, 0]) == pytest.approx(0.10)


def test_tapered_solid_interpolates_squared_diameters_or_linear_depth() -> None:
    def middle(start_section, end_section):
        pts = vo.tapered_solid_points(
            (0, 0, 0), (0, 0, 1), (0, 1, 0), start_section, end_section
        )
        ring = pts[np.isclose(pts[:, 2], 0.5)]
        return np.ptp(ring[:, 1]), np.ptp(ring[:, 0])

    assert middle((0.2, 0.2), (0.1, 0.1)) == pytest.approx((0.025**0.5,) * 2)
    assert middle((0.3, 0.1), (0.3, 0.2)) == pytest.approx((0.3, 0.15))


@pytest.mark.parametrize(
    ("end", "lateral", "section"),
    [
        ((0, 0, 0), (1, 0, 0), (0.05, 0.05)),
        ((0, 0, 1), (0, 0, 1), (0.05, 0.05)),
        ((0, 0, 1), (1, 0, 0), (0.05, 0.0)),
    ],
)
def test_tapered_solid_rejects_bad_dimensions(end, lateral, section) -> None:
    with pytest.raises(ValueError):
        vo.tapered_solid_points((0, 0, 0), end, lateral, section, section)


def _segments() -> dict:
    def part(length: float) -> dict:
        return {
            "volume": {"mass_kg": 1.0, "dimensions_m": [length, 0.1, 0.1, 0.1, 0.1]}
        }

    names = ["pelvis", "lumbar", "thorax", "head"]
    names += [
        f"{s}_{n}"
        for s in "lr"
        for n in ("upper_arm", "forearm", "hand", "thigh", "shank", "foot")
    ]
    return {name: part(0.2) for name in names}


def _joints() -> dict[str, np.ndarray]:
    z = {"root": 1.0, "lumbar": 1.1, "thoracic": 1.3, "neck": 1.5}
    joints = {n: np.array([0.0, 0.0, h]) for n, h in z.items()}
    for side, y in (("l", -0.2), ("r", 0.2)):
        for name, x, h in (
            ("shoulder", 0, 1.4), ("elbow", 0, 1.1), ("wrist", 0, 0.8), ("hip", 0, 1.0),
            ("knee", 0, 0.6), ("ankle", 0, 0.1), ("subtalar", 0, 0.05), ("mtp", -0.12, 0.04),
        ):  # fmt: skip
            joints[f"{side}_{name}"] = np.array([x, y, h], float)
    return joints


def _place(segments: dict) -> dict:
    joints = _joints()
    hands = {s: joints[f"{s}_wrist"] + (0, 0, -0.05) for s in "lr"}
    solids = vo.place_segments(
        segments, joints, hands, (0.0, 0.0, 1.7), ankle_station=0.05
    )
    return {s["name"]: s for s in solids}


def test_place_segments_draws_each_segment_once_from_its_own_dimensions() -> None:
    placed = _place(_segments())
    assert set(placed) == set(_segments())
    arm = placed["l_upper_arm"]["points"]
    assert (arm[:, 2].max(), arm[:, 2].min()) == pytest.approx((1.4, 1.2))


def test_trunk_is_stacked_end_to_end_from_the_hips() -> None:
    placed = _place(_segments())
    heights = [
        placed[n]["points"][:, 2] for n in ("pelvis", "lumbar", "thorax", "head")
    ]
    assert [(h.min(), h.max()) for h in heights] == [
        pytest.approx((1.0 + 0.2 * i, 1.2 + 0.2 * i)) for i in range(4)
    ]


def test_foot_runs_heel_to_toe_behind_the_ankle() -> None:
    foot = _place(_segments())["r_foot"]["points"]
    assert (foot[:, 0].max(), foot[:, 0].min()) == pytest.approx((0.05, -0.15))


def test_place_segments_rejects_a_missing_segment() -> None:
    segments = _segments()
    del segments["thorax"]
    with pytest.raises(ValueError, match="thorax"):
        _place(segments)
