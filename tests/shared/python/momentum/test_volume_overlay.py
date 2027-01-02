"""Synthetic-data tests for the segment volume overlay geometry."""

from __future__ import annotations

from pathlib import Path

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


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("offset", [0.0, 1e-12])
def test_parallel_arm_preserves_length_and_cross_section(
    sign: int, offset: float
) -> None:
    joints = _joints()
    joints["l_elbow"] = joints["l_shoulder"] + (offset, sign * 0.3, 0)
    hands = {s: joints[f"{s}_wrist"] + (0, 0, -0.05) for s in "lr"}
    segments = _segments()
    segments["l_upper_arm"]["volume"]["dimensions_m"] = [0.2, 0.12, 0.08, 0.12, 0.08]
    placed = vo.place_segments(segments, joints, hands, (0, 0, 1.7), 0.05)
    arm = next(s for s in placed if s["name"] == "l_upper_arm")
    assert np.isfinite(arm["points"]).all()
    spans = np.ptp(arm["points"], axis=0)
    assert spans[1] == pytest.approx(0.2)
    assert sorted(spans[[0, 2]]) == pytest.approx((0.08, 0.12))
    assert arm["size_mm"] == [200, 120, 80]


def _renderer_input(joints: dict) -> dict:
    return {
        "joint_names": np.array(list(joints)),
        "joint_pos": np.array([list(joints.values())]),
        "body_names": np.array(["head"]),
        "body_com": np.array([[[0.0, 0.0, 1.7]]]),
        **{
            f"{label}_hand_com": np.array([joints[f"{side}_wrist"] + (0, 0, -0.05)])
            for side, label in (("l", "lead"), ("r", "trail"))
        },
    }


def test_renderer_writes_all_panels_with_parallel_arms(tmp_path: Path) -> None:
    import json

    pytest.importorskip("matplotlib")
    from scripts import render_segment_volume_overlays as renderer

    joints = _joints()
    for side, sign in (("l", -1), ("r", 1)):
        joints[f"{side}_elbow"] = joints[f"{side}_shoulder"] + (0, sign * 0.3, 0)
    for chain in (*renderer.CHAINS, renderer.CLUB):
        for name in chain:
            joints.setdefault(name, joints["root"].copy())
    data = _renderer_input(joints)
    data.update(
        ev_names=np.array(renderer.EVENTS),
        ev_frames=np.zeros(3),
        hands_pos=np.array([[0.0, 0.0, 0.8]]),
        face_pos=np.array([[0.0, 0.0, 0.1]]),
    )
    archive, segment_path = tmp_path / "synthetic.npz", tmp_path / "segments.json"
    np.savez(archive, **data)
    segment_path.write_text(
        json.dumps(
            {"segments": _segments(), "foot_landmarks_m": {s: [0, 0.05] for s in "lr"}}
        ),
        encoding="utf-8",
    )
    written = renderer.render(archive, "Synthetic", tmp_path / "panels", segment_path)
    assert len(written) == 7
    assert all(path.stat().st_size > 0 for path in written)


def test_renderer_uses_each_foot_own_ankle_station() -> None:
    pytest.importorskip("matplotlib")
    from scripts import render_segment_volume_overlays as renderer

    data = _renderer_input(_joints())
    segment_set = {
        "segments": _segments(),
        "foot_landmarks_m": {s: [0, 0.05] for s in "lr"},
    }
    before = renderer.corrected_solids(data, 0, segment_set)
    segment_set["foot_landmarks_m"]["r"][1] = 0.15
    after = renderer.corrected_solids(data, 0, segment_set)
    for first, last in zip(before, after, strict=True):
        # Synthetic feet point along -x: a larger heel station moves them +x.
        shift = (0.1, 0, 0) if first["name"] == "r_foot" else (0, 0, 0)
        np.testing.assert_allclose(last["points"], first["points"] + shift, atol=1e-15)


@pytest.mark.parametrize("bad", [-0.2, 0.0, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("dimension", range(5))
def test_placement_rejects_invalid_dimensions_before_rendering(
    bad: float, dimension: int
) -> None:
    segments = _segments()
    segments["l_upper_arm"]["volume"]["dimensions_m"][dimension] = bad
    with pytest.raises(ValueError, match="l_upper_arm.*finite.*positive"):
        _place(segments)


@pytest.mark.parametrize("bad", [-0.2, 0.0, np.nan, np.inf, -np.inf])
def test_surface_generators_reject_invalid_sizes(bad: float) -> None:
    with pytest.raises(ValueError, match="semi-axes.*finite.*positive"):
        vo.ellipsoid_points((0, 0, 0), np.eye(3), (0.1, bad, 0.1))
    for first, last in (((bad, 0.1), (0.1, 0.1)), ((0.1, 0.1), (0.1, bad))):
        with pytest.raises(ValueError, match="section.*finite.*positive"):
            vo.tapered_solid_points((0, 0, 0), (0, 0, 1), (0, 1, 0), first, last)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_surface_generators_reject_nonfinite_coordinates(bad: float) -> None:
    bad_axes = np.eye(3)
    bad_axes[0, 0] = bad
    for centre, axes in (((bad, 0, 0), np.eye(3)), ((0, 0, 0), bad_axes)):
        with pytest.raises(ValueError, match="finite"):
            vo.ellipsoid_points(centre, axes, (0.1, 0.1, 0.1))
    for index in range(3):
        args: list[tuple[float, float, float]] = [(0, 0, 0), (0, 0, 1), (0, 1, 0)]
        args[index] = (bad, 0, 1)
        with pytest.raises(ValueError, match="finite"):
            vo.tapered_solid_points(args[0], args[1], args[2], (0.1, 0.1), (0.1, 0.1))


@pytest.mark.parametrize("bad", [0.0, np.nan, np.inf])
@pytest.mark.parametrize("target", ["arm", "hand", "head", "foot", "across"])
def test_placement_rejects_invalid_directions(bad: float, target: str) -> None:
    joints = _joints()
    hands = {s: joints[f"{s}_wrist"] + (0, 0, -0.05) for s in "lr"}
    head = np.array([0.0, 0.0, 1.7])
    if target == "arm":
        joints["l_elbow"] = joints["l_shoulder"] + (bad, 0, 0)
    elif target == "hand":
        hands["l"] = joints["l_wrist"] + (bad, 0, 0)
    elif target == "head":
        head = joints["neck"] + (bad, 0, 0)
    elif target == "foot":
        joints["l_mtp"] = joints["l_subtalar"] + (bad, 0, 0)
    else:
        joints["r_hip"] = joints["l_hip"] + (bad, 0, 0)
    with pytest.raises(ValueError, match="finite|nonzero"):
        vo.place_segments(_segments(), joints, hands, head, 0.05)


@pytest.mark.parametrize("bad", [-0.1, np.nan, np.inf])
def test_placement_rejects_invalid_ankle_stations(bad: float) -> None:
    joints = _joints()
    hands = {s: joints[f"{s}_wrist"] + (0, 0, -0.05) for s in "lr"}
    with pytest.raises(ValueError, match="ankle station.*finite.*nonnegative"):
        vo.place_segments(
            _segments(), joints, hands, (0, 0, 1.7), {"l": 0.05, "r": bad}
        )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_equivalent_ellipsoid_rejects_nonfinite_mass_and_tensor(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        vo.equivalent_ellipsoid(bad, np.eye(3))
    with pytest.raises(ValueError, match="finite"):
        vo.equivalent_ellipsoid(1.0, np.diag([bad, 1.0, 1.0]))
