"""Which named joints make up each principal component (#18319)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.analysis import pca_joint_loadings as pca

pytestmark = pytest.mark.unit

NAMES = ["hip", "hip_twist", "elbow", "wrist", "knee"]
JOINTS = {
    "hip": "Hips",
    "hip_twist": "Hips",
    "elbow": "Elbow",
    "wrist": "Wrist",
    "knee": "Knee",
}


def _motion() -> np.ndarray:
    """Hips (two coordinates) move most; elbow and wrist move together, less."""
    t = np.linspace(0.0, 1.0, 400, endpoint=False)
    big = 40.0 * np.sin(2 * np.pi * t)
    small = 10.0 * np.sin(4 * np.pi * t)
    return np.outer(big, [0.8, 0.6, 0, 0, 0]) + np.outer(small, [0, 0, 0.6, -0.8, 0])


def test_known_joint_patterns_are_the_top_loadings() -> None:
    first, second = pca.joint_loadings(_motion(), NAMES, JOINTS, 2)
    assert first.joints[0].joint == "Hips"
    assert first.joints[0].share == pytest.approx(1.0)
    assert [j.joint for j in second.joints[:2]] == ["Wrist", "Elbow"]
    assert second.joints[0].share == pytest.approx(0.64)


def test_motion_is_signed_degrees_per_standard_deviation() -> None:
    first, second = pca.joint_loadings(_motion(), NAMES, JOINTS, 2)
    sd = 40.0 / np.sqrt(2)
    assert first.score_sd_deg == pytest.approx(sd, rel=0.01)
    assert dict(first.joints[0].motion_deg)["hip"] == pytest.approx(0.8 * sd, 0.01)
    # the largest loading of each component is made positive
    assert dict(second.joints[0].motion_deg)["wrist"] > 0
    assert dict(second.joints[1].motion_deg)["elbow"] < 0


def test_shares_and_variance() -> None:
    parts = pca.joint_loadings(_motion(), NAMES, JOINTS, 2)
    for part in parts:
        assert sum(j.share for j in part.joints) == pytest.approx(1.0)
    assert sum(p.variance_ratio for p in parts) == pytest.approx(1.0)


def test_export_names_units_and_signs() -> None:
    got = pca.export_loadings(pca.joint_loadings(_motion(), NAMES, JOINTS, 1))
    assert got["units"].startswith("degrees per +1 standard deviation")
    assert got["components"][0]["joints"][0]["joint"] == "Hips"
    assert set(got["components"][0]["joints"][0]["motion_deg"]) == {"hip", "hip_twist"}


@pytest.mark.parametrize("count", [0, 6])
def test_component_count_outside_the_data_is_refused(count: int) -> None:
    with pytest.raises(ValueError, match="count"):
        pca.joint_loadings(_motion(), NAMES, JOINTS, count)


def test_an_unnamed_coordinate_is_refused() -> None:
    with pytest.raises(ValueError, match="no joint name"):
        pca.joint_loadings(_motion(), NAMES, {"hip": "Hips"}, 1)


@pytest.mark.parametrize(
    ("coordinate", "joint"),
    [
        ("LSInputX", "Lead shoulder"),
        ("RScapInputY", "Trail shoulder blade"),
        ("LEInput", "Lead elbow"),
        ("RFInput", "Trail forearm"),
        ("LWInputY", "Lead wrist"),
        ("HipInputZ", "Pelvis"),
        ("lumbar_flexion", "Lower back"),
        ("thoracic_axial_rotation", "Mid back"),
        ("NeckInputX", "Neck"),
        ("hip_adduction_l", "Lead hip"),
        ("knee_angle_r", "Trail knee"),
        ("subtalar_angle_l", "Lead foot"),
        ("mtp_angle_r", "Trail foot"),
        ("ankle_angle_l", "Lead ankle"),
    ],
)
def test_coordinates_have_plain_names(coordinate: str, joint: str) -> None:
    assert pca.plain_joint_name(coordinate) == joint


def test_projection_centres_the_look_at_point() -> None:
    camera = {"eye": [-5.0, 0.0, 1.0], "at": [0.0, 0.0, 1.0], "fov": 30.0}
    got = pca.project(camera, [[0.0, 0.0, 1.0], [0.0, -0.5, 1.5]], (860, 920))
    assert got[0] == pytest.approx([430, 460])
    assert got[1][0] > 430 and got[1][1] < 460
    with pytest.raises(ValueError, match="behind"):
        pca.project(camera, [[-9.0, 0.0, 1.0]], (860, 920))


@pytest.mark.parametrize("count", [True, np.True_, 1.0, "1", None])
def test_a_component_count_that_is_not_an_integer_is_refused(count: object) -> None:
    with pytest.raises(ValueError, match="count"):
        pca.joint_loadings(_motion(), NAMES, JOINTS, count)  # type: ignore[arg-type]


def test_a_numpy_integer_count_is_accepted() -> None:
    assert len(pca.joint_loadings(_motion(), NAMES, JOINTS, np.int64(2))) == 2


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, True, "1", None, 1j])
def test_angles_that_are_not_finite_numbers_are_refused(bad: object) -> None:
    angles = _motion().astype(object)
    angles[3, 1] = bad
    for values in (angles, angles.tolist()):
        with pytest.raises(ValueError, match="angles_deg"):
            pca.joint_loadings(values, NAMES, JOINTS, 1)


def test_boolean_or_misshapen_angles_are_refused() -> None:
    for values in (_motion() > 0, _motion()[0], _motion()[:, :4], [[1.0], [1.0, 2.0]]):
        with pytest.raises(ValueError, match="angles_deg"):
            pca.joint_loadings(values, NAMES, JOINTS, 1)


def test_repeated_coordinates_are_refused() -> None:
    with pytest.raises(ValueError, match="repeat"):
        pca.joint_loadings(_motion(), ["hip", *NAMES[:4]], JOINTS, 1)


@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
def test_components_without_motion_are_refused_at_any_scale(scale: float) -> None:
    still = np.full((400, 5), 37.3 * scale)
    with pytest.raises(ValueError, match="does not vary"):
        pca.joint_loadings(still, NAMES, JOINTS, 1)
    moving = scale * (_motion() + 37.3)  # two patterns, so there is no third
    assert len(pca.joint_loadings(moving, NAMES, JOINTS, 2)) == 2
    with pytest.raises(ValueError, match="component 3 does not vary"):
        pca.joint_loadings(moving, NAMES, JOINTS, 3)


@pytest.mark.parametrize("coordinate", ["", "XSInputX", "hip_adduction", None, 3])
def test_unknown_coordinates_have_no_plain_name(coordinate: object) -> None:
    with pytest.raises(ValueError, match="no plain name"):
        pca.plain_joint_name(coordinate)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"at": [-5.0, 0.0, 1.0]}, "same point"),
        ({"at": [-5.0, 0.0, 9.0]}, "vertical"),
        ({"at": [-5.0, 0.0, -9.0]}, "vertical"),
        *(({"fov": v}, "fov") for v in (0, -30, 180, np.nan, np.inf, True, "30")),
        *(({"fov": v}, "fov") for v in (None, [30.0, 30.0])),
        *(({"eye": v}, "eye") for v in ([0, 0], [np.nan, 0, 1], [True, 0, 1], None)),
        *(({"at": v}, "at") for v in ([0, 0], [np.inf, 0, 1], "abc")),
    ],
)
def test_a_camera_that_cannot_project_is_refused(change: dict, message: str) -> None:
    camera = {"eye": [-5.0, 0.0, 1.0], "at": [0.0, 0.0, 1.0], "fov": 30.0, **change}
    with pytest.raises(ValueError, match=message):
        pca.project(camera, [[0.0, 0.0, 1.0]], (860, 920))


def test_an_incomplete_camera_is_refused() -> None:
    with pytest.raises(ValueError, match="camera needs"):
        pca.project({"eye": [0, 0, 0], "at": [1, 0, 0]}, [[2, 0, 0]], (860, 920))


@pytest.mark.parametrize("points", [[[np.nan, 0, 1]], [[0, 0]], [[True, 0, 1]], "abc"])
def test_points_that_are_not_finite_positions_are_refused(points: object) -> None:
    with pytest.raises(ValueError, match="points"):
        pca.project({"eye": [-5, 0, 1], "at": [0, 0, 1], "fov": 30}, points, (860, 920))


@pytest.mark.parametrize("size", [(0, 920), (860, -1), (True, 920), (860.5, 920), (9,)])
def test_an_image_size_that_is_not_positive_integers_is_refused(size: tuple) -> None:
    with pytest.raises(ValueError, match="size"):
        pca.project({"eye": [-5, 0, 1], "at": [0, 0, 1], "fov": 30}, [[0, 0, 1]], size)
